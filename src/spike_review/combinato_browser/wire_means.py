"""Compute event-aligned channel means after the caller verifies shared timing.

Input arrays must share the same sample index and valid-sample masks. Events
with incomplete or masked windows on any supplied channel are excluded from
all means, so channel comparisons always use the same event population.
"""

from concurrent.futures import CancelledError
import numpy as np

from .messages import input_error
from .trace_windows import _source_length, trace_view

HALF_WINDOW_MS = 1.25
MAX_MEAN_EVENTS = 400
SAMPLE_SEED = 20261208


def _event_mask_valid(opened, times, cancel):
    """Check sample-accurate windows, including fractional event timestamps."""
    from ..mask_ranges import excluded_ranges, overlaps
    mask, parts, rate = opened
    ranges = excluded_ranges(mask, cancel)
    valid = np.ones(len(times), dtype=bool)
    for part in parts:
        start = int(part["combined_start"])
        length = int(part["combined_stop"]) - start
        origin = float(part["time_start_ms"])
        end_time = origin + length * 1000 / rate
        # A window can overlap a segment even when its centre is in a gap.
        candidates = np.flatnonzero(
            (times + HALF_WINDOW_MS >= origin) & (times - HALF_WINDOW_MS < end_time)
        )
        for first in range(0, len(candidates), 4096):
            if cancel.is_set():
                raise CancelledError()
            indices = candidates[first : first + 4096]
            lower = np.floor((times[indices] - HALF_WINDOW_MS - origin) * rate / 1000).astype(
                np.int64
            )
            upper = np.floor((times[indices] + HALF_WINDOW_MS - origin) * rate / 1000).astype(
                np.int64
            )
            lower = np.clip(lower, 0, length)
            upper = np.clip(upper, -1, length - 1)
            if ranges is not None:
                valid[indices] &= ~overlaps(ranges, start + lower, start + upper)
                continue
            # Direct access for memory-mapped, in-memory or densely alternating masks.
            width = int(np.ceil(2 * HALF_WINDOW_MS * rate / 1000)) + 2
            offsets = np.arange(width)
            positions = lower[:, None] + offsets
            in_window = positions <= upper[:, None]
            safe_positions = np.minimum(positions, length - 1)
            selected = np.asarray(mask[start + safe_positions], dtype=bool)
            valid[indices] &= np.all(selected | ~in_window, axis=1)
    return valid


def event_aligned_means(
    traces,
    event_samples,
    sample_rate,
    masks=None,
    cancel=None,
    segments=None,
    max_workers=1,
    max_events=MAX_MEAN_EVENTS,
):
    if not traces or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("A positive sampling rate and at least one trace are required")
    if abs(sample_rate / 1000 - round(sample_rate / 1000)) > 1e-8:
        raise ValueError("Sample rate must represent the window on a sample grid")
    samples_per_ms = sample_rate / 1000
    half_window = round(HALF_WINDOW_MS * samples_per_ms)
    if abs(half_window - HALF_WINDOW_MS * samples_per_ms) > 1e-8:
        raise ValueError("The 1.25 ms window is not aligned to the sample grid")
    offsets = np.arange(-half_window, half_window + 1, dtype=np.int64)
    baseline = (offsets >= -1.25 * samples_per_ms) & (offsets <= -0.75 * samples_per_ms)
    events = np.asarray(event_samples)
    if events.ndim != 1 or not np.all(np.isfinite(events)) or np.any(events != np.rint(events)):
        raise ValueError("Event samples must be finite integer indices")
    events = events.astype(np.int64)
    masks = masks or {}
    lengths = {len(array) for array in traces.values()}
    if len(lengths) != 1:
        raise ValueError("Channel trace lengths do not match")
    size = lengths.pop()
    for name, mask in masks.items():
        if name not in traces or mask.dtype != np.bool_ or mask.shape != (size,):
            raise ValueError("Invalid channel mask")
    valid = (events + offsets[0] >= 0) & (events + offsets[-1] < size)
    if segments is not None:
        inside_segment = np.zeros(len(events), dtype=bool)
        previous_end = 0
        for start, end in segments:
            if not (0 <= start < end <= size) or start < previous_end:
                raise ValueError("Invalid or overlapping segment boundaries")
            inside_segment |= (events + offsets[0] >= start) & (events + offsets[-1] < end)
            previous_end = end
        valid &= inside_segment
    for first in range(0, len(events), 4096):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        selected = np.flatnonzero(valid[first : first + 4096]) + first
        if len(selected):
            indices = events[selected, None] + offsets
            for mask in masks.values():
                valid[selected] &= np.all(mask[indices], axis=1)
    kept = events[valid]
    if not len(kept):
        raise ValueError("No events have a valid complete window on every available channel")
    eligible_count = len(kept)
    if max_events is not None:
        if max_events <= 0:
            raise ValueError("The event cap must be positive")
        if len(kept) > max_events:
            rng = np.random.default_rng(SAMPLE_SEED)
            kept = kept[np.sort(rng.choice(len(kept), max_events, replace=False))]

    def average(item):
        name, data = item
        total = np.zeros(len(offsets), dtype=np.float64)
        try:
            for first in range(0, len(kept), 4096):
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                waveforms = np.asarray(
                    data[kept[first : first + 4096, None] + offsets], dtype=np.float64
                )
                if not np.all(np.isfinite(waveforms)):
                    raise ValueError(f"Nonfinite samples in {name}")
                waveforms -= np.median(waveforms[:, baseline], axis=1)[:, None]
                total += waveforms.sum(axis=0)
            return name, total / len(kept)
        finally:
            if hasattr(data, "release"):
                data.release()

    if max_workers == 1:
        means = dict(map(average, traces.items()))
    else:
        from concurrent.futures import ThreadPoolExecutor

        # Limit concurrent decompression to bound peak memory use.
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="wire-trace") as pool:
            means = dict(pool.map(average, traces.items()))
    return {
        "time_ms": offsets / samples_per_ms,
        "means_uv": means,
        "events_total": len(events),
        "events_included": len(kept),
        "events_eligible": eligible_count,
    }


def _clock_key(record):
    if record.get("portable"):
        return record["clock"], record["offsets"], record["rate"], record["parts"]
    """Use recorded packet times/counts; equal rates or filenames are insufficient."""
    import hashlib
    import json
    from pathlib import Path
    from spike_review.combinato_cross_channel_overlap import metadata, time_windows

    clock, interval, rate, _ = metadata(record)
    windows = time_windows(record, interval, rate)
    if clock.startswith("neuralynx-packet-clock-sha256:"):
        return clock, tuple(interval), rate, tuple(windows)
    manifest_path = Path(clock)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("source_clock"):
        raise ValueError("No packet-clock file available for comparing methods")
    path = manifest_path.parent / manifest["source_clock"]
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as saved:
        for name in ("packet_timestamps_us", "valid_sample_counts"):
            digest.update(np.asarray(saved[name], dtype="<i8").tobytes())
        if float(saved["sample_rate_hz"]) != float(rate):
            raise ValueError("Packet-clock sample rate mismatch")
        starts = np.asarray(saved["source_sample_starts"], dtype=np.int64)
        stamps = np.asarray(saved["packet_timestamps_us"], dtype=np.int64)
        counts = np.asarray(saved["valid_sample_counts"], dtype=np.int64)
        if (
            len(starts) != len(stamps)
            or len(starts) != len(counts)
            or not len(starts)
            or np.any((counts <= 0) | (counts > 512))
            or np.any(np.diff(stamps) <= 0)
        ):
            raise ValueError("Packet-clock sample map is invalid")
        parts = manifest.get("concatenated_segments") or []
        # Combined recordings preserve source indices, so a documented gap
        # between retained segments is expected in the packet sample map.
        allowed_boundaries = {}
        for previous, following in zip(parts, parts[1:]):
            previous_stop = int(previous["source_sample_start"]) + (
                int(previous["combined_stop"]) - int(previous["combined_start"])
            )
            next_start = int(following["source_sample_start"])
            allowed_boundaries[next_start] = previous_stop
        mismatches = np.flatnonzero(np.diff(starts) != counts[:-1])
        for index in mismatches:
            next_start = int(starts[index + 1])
            previous_end = int(starts[index] + counts[index])
            # Trimming can stop inside the last acquired packet. Only the
            # retained portion has to be covered. Never bridge missing samples
            # or accept a later packet as the start of the next segment.
            stop = allowed_boundaries.get(next_start)
            if stop is None or not (starts[index] < stop <= previous_end <= next_start):
                raise ValueError("Packet-clock sample map has an undocumented discontinuity")
        deviation = np.diff(stamps) - counts[:-1] * (1_000_000.0 / rate)
        gaps = starts[1:][np.abs(deviation) > 1.0]
        allowed = {int(part["source_sample_start"]) for part in parts[1:]}
        if any(
            interval[0] < sample < interval[1] and int(sample) not in allowed for sample in gaps
        ):
            raise ValueError("Retained interval crosses an unmapped packet-clock discontinuity")
        if parts:
            if len(parts) != len(windows):
                raise ValueError("Segment count differs from the event clock")
            for i, (part, window) in enumerate(zip(parts, windows)):
                start = int(part["source_sample_start"])
                packet = int(np.searchsorted(starts, start, side="right")) - 1
                if packet < 0 or start >= starts[packet] + counts[packet]:
                    raise ValueError("Missing packet coverage at segment start")
                first = float(stamps[packet]) + (start - int(starts[packet])) * 1e6 / rate
                if i == 0:
                    origin = first
                if (abs(first - origin - window[0] * 1000) > 1.01
                        or abs(first - float(part.get("first_retained_packet_clock_us", first))) > 1.01):
                    raise ValueError("Segment origin differs from the packet clock")
    return (
        "neuralynx-packet-clock-sha256:" + digest.hexdigest(),
        tuple(interval),
        rate,
        tuple(windows),
    )


def _method(record):
    name = record["version"][1].lower()
    if "spectral" in name and not any(x in name for x in ("lrr", "blocked", "regression")):
        return "Spectral interpolation"
    if any(
        x in name
        for x in ("blocked lr", "blocked_lrr", "regression reference", "linear regression")
    ):
        return "Linear regression"
    return None


def _peer_path(record, channel):
    from pathlib import Path

    directory = Path(record["run_key"])
    peer = Path(*(channel if part == record["channel"] else part for part in directory.parts))
    preferred = peer / f"data_{channel}.h5"
    candidates = list(peer.glob("data_*.h5")) if peer.is_dir() else []
    if preferred.is_file():
        return str(preferred)
    if len(candidates) == 1:
        return str(candidates[0])
    return None


def calculate_wire_means(target, records, times, cancel=None):
    """Match one unambiguous sorting run per method and verify its packet clock."""
    import json
    import re
    from pathlib import Path
    from threading import Event
    from functools import cached_property
    from spike_review.combinato_mask_regions import open_mask
    from spike_review.extended_cluster_thumbnails import source_for_sort

    def release_source(source):
        if isinstance(getattr(type(source), "data", None), cached_property):
            source.__dict__.pop("data", None)

    cancel = cancel or Event()
    if target.get("portable"):
        from ..datasets import wires, mask_data
        peers=wires(target,records)
        if target["channel"] not in peers or len(peers)<2:
            raise ValueError("Need two verified inputs on the same clock")
        label=target["category"]
        sources={(label,ch):r["source"] for ch,r in peers.items()}
        masks={(label,ch):(mask_data(r),r["parts"],r["rate"]) for ch,r in peers.items() if r.get("mask_verified")}
        missing=[ch for ch in peers if (label,ch) not in masks]
        unavailable=sorted({r["channel"] for r in records}-set(peers))
        parts=[(p["combined_start"],p["combined_stop"],p["time_start_ms"]) for p in target["parts"]]
        return _average_sources(times,target["rate"],parts,[(a,b) for a,b,_ in parts],
                                masks,sources,release_source,cancel,list(peers),[label],unavailable,missing)
    try:
        target_key = _clock_key(target)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot verify timing for {target['channel']}. {input_error(exc)}") from exc
    method = _method(target)
    if method is None:
        raise ValueError("The selected preprocessing is not a supported spectral or regression run")
    candidates = {}
    for record in records:
        if (record["subject"], record["session"], record["segment"], record["channel"]) != (
            target["subject"],
            target["session"],
            target["segment"],
            target["channel"],
        ):
            continue
        label = _method(record)
        if label:
            candidates.setdefault(label, {})[record["run_key"]] = record
    candidates.setdefault(method, {})[target["run_key"]] = target
    methods = {method: target}
    unavailable = []
    for label in ("Spectral interpolation", "Linear regression"):
        if label == method:
            continue
        matches = []
        reasons = []
        for record in candidates.get(label, {}).values():
            if cancel.is_set():
                raise CancelledError()
            try:
                if _clock_key(record) == target_key:
                    matches.append(record)
                else:
                    reasons.append("packet clock or interval differs")
            except Exception as exc:
                reasons.append(input_error(exc))
        if len(matches) == 1:
            methods[label] = matches[0]
        else:
            unavailable.append(
                f"{label}: "
                + (
                    "no verified matching run (" + (reasons[0] if reasons else "run not found") + ")"
                    if not matches
                    else "multiple compatible runs; select an unambiguous run"
                )
            )
    run = json.loads((Path(target["datafile"]).parent.parent / "RUN.json").read_text(encoding="utf-8"))
    if run.get("input_manifest"):
        manifest = json.loads(Path(run["input_manifest"]).read_text(encoding="utf-8"))
        inventory = manifest.get("channel_order") or list(manifest.get("source_files", {}))
    elif run.get("preprocessing"):
        from spike_review.combinato_cross_channel_overlap import inventory_snapshot

        peers = [
            r
            for r in records
            if r["subject"] == target["subject"]
            and r["session"] == target["session"]
            and r["run"] == target["run"]
            and r["category"] == target["category"]
        ]
        inventory = inventory_snapshot(target, peers)["expected_channels"] + [target["channel"]]
    else:
        raise ValueError("A documented channel inventory is required for this view")
    # Prefix defines a recorded named probe group only; do not infer neighbors by number.
    match = re.fullmatch(r"(.+?)(\d+)", target["channel"])
    if not match:
        raise ValueError("The selected channel does not have a supported named probe group")
    prefix = match.group(1).casefold()
    channels = [c for c in inventory if re.fullmatch(re.escape(prefix) + r"\d+", c.casefold())]
    if target["channel"] not in channels:
        raise ValueError("Selected channel is absent from the saved channel inventory")
    channels.sort(key=lambda c: int(re.search(r"\d+$", c).group()))
    if len(channels) > 8:
        raise ValueError(
            "The recorded channel group has more than eight wires; bundle identity is ambiguous"
        )
    sources, masks, segments = {}, {}, None
    mask_warnings = []
    sample_rate = float(target_key[2])
    for label, base in methods.items():
        for channel in channels:
            if cancel.is_set():
                raise CancelledError()
            path = _peer_path(base, channel)
            if path is None:
                if (label, channel) == (method, target["channel"]):
                    raise ValueError(f"{label} {channel}: restore data_{channel}.h5 for this run")
                unavailable.append(f"{label} {channel}: missing data_{channel}.h5")
                continue
            peer = dict(base, channel=channel, datafile=path)
            try:
                if _clock_key(peer) != target_key:
                    raise ValueError("packet clock or interval does not match")
                source = source_for_sort(path)
                source_length = _source_length(source)
                parts = source.parts or (
                    {"combined_start": 0, "combined_stop": source_length, "time_start_ms": 0.0},
                )
                current_segments = [
                    (int(p["combined_start"]), int(p["combined_stop"])) for p in parts
                ]
                time_map = [
                    (int(p["combined_start"]), int(p["combined_stop"]), float(p["time_start_ms"]))
                    for p in parts
                ]
                if segments is None:
                    segments, map_parts = current_segments, time_map
                elif segments != current_segments or map_parts != time_map:
                    raise ValueError("segment mappings do not match")
                excluded = open_mask(path)
                if cancel.is_set():
                    raise CancelledError()
                if excluded is None:
                    mask_warnings.append(f"{label} {channel}")
                else:
                    masks[(label, channel)] = excluded
                sources[(label, channel)] = source
                # Compressed archives can be large. Keep at most one loaded
                # trace in memory while validating and again while averaging.
                release_source(source)
            except CancelledError:
                raise
            except Exception as exc:
                reason = f"{label} {channel}: {input_error(exc)}"
                if (label, channel) == (method, target["channel"]):
                    raise ValueError(reason) from exc
                unavailable.append(reason)
    return _average_sources(times,sample_rate,map_parts,segments,masks,sources,release_source,
                            cancel,channels,methods,unavailable,mask_warnings)


def _average_sources(times,sample_rate,map_parts,segments,masks,sources,release_source,
                     cancel,channels,methods,unavailable,mask_warnings):
    event_times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(event_times)):
        raise ValueError("Selected group has nonfinite event times")
    event_samples = np.full(len(event_times), -1, dtype=np.int64)
    for start, end, time_start in map_parts:
        relative = np.rint((event_times - time_start) * sample_rate / 1000).astype(np.int64)
        use = (relative >= 0) & (relative < end - start)
        event_samples[use] = start + relative[use]
    # Masks are mapped onto the event-time clock; exclude a complete window
    # if any saved mask overlaps it, independent of the selected method.
    valid = event_samples >= 0
    for opened in masks.values():
        valid &= _event_mask_valid(opened, event_times, cancel)
    samples = event_samples[valid]

    class TraceView:
        def __init__(self, source):
            self.source = source
            self.length = sum(end - start for start, end in segments)

        def __len__(self):
            return self.length

        def __getitem__(self, indices):
            return trace_view(self.source, cancel, self.length)[indices]

        def release(self):
            release_source(self.source)

    raw = {key: TraceView(source) for key, source in sources.items()}
    result = event_aligned_means(
        raw, samples, sample_rate, cancel=cancel, segments=segments, max_workers=2
    )
    for key in result["means_uv"]:
        result["means_uv"][key] *= sources[key].uv_per_count
    result["events_total"] = len(event_times)
    result["channels"] = channels
    result["methods"] = list(methods)
    result["unavailable"] = unavailable
    result["missing_masks"] = mask_warnings
    result["mask_count"] = len(masks)
    result["source_count"] = len(sources)
    return result
