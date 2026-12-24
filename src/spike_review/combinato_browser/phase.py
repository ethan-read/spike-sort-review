"""On-demand interference histograms. Reuse group-independent work in memory."""

from concurrent.futures import CancelledError
from contextlib import nullcontext

import h5py
import numpy as np

from spike_review.neo_multisegment_valid_samples import MultiSegmentPacketReader
from .methods import manifest_for, segment_map
from .recording import sources

FS = 32000
STEP = FS // 2


_HANN = np.hanning(FS)
_POSITION = np.arange(STEP) / STEP
_NOISE = np.r_[52:57, 64:69]


def _phase_model(samples, gain):
    """One-second Hann projections, spaced 0.5 s apart with one half-window of context."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, FS)[::STEP]
    spectrum = np.fft.rfft(frames * (_HANN * gain), axis=1)
    coef = spectrum[:, 60]
    noise = np.median(abs(spectrum[:, _NOISE]), axis=1)
    clear = (abs(coef) >= 3 * np.maximum(1e-8, noise)) & (
        (frames.min(axis=1) > -32767) & (frames.max(axis=1) < 32767)
    )
    delta = np.angle(coef[1:] * coef[:-1].conj())
    usable = clear[1:] & clear[:-1] & (abs(delta) < np.pi / 3)
    return np.angle(coef[:-1]) / (2 * np.pi), 30 + delta / (2 * np.pi), usable


def _bins(initial, rate, pos):
    cycles = initial + pos * rate
    # The fractional part is cycles % 1, including for negative phases.
    return ((cycles - np.floor(cycles)) * 72).astype(np.uint8)


def _expand(initial, rate, usable):
    bins = np.full((len(rate), STEP), 255, dtype=np.uint8)
    for i in np.flatnonzero(usable):
        bins[i] = _bins(initial[i], rate[i], _POSITION)
    return bins.ravel()


def phase_bins(samples, gain):
    return _expand(*_phase_model(samples, gain))


def _chunk(samples, gain, mask, lo, hi):
    """Keep the linear phase model and one validity bit per center, not the trace."""
    model = _phase_model(samples, gain)
    bins = _expand(*model)
    valid = mask[lo - 24 : hi + 49]
    if not valid.all():
        # A chunk has at most 320,073 samples including the waveform guard.
        bad = np.empty(len(valid) + 1, dtype=np.int32)
        bad[0] = 0
        np.cumsum(~valid, dtype=np.int32, out=bad[1:])
        bins[bad[74:] != bad[:-74]] = 255
    first, last = lo // FS, (hi - 1) // FS
    exposure = np.empty((last - first + 1, 72), dtype=np.int64)
    for row, sec in enumerate(range(first, last + 1)):
        section = bins[max(0, sec * FS - lo) : min(hi, (sec + 1) * FS) - lo]
        exposure[row] = np.bincount(section, minlength=72)[:72]
    return model[:2], np.packbits(bins < 72, bitorder="little"), exposure


def reference_reader(path):
    from neo.rawio import NeuralynxRawIO
    from .recording import header, HEADER, PACKET

    h = header(path)
    if (
        int(h["ADMaxValue"]) != 32767
        or h["InputInverted"] not in ("True", "False")
        or (path.stat().st_size - HEADER) % PACKET.itemsize
    ):
        raise ValueError("Invalid reference calibration or packet length.")
    raw = NeuralynxRawIO(
        dirname=str(path.parent),
        include_filenames=[path.name],
        keep_original_times=True,
        use_cache=False,
        strict_gap_mode=False,
    )
    raw.parse_header()
    ch = raw.header["signal_channels"][0]
    gain = float(ch["gain"])
    if (
        ch["sampling_rate"] != FS
        or ch["units"] != "uV"
        or ch["offset"] != 0
        or not np.isfinite(gain)
        or gain == 0
        or (gain < 0) != (h["InputInverted"] == "True")
    ):
        raise ValueError("Unverified reference scale or sample rate.")
    return MultiSegmentPacketReader(raw), gain


def histogram(parts, paths, mask, times, clock, cancel, *, cache=None):
    """Count only complete valid waveform windows. Never interpolate across a break."""
    n = parts[-1]["combined_stop"]
    if len(mask) != n or mask.dtype != np.bool_:
        raise ValueError("A matching validity mask is required.")
    events = np.zeros(72, dtype=np.int64)
    exposure = np.zeros(((n + FS - 1) // FS, 72), dtype=np.int64)
    counts = np.zeros(len(exposure), dtype=np.int64)
    if not len(times) or not np.isfinite(times).all():
        raise ValueError("No valid event times.")
    local_times = []
    active = np.zeros(len(exposure), dtype=bool)
    for part in parts:
        start = part["combined_start"]
        rel = np.rint((times - part["time_start_ms"]) * (FS / 1000)).astype(np.int64)
        local = rel[(rel >= 0) & (rel < part["combined_stop"] - start)]
        local_times.append(np.sort(local))
        active[(start + local) // FS] = True
    if sum(map(len, local_times)) != len(times):
        raise ValueError("Events fall outside the verified recording intervals.")
    previous = None
    for part, path, local in zip(parts, paths, local_times, strict=True):
        if cancel.is_set():
            raise CancelledError()
        start, stop = part["combined_start"], part["combined_stop"]
        length = stop - start
        offset = part["source_sample_start"]
        origin = part.get("original_source_sample_start", offset)
        if path != previous:
            reader, gain = reference_reader(path)
            previous = path
        i, j = np.searchsorted(reader.sample_starts, [origin, origin + length])
        if (
            i >= j
            or reader.sample_starts[i] != origin
            or reader.sample_stops[j - 1] < origin + length
            or reader.clock_gap_seconds[i + 1 : j].any()
        ):
            raise ValueError("Reference does not span this recording interval.")
        if clock is not None:
            stored = clock["source_sample_starts"]
            use = (stored >= offset) & (stored < offset + length)
            if not (
                np.array_equal(reader.sample_starts[i:j], stored[use] - offset + origin)
                and np.array_equal(
                    reader.timestamps_us[i:j], clock["packet_timestamps_us"][use]
                )
                and np.array_equal(
                    reader.valid_counts[i:j], clock["valid_sample_counts"][use]
                )
            ):
                raise ValueError("Reference packet clock differs from the sort.")
        # Process at most ten seconds of signal plus the two half-window margins.
        for a in range(STEP, length // STEP * STEP - STEP, 10 * FS):
            if cancel.is_set():
                raise CancelledError()
            b = min(a + 10 * FS, length // STEP * STEP - STEP)
            lo, hi = start + a, start + b
            if not active[lo // FS : (hi - 1) // FS + 1].any():
                continue
            key = (path, origin + a, lo, hi, gain)
            chunk = cache.get(key) if cache is not None else None
            if chunk is None:
                samples = reader.read_counts(origin + a - STEP, origin + b + STEP)[:, 0]
                chunk = _chunk(samples, gain, mask, lo, hi)
                # Keep at most ~23 MiB. Avoid sequential eviction on long recordings.
                if cache is not None and len(cache) < 512:
                    cache[key] = chunk
            (initial, rate), valid, seconds = chunk
            first = lo // FS
            exposure[first : first + len(seconds)] += seconds
            left, right = np.searchsorted(local, [a, b])
            if left == right:
                continue
            indices = local[left:right] - a
            indices = indices[((valid[indices // 8] >> (indices % 8)) & 1) != 0]
            frame, pos = np.divmod(indices, STEP)
            values = _bins(initial[frame], rate[frame], _POSITION[pos])
            events += np.bincount(values, minlength=72)
            np.add.at(counts, (lo + indices) // FS, 1)
    if not events.sum():
        raise ValueError("No events with a clear, unclipped 60 Hz reference.")
    expected = (
        exposure / np.maximum(1, exposure.sum(1, keepdims=True)) * counts[:, None]
    ).sum(0)
    return np.roll(events, 18), np.roll(expected, 18)


def reference_for(record, records):
    if not record.get("portable"):
        channel = record.get("phase_reference")
        if not channel or channel == record["channel"]:
            return None
        return dict(
            record,
            channel=channel,
            session=record.get("phase_session", record["session"]),
        )

    from ..datasets import compatible

    if not record.get("mask_verified") or record["rate"] != FS:
        return None
    refs = {
        r["channel"]: r
        for r in records
        if r.get("raw_verified")
        and r["channel"] != record["channel"]
        and compatible(record, r)
    }
    selected = record.get("phase_reference")
    if selected is None and len(refs) == 1:
        return next(iter(refs.values())).copy()
    if selected in refs:
        return refs[selected].copy()
    return None


def _signature(paths):
    result = []
    for path in paths:
        stat = path.stat()
        result.append(
            (
                path,
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    return tuple(result)


def _chunks(cache, signature):
    # One worker owns the bounded cache across groups. Never cache event membership.
    if cache is None:
        return None
    if cache.get("signature") != signature:
        cache.clear()
        cache.update(signature=signature, chunks={})
    return cache["chunks"]


def calculate(root, record, reference, times, cache=None, *, cancel):
    if record.get("portable"):
        return _portable(root, record, reference, times, cache, cancel)
    # Original Combinato folders require an explicit packet clock for every part.
    run, m, manifest = manifest_for(record)
    if (
        run.get("sample_rate_hz") != FS
        or run.get("waveform_guard_samples") != [-24, 50]
        or not m.get("source_clock")
        or not run.get("mask")
        or "ms since first retained sample" not in run.get("timestamp_units", "")
    ):
        raise ValueError(
            "A verified packet clock, sample mask and event timing are required."
        )
    parts = segment_map(run, m)
    if m.get("concatenated_segments") and parts != m["concatenated_segments"]:
        raise ValueError("Recording intervals differ from the sort.")
    for part in parts:
        if "source_sample_start" not in part:
            part["source_sample_start"] = run["source_sample_interval"][0]
    paths = sources(root, reference)
    if len(paths) == 1:
        paths *= len(parts)
    clock_path = manifest.parent / m["source_clock"]
    mask_path = manifest.parent / run["mask"]
    inputs = [clock_path, mask_path, *paths]
    signature = _signature(inputs)
    chunks = _chunks(cache, signature)
    with (
        np.load(clock_path, allow_pickle=False) as clock,
        h5py.File(mask_path, "r") as f,
    ):
        result = histogram(parts, paths, f["mask"], times, clock, cancel, cache=chunks)
    if _signature(inputs) != signature:
        raise ValueError("Phase inputs changed. Generate the plot again.")
    return result


def _portable(root, record, reference, times, cache, cancel):
    from ..datasets import mask_data, read, stamp

    if read(record["manifest"]).get("provenance", {}).get("waveform_guard_samples") != [
        -24,
        50,
    ]:
        raise ValueError("Missing or unsupported waveform guard.")
    (path,) = sources(root, reference)
    parts = [
        dict(part, source_sample_start=offset)
        for part, offset in zip(record["parts"], record["offsets"], strict=True)
    ]
    mask = mask_data(record)
    signature = _signature([record["mask"], path])
    with (
        h5py.File(record["mask"], "r")
        if record["mask"].suffix == ".h5"
        else nullcontext() as f
    ):
        result = histogram(
            parts,
            [path] * len(parts),
            mask if f is None else f["mask"],
            times,
            None,
            cancel,
            cache=_chunks(cache, signature),
        )
    if (
        _signature([record["mask"], path]) != signature
        or stamp(path) != reference["raw_verified"]
        or stamp(record["mask"]) != record["mask_verified"]
    ):
        raise ValueError("Input changed. Refresh the recording.")
    return result
