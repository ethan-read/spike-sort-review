"""On-demand interference histograms. No report or analysis cache is consulted."""

from concurrent.futures import CancelledError

import h5py
import numpy as np

from .recording import sources
from contextlib import nullcontext
from spike_review.neo_multisegment_valid_samples import MultiSegmentPacketReader

FS = 32000
STEP = FS // 2


def phase_bins(samples, gain):
    """One-second Hann projections, spaced 0.5 s apart with one half-window of context."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, FS)[::STEP]
    spectrum = np.fft.rfft(frames * (np.hanning(FS) * gain), axis=1)
    coef = spectrum[:, 60]
    noise = np.median(abs(spectrum[:, np.r_[52:57, 64:69]]), axis=1)
    clear = (abs(coef) >= 3 * np.maximum(1e-8, noise)) & (
        (frames.min(axis=1) > -32767) & (frames.max(axis=1) < 32767)
    )
    delta = np.angle(coef[1:] * coef[:-1].conj())
    usable = clear[1:] & clear[:-1] & (abs(delta) < np.pi / 3)
    bins = np.full((len(delta), STEP), 255, dtype=np.uint8)
    pos = np.arange(STEP) / STEP
    for i in np.flatnonzero(usable):
        cycles = np.angle(coef[i]) / (2 * np.pi) + pos * (30 + delta[i] / (2 * np.pi))
        bins[i] = np.floor((cycles % 1) * 72)
    return bins.ravel()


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


def histogram(parts, paths, mask, times, clock, cancel):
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
        local_times.append(local)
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
            samples = reader.read_counts(origin + a - STEP, origin + b + STEP)[:, 0]
            bins = phase_bins(samples, gain)
            # Prefix sums reject centers whose [-24, 50) window touches excluded samples.
            bad = np.r_[0, np.cumsum(~mask[lo - 24 : hi + 49])]
            bins[bad[74:] != bad[:-74]] = 255
            for sec in range(lo // FS, (hi - 1) // FS + 1):
                section = bins[max(0, sec * FS - lo) : min(hi, (sec + 1) * FS) - lo]
                exposure[sec] += np.bincount(section, minlength=72)[:72]
            indices = local[(local >= a) & (local < b)] - a
            values = bins[indices]
            good = values < 72
            events += np.bincount(values[good], minlength=72)
            np.add.at(counts, (lo + indices[good]) // FS, 1)
    if not events.sum():
        raise ValueError("No events with a clear, unclipped 60 Hz reference.")
    expected = (
        exposure / np.maximum(1, exposure.sum(1, keepdims=True)) * counts[:, None]
    ).sum(0)
    return np.roll(events, 18), np.roll(expected, 18)


def reference_for(record, records):
    from ..datasets import compatible

    if (
        not record.get("portable")
        or not record.get("mask_verified")
        or record["rate"] != FS
    ):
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


def calculate(root, record, reference, times, *, cancel):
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
        )
    if (
        stamp(path) != reference["raw_verified"]
        or stamp(record["mask"]) != record["mask_verified"]
    ):
        raise ValueError("Input changed. Refresh the recording.")
    return result
