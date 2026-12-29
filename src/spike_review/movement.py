"""Preprocessed player positions on the recording's own packet clock. No Qt."""

import hashlib
from pathlib import Path
from threading import Event

import h5py
import numpy as np

from . import datasets
from .place_fields import Occupancy, SpatialFiring, measure_occupancy, spatial_firing

MANIFEST = "behavior.json"
TIME_ORIGIN = "packet_clock_ms"


def read_session(root: Path, path: Path) -> dict:
    """Read one behavior manifest without loading its positions."""
    data = datasets.read(path)
    if (
        data["time_origin"] != TIME_ORIGIN
        or data["sample_rate_hz"] != 1000
        or type(data["start_ms"]) is not int
        or type(data["sample_count"]) is not int
        or data["sample_count"] < 1
    ):
        raise ValueError("Unsupported behavior timing")
    return dict(
        id=data["id"],
        subject=datasets.field(data, "subject"),
        recording=datasets.field(data, "recording"),
        start_ms=data["start_ms"],
        sample_count=data["sample_count"],
        sha256=datasets.field(data, "sha256"),
        path=datasets.resolve(root, path, data["positions"]),
    )


def load_clock(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return packet start samples and timestamps after checking their fingerprint."""
    with np.load(record["clock_file"], allow_pickle=False) as clock:
        starts = clock["source_sample_starts"]
        timestamps = clock["packet_timestamps_us"]
        counts = clock["valid_sample_counts"]
    fingerprint = hashlib.sha256(
        timestamps.astype("<i8").tobytes() + counts.astype("<i8").tobytes()
    ).hexdigest()
    if fingerprint != record["clock"]:
        raise ValueError("Packet clock differs from the sort")
    return starts, timestamps


def to_clock_ms(
    times: np.ndarray,
    record: dict,
    clock: tuple[np.ndarray, np.ndarray],
    *,
    origin_ms=0,
) -> np.ndarray:
    """Map recording time to packet clock time through the original sample numbers."""
    starts, timestamps = clock
    times = np.asarray(times, dtype=float)
    origins = np.array([part["time_start_ms"] for part in record["parts"]])
    part = np.clip(np.searchsorted(origins, times, side="right") - 1, 0, None)
    samples = (times - origins[part]) * record["rate"] / 1000
    samples += np.array(record["offsets"])[part]
    packet = np.clip(np.searchsorted(starts, samples, side="right") - 1, 0, None)
    elapsed_us = (samples - starts[packet]) * 1e6 / record["rate"]
    # Subtract the epoch in integer microseconds before adding sub-ms offsets.
    relative_us = timestamps[packet].astype(np.int64) - origin_ms * 1000
    return (relative_us + elapsed_us) / 1000


def recorded_windows(record: dict, clock: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    # The end of a window belongs to its last sample, not to the next segment.
    sample_ms = 1000 / record["rate"]
    windows = np.array(datasets.windows(record)) - [0, sample_ms]
    return to_clock_ms(windows.ravel(), record, clock).reshape(-1, 2)


def attach(record: dict) -> None:
    """Keep the sessions of this subject that overlap with the recording."""
    sessions = record["behavior"]
    record["behavior"] = []
    if not sessions or not record["clock_file"] or not record["parts"]:
        return
    try:
        windows = recorded_windows(record, load_clock(record))
    except (OSError, ValueError, KeyError) as exc:
        record["warning"] += f" · movement unavailable ({exc})"
        return
    record["behavior"] = sorted(
        (
            session
            for session in sessions
            if any(
                start < session["start_ms"] + session["sample_count"]
                and stop > session["start_ms"]
                for start, stop in windows
            )
        ),
        key=lambda s: (s["recording"] != record["session"], s["start_ms"]),
    )


def load_positions(session: dict, cancel: Event) -> np.ndarray:
    if datasets.digest(session["path"], cancel, {}) != session["sha256"]:
        raise ValueError("Behavior checksum mismatch")
    with h5py.File(session["path"], "r") as f:
        datasets._check_storage(f)
        positions = f["positions"][()]
    if positions.shape != (session["sample_count"], 3):
        raise ValueError("Behavior length differs from its manifest")
    return positions


def valid_spans(record: dict, cancel: Event) -> np.ndarray:
    """Half-open intervals on the event axis, split at every segment and mask."""
    excluded = datasets.mask_intervals(record, cancel=cancel)
    windows = np.asarray(datasets.windows(record))
    if excluded is None or not len(excluded):
        return windows
    spans = []
    for begin, end in windows:
        first = np.searchsorted(excluded[:, 1], begin, side="right")
        stop = np.searchsorted(excluded[:, 0], end)
        edges = np.clip(excluded[first:stop], begin, end)
        spans.append(np.r_[begin, edges.ravel(), end].reshape(-1, 2))
    valid = np.concatenate(spans)
    return valid[valid[:, 1] > valid[:, 0]]


def exposure_ms(record, session, clock, spans):
    """Integrate valid time in bins centered on the behavior timestamps."""
    count = session["sample_count"]
    # Map the final sample before advancing to the exclusive end. The next
    # sample may be in another segment, across a packet-clock gap.
    step = 1000 / record["rate"]
    edges = to_clock_ms(
        (spans - [0, step]).ravel(), record, clock, origin_ms=session["start_ms"]
    ).reshape(-1, 2)
    edges += [0.5, 0.5 + step]
    edges = np.clip(edges, 0, count)
    # A span contributes one ms to interior bins and fractions at its ends.
    changes = np.zeros(count + 1, dtype=np.int64)
    partial = np.zeros(count + 1)
    for edge, sign in zip(edges.T, (1, -1)):
        index = edge.astype(np.int64)
        np.add.at(changes, index, sign)
        np.add.at(partial, index, sign * (index - edge))
    return np.clip(np.cumsum(changes[:-1]) + partial[:-1], 0, 1)


def occupancy_key(record, session):
    """Include all inputs to the mapping, even after reopening the same run."""
    mask = record.get("mask") if record.get("mask_verified") else None
    return (
        record["run_key"],
        record["rate"],
        tuple(record["offsets"]),
        tuple(datasets.windows(record)),
        record["clock"],
        record["clock_file"],
        datasets.stamp(record["clock_file"]),
        mask,
        record.get("mask_verified"),
        datasets.stamp(mask) if mask is not None else None,
        session["id"],
        session["start_ms"],
        session["sample_count"],
        session["sha256"],
        session["path"],
        datasets.stamp(session["path"]),
    )


def calculate(
    record: dict, session: dict, times: np.ndarray, cache: dict, *, cancel: Event
) -> tuple[Occupancy, SpatialFiring]:
    """Reuse the movement part while only the selected group changes."""
    key = occupancy_key(record, session)
    clock = load_clock(record)
    if cache.get("key") != key:
        cache.clear()
        spans = valid_spans(record, cancel)
        occupancy = measure_occupancy(
            load_positions(session, cancel),
            exposure_ms(record, session, clock, spans),
            cancel=cancel,
        )
        cache.update(key=key, occupancy=occupancy, spans=spans)
    # Check exact event times before rounding to a behavior position.
    spans = cache["spans"]
    valid = np.searchsorted(spans.ravel(), times, side="right") % 2 == 1
    spike_ms = np.full(len(times), -1, dtype=np.int64)
    relative = to_clock_ms(times[valid], record, clock, origin_ms=session["start_ms"])
    spike_ms[valid] = np.floor(relative + 0.5).astype(np.int64)
    return cache["occupancy"], spatial_firing(
        cache["occupancy"], spike_ms, cancel=cancel
    )
