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
    times: np.ndarray, record: dict, clock: tuple[np.ndarray, np.ndarray]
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
    return (timestamps[packet] + elapsed_us) / 1000


def recorded_windows(
    record: dict, clock: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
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


def usable_ms(
    record: dict, session: dict, clock: tuple[np.ndarray, np.ndarray], cancel: Event
) -> np.ndarray:
    """True for behavior milliseconds that were recorded and not masked."""
    count, start = session["sample_count"], session["start_ms"]
    usable = np.zeros(count, dtype=bool)
    for first, last in np.rint(recorded_windows(record, clock) - start).astype(int):
        usable[max(0, first) : max(0, last + 1)] = True
    excluded = datasets.mask_intervals(record, cancel=cancel)
    if excluded is None or not len(excluded):
        return usable
    edges = to_clock_ms(excluded.ravel(), record, clock).reshape(-1, 2) - start
    # Only drop milliseconds that are masked from beginning to end.
    first = np.clip(np.ceil(edges[:, 0] + 0.5), 0, count).astype(int)
    stop = np.clip(np.floor(edges[:, 1] - 0.5) + 1, 0, count).astype(int)
    long_enough = stop > first
    change = np.zeros(count + 1, dtype=int)
    np.add.at(change, first[long_enough], 1)
    np.add.at(change, stop[long_enough], -1)
    return usable & (np.cumsum(change[:-1]) == 0)


def calculate(
    record: dict, session: dict, times: np.ndarray, cache: dict, *, cancel: Event
) -> tuple[Occupancy, SpatialFiring]:
    """Reuse the movement part while only the selected group changes."""
    key = (record["run_key"], session["id"], datasets.stamp(session["path"]))
    clock = load_clock(record)
    if cache.get("key") != key:
        cache.clear()
        occupancy = measure_occupancy(
            load_positions(session, cancel),
            usable_ms(record, session, clock, cancel),
            cancel=cancel,
        )
        cache.update(key=key, occupancy=occupancy)
    spike_ms = np.rint(to_clock_ms(times, record, clock) - session["start_ms"])
    return cache["occupancy"], spatial_firing(
        cache["occupancy"], spike_ms.astype(np.int64), cancel=cancel
    )
