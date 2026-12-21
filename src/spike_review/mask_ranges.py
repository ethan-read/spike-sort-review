"""Bounded, read-only index of excluded sample ranges for compressed masks."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from threading import Lock

import h5py
import numpy as np

from .mask_io import MaskArray

# At most 32 MiB of retained indices. Dense masks use the original reader.
_DATASET = "excluded_sample_ranges_v1"
_MAX_ENTRIES = 32
_MAX_BYTES = 1 << 20
_cache = OrderedDict()
_lock = Lock()


def _build(mask, cancel):
    """Return [start, stop) pairs in concatenated sample coordinates."""
    pieces = []
    count = offset = 0
    previous = True
    for block in mask.iter_chunks(min(mask.chunk_samples, 2_000_000)):
        if cancel.is_set():
            raise CancelledError()
        if previous != block[0]:
            pieces.append(np.array([offset], dtype=np.int64))
            count += 1
        changes = np.flatnonzero(block[1:] != block[:-1])
        count += len(changes)
        if (count + count % 2) * 8 > _MAX_BYTES:
            return None
        if changes.size:
            pieces.append(changes + (offset + 1))
        previous = block[-1]
        offset += len(block)
    if offset != len(mask):
        raise ValueError("Mask length changed. Refresh the recording.")
    if not previous:
        pieces.append(np.array([offset], dtype=np.int64))
    edges = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
    ranges = edges.reshape(-1, 2)
    ranges.flags.writeable = False
    return ranges


def add_export_index(mask, cancel):
    """Only called on a new, unpublished copy, before hashing the HDF5 file."""
    ranges = _build(mask, cancel)
    if ranges is None:
        return
    with h5py.File(mask.path, "r+") as f:
        options = (
            dict(compression="gzip", shuffle=True, fletcher32=True)
            if len(ranges)
            else {}
        )
        f.create_dataset(_DATASET, data=ranges, **options)
    if not np.array_equal(_read_index(mask), ranges):
        raise ValueError("Mask range index failed readback")


def _read_index(mask):
    with h5py.File(mask.path, "r") as f:
        if _DATASET not in f:
            return None
        if not isinstance(f.get(_DATASET, getlink=True), h5py.HardLink):
            raise ValueError("Expected inline mask index")
        ds = f[_DATASET]
        if (
            not isinstance(ds, h5py.Dataset)
            or ds.is_virtual
            or ds.external
            or ds.dtype.kind != "i"
            or ds.dtype.itemsize != 8
            or ds.shape[1:] != (2,)
            or ds.nbytes > _MAX_BYTES
        ):
            raise ValueError("Invalid mask index format")
        ranges = ds[:]
    if len(ranges) and (
        ranges[0, 0] < 0
        or ranges[-1, 1] > len(mask)
        or np.any(ranges.ravel()[1:] <= ranges.ravel()[:-1])
    ):
        raise ValueError("Invalid exclusion boundaries")
    ranges.flags.writeable = False
    return ranges


def validate_export_index(mask, cancel):
    """Offline integrity check. Opening a verified bundle need not repeat this scan."""
    stored = _read_index(mask)
    if stored is not None and not np.array_equal(stored, _build(mask, cancel)):
        raise ValueError("Exclusion ranges disagree with the saved mask")


def excluded_ranges(mask, cancel):
    """Cache only sample indices. Segment timing is always applied by the caller."""
    if cancel.is_set():
        raise CancelledError()
    if not isinstance(mask, MaskArray):
        return None
    from .datasets import stamp

    current = stamp(mask.path)
    verified = getattr(mask, "verified_stamp", None)
    if verified is not None and current != verified:
        raise ValueError("Mask changed. Refresh the recording.")
    key = (mask.path.resolve(), current, len(mask), verified is not None)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]

    # Workers may read unrelated masks concurrently. Never hold a lock during I/O.
    ranges = _read_index(mask) if verified is not None else None
    if ranges is None:
        ranges = _build(mask, cancel)
    if cancel.is_set():
        raise CancelledError()
    if stamp(mask.path) != key[1]:
        raise ValueError("Mask changed while reading. Refresh the recording.")
    with _lock:
        _cache[key] = ranges
        if len(_cache) > _MAX_ENTRIES:
            _cache.popitem(last=False)
    return ranges


def overlaps(ranges, lower, upper):
    """Both event bounds are inclusive. Skip ranges ending at the lower bound."""
    ends_before = np.searchsorted(ranges[:, 1], lower, side="right")
    starts_by_end = np.searchsorted(ranges[:, 0], upper, side="right")
    return starts_by_end > ends_before


def intervals_ms(ranges, parts, rate):
    """Split exclusions at joins before applying each segment's time origin."""
    spans = []
    for part in parts:
        begin, end = part["combined_start"], part["combined_stop"]
        first = np.searchsorted(ranges[:, 1], begin, side="right")
        stop = np.searchsorted(ranges[:, 0], end)
        clipped = np.clip(ranges[first:stop], begin, end)
        spans.append((clipped - begin) * 1000 / rate + part["time_start_ms"])
    return np.concatenate(spans)
