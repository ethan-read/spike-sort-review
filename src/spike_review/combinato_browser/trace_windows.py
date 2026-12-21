"""Validated, bounded reads of continuous recording samples for GUI workers."""

from collections import deque
from concurrent.futures import CancelledError
from zipfile import ZipFile

import numpy as np


def _archive_shape(path, key):
    """Read an NPY header from an NPZ without inflating the full trace."""
    with ZipFile(path) as archive, archive.open(key + ".npy") as stream:
        return read_trace_header(stream)


def read_trace_header(stream):
    """Leave the stream positioned at the first sample."""
    from numpy.lib import format as npformat

    version = npformat.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = npformat.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        shape, _, dtype = npformat.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY version {version}")
    return shape, np.dtype(dtype)


def _source_length(source):
    """Validate trace shape and timing metadata without decompressing sample data."""
    if not hasattr(source, "sample_count"):
        return len(source.data)  # lightweight synthetic sources in tests
    if source.source_files:
        for item in source.source_files:
            path = item["resolved_path"]
            if source.source_format == "npy":
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                shape, dtype = array.shape, array.dtype
            else:
                shape, dtype = _archive_shape(path, source.array_key)
                with np.load(path, allow_pickle=False) as saved:
                    if (
                        int(saved["source_sample_start"]) != int(item["source_sample_start"])
                        or float(saved["sampling_rate_hz"]) != source.sample_rate
                        or float(saved["uv_per_count"]) != source.uv_per_count
                    ):
                        raise ValueError(f"Canonical cleaned input metadata does not match {path}")
            if dtype != np.dtype("int16") or shape != (int(item["sample_count"]),):
                raise ValueError(f"Canonical cleaned input samples do not match {path}")
        return source.sample_count
    if source.sample_count is not None:
        from ..chunked_voltage import FORMAT

        if source.source_format == FORMAT:
            return len(source.data)
        array = np.load(source.path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.dtype("<i2") or array.shape != (source.sample_count,):
            raise ValueError(
                "Saved regression residual does not match the expected int16 sample count"
            )
        return source.sample_count
    key = "clean_counts" if source.expected_archive_count is not None else "clean_uv"
    shape, dtype = _archive_shape(source.path, key)
    if len(shape) != 1:
        raise ValueError("Saved trace is not one-dimensional")
    with np.load(source.path, allow_pickle=False) as saved:
        if source.expected_archive_count is not None and (
            dtype != np.dtype("int16")
            or shape != (source.expected_archive_count,)
            or float(saved["uv_per_count"]) != source.uv_per_count
        ):
            raise ValueError("Restored trace does not match its scale or sample count metadata")
        if "source_sample_start" in saved and "sampling_rate_hz" in saved:
            if (
                int(saved["source_sample_start"]) != source.start
                or float(saved["sampling_rate_hz"]) != source.sample_rate
            ):
                raise ValueError(
                    "Sorted input start or sample rate does not match the saved cleaned trace"
                )
        elif source.verified_legacy_length is None or shape != (source.verified_legacy_length,):
            raise ValueError("Saved trace timing is not verified by its archive or run metadata")
    return shape[0]


class ArchiveWindows:
    """Stream a validated 1-D NPZ member forward, retaining up to 8 MiB."""

    def __init__(self, path, key, length):
        self.path, self.key, self.length = path, key, length
        self.blocks = deque(maxlen=32)
        self.stream = None
        self.end = 0

    def _restart(self):
        if self.stream is not None:
            self.stream.close()
        self.stream = None
        self.blocks.clear()
        self.end = 0
        # ZipExtFile keeps the underlying file open until the member closes.
        with ZipFile(self.path) as archive:
            stream = archive.open(self.key + ".npy")
        try:
            shape, dtype = read_trace_header(stream)
            if shape != (self.length,) or dtype.kind not in "iuf":
                raise ValueError("Invalid trace shape or sample type")
        except Exception:
            stream.close()
            raise
        self.stream = stream
        self.dtype = dtype

    def window(self, start, stop, cancel):
        if not 0 <= start < stop <= self.length:
            raise ValueError("Window outside trace")
        if self.stream is None or (self.blocks and start < self.blocks[0][0]):
            self._restart()
        while self.end < stop:
            if cancel.is_set():
                raise CancelledError()
            count = min(262144 // self.dtype.itemsize, self.length - self.end)
            try:
                block = np.frombuffer(self.stream.read(count * self.dtype.itemsize), self.dtype)
                if len(block) != count:
                    raise ValueError("Truncated trace")
            except Exception:
                self.stream.close()
                self.stream = None
                raise
            self.blocks.append((self.end, block))
            self.end += count
        return np.concatenate([block[max(0, start - pos):stop - pos]
                               for pos, block in self.blocks
                               if pos < stop and pos + len(block) > start])


def trace_view(source, cancel, length=None):
    """Keep the native mmap/FIR path for single NPY inputs."""
    if not hasattr(source, "sample_count") or (
        not source.source_files and source.sample_count is not None
    ):
        return source.data
    if length is None:
        length = _source_length(source)
    return SegmentedTrace(source, length, cancel)


class SegmentedTrace:
    """One open part at a time. Callers supply segment-local slices or waveform rows."""

    def __init__(self, source, length, cancel):
        self.cancel = cancel
        self.length = length
        self.current = None
        self.reader = None
        if source.source_files:
            self.files = [item["resolved_path"] for item in source.source_files]
            self.ends = np.cumsum([int(item["sample_count"]) for item in source.source_files])
            self.key = source.array_key if source.source_format == "npz" else None
        else:
            self.files = [source.path]
            self.ends = np.array([length])
            self.key = "clean_counts" if source.expected_archive_count is not None else "clean_uv"
        if self.ends[-1] != length:
            raise ValueError("Combined trace length differs from saved segment lengths")

    def __len__(self):
        return self.length

    def _read(self, start, stop):
        if self.cancel.is_set():
            raise CancelledError()
        part = int(np.searchsorted(self.ends, start, side="right"))
        if not 0 <= start < stop <= self.length or stop > self.ends[part]:
            raise ValueError("Window outside recording segment")
        origin = int(self.ends[part - 1]) if part else 0
        if self.current != part:
            path = self.files[part]
            size = int(self.ends[part]) - origin
            if self.key is None:
                self.reader = np.load(path, mmap_mode="r", allow_pickle=False)
            else:
                self.reader = ArchiveWindows(path, self.key, size)
            self.current = part
        start, stop = start - origin, stop - origin
        if self.key is None:
            return self.reader[start:stop]
        # Even long RMS slices must fit in the rolling decompression buffer.
        chunks = [self.reader.window(i, min(i + 262144, stop), self.cancel)
                  for i in range(start, stop, 262144)]
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def __getitem__(self, indices):
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.length)
            if step != 1:
                raise ValueError("Expected a contiguous trace slice")
            return self._read(start, stop)
        rows = np.asarray(indices)
        if rows.ndim != 2 or not np.all(np.diff(rows, axis=1) == 1):
            raise ValueError("Expected contiguous waveform rows")
        if not len(rows):
            return np.empty(rows.shape)
        # Read forward once even for random samples and pinned PCA selections.
        result = None
        for i in np.argsort(rows[:, 0]):
            wave = self._read(int(rows[i, 0]), int(rows[i, -1]) + 1)
            if result is None:
                result = np.empty(rows.shape, dtype=wave.dtype)
            result[i] = wave
        return result
