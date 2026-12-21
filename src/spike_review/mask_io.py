"""Portable, chunked HDF5 storage for boolean sample masks.

Mask files are one-dimensional boolean arrays stored as a compressed HDF5
``/mask`` dataset. Readers fetch only requested slices/chunks and deliberately
reject uncompressed or legacy ``.npy`` files so newly migrated workflows do
not quietly fall back to the old storage format.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np


DATASET = "mask"
FORMAT_ID = "place-cell-boolean-mask"
SCHEMA_VERSION = 1
CHUNK_SAMPLES = 2_000_000
GZIP_LEVEL = 6


def _materialize_masks(value):
    if isinstance(value, MaskArray):
        return np.asarray(value)
    if isinstance(value, tuple):
        return tuple(_materialize_masks(item) for item in value)
    if isinstance(value, list):
        return [_materialize_masks(item) for item in value]
    if isinstance(value, dict):
        return {key: _materialize_masks(item) for key, item in value.items()}
    return value


def _check_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError(f"Mask files must use .h5 or .hdf5, got {path}")
    return path


def _read_metadata(path: str | Path) -> tuple[tuple[int, ...], int]:
    path = _check_path(path)
    with h5py.File(path, "r") as h5:
        if h5.attrs.get("format_id", "") != FORMAT_ID:
            raise ValueError(f"Not a {FORMAT_ID} file: {path}")
        if int(h5.attrs.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported mask schema in {path}")
        if DATASET not in h5:
            raise ValueError(f"Missing /{DATASET} dataset in {path}")
        ds = h5[DATASET]
        if ds.ndim != 1 or ds.shape[0] <= 0 or ds.dtype != np.dtype(bool):
            raise ValueError(f"Mask must be a non-empty one-dimensional bool array: {path}")
        if ds.compression != "gzip" or ds.compression_opts != GZIP_LEVEL:
            raise ValueError(f"Mask dataset is not gzip level {GZIP_LEVEL} compressed: {path}")
        if ds.chunks is None or not ds.fletcher32:
            raise ValueError(f"Mask dataset must be chunked and checksummed: {path}")
        return tuple(ds.shape), int(ds.chunks[0])


class MaskArray(np.lib.mixins.NDArrayOperatorsMixin):
    """Array-like, read-only view of a compressed mask.

    The wrapper opens files only for each requested read, so callers cannot
    leak HDF5 handles. Basic slices are read directly; arbitrary integer
    indexing preserves NumPy order and duplicate indices.
    """

    dtype = np.dtype(bool)
    ndim = 1
    __array_priority__ = 1000

    def __init__(self, path: str | Path):
        self.path = _check_path(path)
        self.shape, self.chunk_samples = _read_metadata(self.path)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 1:
                return np.asarray(self)[key]
            key = key[0]

        if isinstance(key, slice):
            step = 1 if key.step is None else key.step
            if step == 0:
                raise ValueError("slice step cannot be zero")
            if step > 0:
                with h5py.File(self.path, "r") as h5:
                    return h5[DATASET][key]
            return np.asarray(self)[key]

        indices = np.asarray(key)
        if key is Ellipsis or key is None:
            return np.asarray(self)[key]
        if indices.ndim == 0 and indices.dtype.kind in "iu":
            index = int(indices)
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError("mask index out of range")
            with h5py.File(self.path, "r") as h5:
                return h5[DATASET][index]

        if indices.dtype.kind == "b":
            return np.asarray(self)[key]
        if indices.dtype.kind not in "iu":
            raise IndexError("mask indices must be integers, slices, or booleans")

        original_shape = indices.shape
        if indices.dtype.kind == "u" and np.any(indices >= len(self)):
            raise IndexError("mask index out of range")
        flat = indices.astype(np.int64, copy=False).ravel()
        normalized = np.where(flat < 0, flat + len(self), flat)
        if np.any((normalized < 0) | (normalized >= len(self))):
            raise IndexError("mask index out of range")
        if not normalized.size:
            return np.empty(original_shape, dtype=bool)
        unique, inverse = np.unique(normalized, return_inverse=True)
        with h5py.File(self.path, "r") as h5:
            values = h5[DATASET][unique]
        return values[inverse].reshape(original_shape)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        with h5py.File(self.path, "r") as h5:
            values = h5[DATASET][...]
        if dtype is not None:
            values = values.astype(dtype, copy=False)
        if copy:
            values = values.copy()
        return values

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        arrays = tuple(_materialize_masks(value) for value in inputs)
        out = kwargs.get("out")
        if out is not None and any(isinstance(value, MaskArray) for value in out):
            raise TypeError("MaskArray is read-only; provide a NumPy array for ufunc out")
        kwargs = {key: (_materialize_masks(value) if key != "out" else value)
                  for key, value in kwargs.items()}
        return getattr(ufunc, method)(*arrays, **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        if func is np.count_nonzero:
            array = args[0]
            axis = kwargs.get("axis", args[1] if len(args) > 1 else None)
            if isinstance(array, MaskArray) and axis is None:
                return int(array.sum())
        if func is np.sum and args and isinstance(args[0], MaskArray):
            array = args[0]
            axis = kwargs.get("axis", args[1] if len(args) > 1 else None)
            dtype = kwargs.get("dtype", args[2] if len(args) > 2 else None)
            out = kwargs.get("out", args[3] if len(args) > 3 else None)
            keepdims = kwargs.get("keepdims", args[4] if len(args) > 4 else False)
            initial = kwargs.get("initial", args[5] if len(args) > 5 else 0)
            where = kwargs.get("where", args[6] if len(args) > 6 else True)
            return array.sum(axis=axis, dtype=dtype, out=out, keepdims=keepdims,
                             initial=initial, where=where)

        arrays = tuple(_materialize_masks(value) for value in args)
        options = {key: _materialize_masks(value) for key, value in kwargs.items()}
        return func(*arrays, **options)

    def iter_chunks(self, chunk_samples: int | None = None) -> Iterator[np.ndarray]:
        size = self.chunk_samples if chunk_samples is None else int(chunk_samples)
        if size <= 0:
            raise ValueError("chunk_samples must be positive")
        with h5py.File(self.path, "r") as h5:
            ds = h5[DATASET]
            for start in range(0, len(self), size):
                yield ds[start : min(start + size, len(self))]

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=0, where=True):
        full_axis = axis is None or (isinstance(axis, (int, np.integer)) and axis in (0, -1))
        if (full_axis and dtype is None and out is None and not keepdims
                and np.isscalar(initial) and initial == 0 and where is True):
            total = sum(int(np.count_nonzero(chunk)) for chunk in self.iter_chunks())
            return np.asarray(total, dtype=np.int64)[()]
        if isinstance(where, MaskArray):
            where = np.asarray(where)
        return np.asarray(self).sum(axis=axis, dtype=dtype, out=out, keepdims=keepdims,
                                    initial=initial, where=where)

    def any(self, *args, **kwargs):
        if not args and not kwargs:
            return any(bool(np.any(chunk)) for chunk in self.iter_chunks())
        return np.asarray(self).any(*args, **kwargs)

    def all(self, *args, **kwargs):
        if not args and not kwargs:
            return all(bool(np.all(chunk)) for chunk in self.iter_chunks())
        return np.asarray(self).all(*args, **kwargs)

    def mean(self, *args, **kwargs):
        if not args and not kwargs:
            return self.sum() / len(self)
        return np.asarray(self).mean(*args, **kwargs)

    def copy(self):
        return np.asarray(self).copy()

    def astype(self, dtype, copy=True):
        return np.asarray(self).astype(dtype, copy=copy)


class MaskWriter:
    """Writable chunked mask dataset with a small memmap-like interface."""

    def __init__(self, path: str | Path, shape: tuple[int, ...], chunk_samples: int):
        checked = _check_path(path)
        # Keep aliases intact when replacing a mask through a symlink path.
        self.path = checked.resolve() if checked.is_symlink() else checked
        shape = tuple(int(x) for x in shape)
        if len(shape) != 1 or shape[0] <= 0:
            raise ValueError("Mask shape must be a non-empty one-dimensional shape")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.stem}.", suffix=".partial.h5",
                                         dir=self.path.parent)
        os.close(fd)
        self._temporary = Path(temporary)
        self._file = None
        self._dataset = None
        try:
            self._file = h5py.File(self._temporary, "w")
            self._file.attrs["format_id"] = FORMAT_ID
            self._file.attrs["schema_version"] = SCHEMA_VERSION
            self._file.attrs["logical_dtype"] = "bool"
            self._file.attrs["chunk_samples"] = min(int(chunk_samples), shape[0])
            self._dataset = self._file.create_dataset(
                DATASET,
                shape=shape,
                dtype=np.bool_,
                chunks=(min(int(chunk_samples), shape[0]),),
                compression="gzip",
                compression_opts=GZIP_LEVEL,
                fletcher32=True,
                fillvalue=False,
            )
        except BaseException:
            self.abort()
            raise

    @property
    def shape(self):
        return self._dataset.shape

    @property
    def dtype(self):
        return self._dataset.dtype

    @property
    def ndim(self):
        return self._dataset.ndim

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        return self._dataset[key]

    def __setitem__(self, key, value):
        values = np.asarray(value)
        if values.dtype != np.dtype(bool):
            raise TypeError("Mask values must have bool dtype")
        self._dataset[key] = values

    def flush(self):
        self._file.flush()

    def close(self):
        if self._file is not None:
            file = self._file
            self._file = None
            try:
                file.flush()
                file.close()
                os.replace(self._temporary, self.path)
                self._temporary = None
            except BaseException:
                try:
                    file.close()
                finally:
                    self.abort()
                raise

    def abort(self):
        if self._file is not None:
            file = self._file
            self._file = None
            try:
                file.close()
            except Exception:
                pass
        if self._temporary is not None:
            self._temporary.unlink(missing_ok=True)
            self._temporary = None

    def __array__(self, dtype=None, copy=None):
        values = self._dataset[...]
        if dtype is not None:
            values = values.astype(dtype, copy=False)
        if copy:
            values = values.copy()
        return values

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def __del__(self):
        try:
            self.abort()
        except Exception:
            pass


def open_mask(path: str | Path) -> MaskArray:
    """Open and validate a compressed-only mask."""
    return MaskArray(path)


def load_mask(path: str | Path, mmap_mode=None, allow_pickle: bool = False) -> MaskArray:
    """NumPy-load-shaped API for code that used to call ``np.load`` on masks."""
    if allow_pickle:
        raise ValueError("Pickled mask loading is not supported")
    # mmap_mode is accepted for migration of call sites; HDF5 provides its own
    # chunked partial reads and does not use NumPy's .npy memory mapping.
    del mmap_mode
    return open_mask(path)


def create_mask(
    path: str | Path,
    mode: str = "w+",
    dtype=bool,
    shape: tuple[int, ...] | None = None,
    chunk_samples: int = CHUNK_SAMPLES,
) -> MaskWriter:
    """Create a new compressed mask; signature parallels ``open_memmap``."""
    if mode not in {"w", "w+"}:
        raise ValueError("Compressed masks are created with mode='w' or 'w+'")
    if np.dtype(dtype) != np.dtype(bool):
        raise TypeError("Compressed masks support boolean dtype only")
    if shape is None:
        raise ValueError("shape is required when creating a compressed mask")
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    return MaskWriter(path, shape, chunk_samples)


def save_mask(path: str | Path, values, chunk_samples: int = CHUNK_SAMPLES) -> Path:
    """Write a boolean array as compressed HDF5, copying it in chunks."""
    path = _check_path(path)
    if path.is_symlink():
        path = path.resolve()
    shape = tuple(values.shape) if hasattr(values, "shape") else tuple(np.shape(values))
    if len(shape) != 1 or shape[0] <= 0:
        raise ValueError("Mask must be a non-empty one-dimensional array")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".partial.h5", dir=path.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    temporary.unlink()
    writer = create_mask(temporary, shape=shape, chunk_samples=chunk_samples)
    try:
        for start in range(0, shape[0], chunk_samples):
            stop = min(start + chunk_samples, shape[0])
            chunk = np.asarray(values[start:stop])
            if chunk.dtype != np.dtype(bool):
                raise TypeError("Mask values must have bool dtype")
            writer[start:stop] = chunk
        writer.close()
        open_mask(temporary)
        os.replace(temporary, path)
    except BaseException:
        writer.abort()
        temporary.unlink(missing_ok=True)
        raise
    return path
