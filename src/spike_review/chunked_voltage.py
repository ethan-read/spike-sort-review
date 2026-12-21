"""Lossless random access to flat int16 sorter inputs."""

from collections import OrderedDict
from concurrent.futures import CancelledError
import hashlib
from io import BytesIO
import struct
from threading import Lock

import blosc2
import numpy as np

FORMAT = "blosc2-100ms-v1"
_MAGIC = b"SRVOLT01"
_HEADER = struct.Struct("<8sQI")
# Share decoded blocks across polarities and workers, never open file handles.
_cache = OrderedDict()
_lock = Lock()
_MAX_FILES = 8
_FILE_BYTES = 8 << 20


def chunk_samples(rate):
    step = round(rate / 10)
    if not 1 <= step <= 1_000_000:
        raise ValueError("Unsupported voltage sample rate")
    return step


def npy_header(count):
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header, dict(descr="<i2", fortran_order=False, shape=(count,))
    )
    return header.getvalue()


def pack(path, count, rate, chunks):
    """Stream arbitrary byte blocks. Identity includes the canonical NPY header."""
    step = chunk_samples(rate)
    digest = hashlib.sha256(npy_header(count))
    size = 0
    tail = b""
    with path.open("xb") as stream:
        stream.write(_HEADER.pack(_MAGIC, count, step))
        offsets = [stream.tell()]

        def emit(raw):
            stream.write(
                blosc2.compress(
                    raw,
                    typesize=2,
                    clevel=5,
                    filter=blosc2.Filter.BITSHUFFLE,
                    codec=blosc2.Codec.ZSTD,
                )
            )
            offsets.append(stream.tell())

        for raw in chunks:
            digest.update(raw)
            size += len(raw)
            block = tail + raw
            end = len(block) // (2 * step) * (2 * step)
            for i in range(0, end, 2 * step):
                emit(block[i : i + 2 * step])
            tail = block[end:]
        if size != count * 2 or not count:
            raise ValueError("Voltage length mismatch")
        if tail:
            emit(tail)
        stream.write(np.asarray(offsets, dtype="<u8").tobytes())
    return digest.hexdigest()


class ChunkedVoltage:
    dtype = np.dtype("<i2")
    ndim = 1

    def __init__(self, path, count, rate, verified_stamp=None):
        from .datasets import stamp

        self.path = path
        self.stamp = stamp(path)
        if verified_stamp is not None and self.stamp != verified_stamp:
            raise ValueError("Voltage changed since verification")
        self.shape = (count,)
        self.step = chunk_samples(rate)
        n = (count + self.step - 1) // self.step
        index_start = self.stamp[2] - 8 * (n + 1)
        if count < 1 or index_start < _HEADER.size + n * 32:
            raise ValueError("Invalid voltage file size")
        with path.open("rb") as stream:
            if stream.read(_HEADER.size) != _HEADER.pack(_MAGIC, count, self.step):
                raise ValueError("Invalid voltage header")
            stream.seek(index_start)
            offsets = np.frombuffer(stream.read(8 * (n + 1)), dtype="<u8")
        lengths = np.diff(offsets)
        if (
            len(offsets) != n + 1
            or offsets[0] != _HEADER.size
            or offsets[-1] != index_start
            or np.any(lengths < 32)
            or np.any(lengths > 2 * self.step + 32)
        ):
            raise ValueError("Invalid voltage index")
        self.offsets = offsets
        self.key = (path, self.stamp, count, self.step)

    def __len__(self):
        return self.shape[0]

    def _decode(self, stream, i):
        size = int(self.offsets[i + 1] - self.offsets[i])
        expected = 2 * min(self.step, len(self) - i * self.step)
        blob = stream.read(size)
        if (
            len(blob) != size
            or struct.unpack_from("<I", blob, 4)[0] != expected
            or struct.unpack_from("<I", blob, 12)[0] != size
        ):
            raise ValueError("Invalid voltage block size")
        try:
            raw = blosc2.decompress(blob)
        except (RuntimeError, ValueError) as exc:
            raise ValueError("Damaged compressed voltage") from exc
        if len(raw) != expected:
            raise ValueError("Invalid decoded voltage length")
        return raw

    def digest(self, cancel):
        """Verify all samples without warming or evicting interactive blocks."""
        h = hashlib.sha256(npy_header(len(self)))
        with self.path.open("rb") as stream:
            stream.seek(_HEADER.size)
            for i in range(len(self.offsets) - 1):
                if cancel.is_set():
                    raise CancelledError()
                h.update(self._decode(stream, i))
        return h.hexdigest()

    def _block(self, stream, i):
        with _lock:
            blocks = _cache.setdefault(self.key, OrderedDict())
            _cache.move_to_end(self.key)
            if len(_cache) > _MAX_FILES:
                _cache.popitem(last=False)
            if i in blocks:
                blocks.move_to_end(i)
                return blocks[i]
        stream.seek(int(self.offsets[i]))
        block = np.frombuffer(self._decode(stream, i), dtype=self.dtype)
        with _lock:
            blocks[i] = block
            if len(blocks) > _FILE_BYTES // (2 * self.step):
                blocks.popitem(last=False)
        return block

    def _copy(self, stream, start, out):
        while len(out):
            i, offset = divmod(start, self.step)
            part = self._block(stream, i)[offset : offset + len(out)]
            out[: len(part)] = part
            start += len(part)
            out = out[len(part) :]

    def __getitem__(self, key):
        from .datasets import stamp

        if stamp(self.path) != self.stamp:
            raise ValueError("Voltage changed since verification")
        with self.path.open("rb") as stream:
            if isinstance(key, slice):
                start, stop, stride = key.indices(len(self))
                if stride == 1:
                    out = np.empty(max(0, stop - start), dtype=self.dtype)
                    self._copy(stream, start, out)
                    return out
                key = np.arange(start, stop, stride, dtype=np.int64)
            ix = np.asarray(key)
            if (
                ix.dtype.kind not in "iu"
                or np.any(ix >= len(self))
                or (ix.dtype.kind == "i" and np.any(ix < -len(self)))
            ):
                raise IndexError("Invalid voltage indices")
            ix = ix.astype(np.int64, copy=False)
            if np.any(ix < 0):
                ix = np.where(ix < 0, ix + len(self), ix)
            out = np.empty(ix.shape, dtype=self.dtype)
            if not ix.size:
                return out
            if ix.ndim in (1, 2) and np.all(np.diff(ix, axis=-1) == 1):
                for row, dest in zip(np.atleast_2d(ix), np.atleast_2d(out)):
                    self._copy(stream, int(row[0]), dest)
            else:
                flat = ix.ravel()
                order = np.argsort(flat)
                groups = flat[order] // self.step
                for ids in np.split(order, np.flatnonzero(np.diff(groups)) + 1):
                    i = int(flat[ids[0]]) // self.step
                    out.ravel()[ids] = self._block(stream, i)[flat[ids] % self.step]
            return out[()]
