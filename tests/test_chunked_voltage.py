from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from spike_review import chunked_voltage as cv


class VoltageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "stored signal.srv"
        self.x = np.random.default_rng(101).integers(-32768, 32768, 12817, dtype="<i2")
        raw = self.x.tobytes()
        self.sha = cv.pack(
            self.path,
            len(self.x),
            32000,
            (raw[i : i + 511] for i in range(0, len(raw), 511)),
        )
        self.v = cv.ChunkedVoltage(self.path, len(self.x), 32000)
        cv._cache.clear()
        self.addCleanup(cv._cache.clear)

    def test_exact_windows_and_parallel_reads(self):
        self.assertEqual(self.v.digest(Event()), self.sha)
        self.assertFalse(cv._cache)
        keys = [
            0,
            -1,
            slice(3, 3),
            slice(3000, 11000),
            slice(None, None, -7),
            np.array([[3199, 3200], [12815, 12816]]),
            np.array([[2, 4, 6], [9000, 3, 3]]),
        ]
        with ThreadPoolExecutor(3) as pool:
            for key, actual in zip(keys, pool.map(self.v.__getitem__, keys)):
                np.testing.assert_array_equal(actual, self.x[key])
        with self.assertRaises(IndexError):
            self.v[len(self.x)]

    def test_cache_and_cancel(self):
        with (
            patch.object(cv, "_FILE_BYTES", 12800),
            patch.object(self.v, "_decode", wraps=self.v._decode) as decode,
        ):
            self.v[3199:3201]
            self.v[3199:3201]
            self.assertEqual(decode.call_count, 2)
            self.v[6500:6600]
            self.assertEqual(len(cv._cache[self.v.key]), 2)
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            self.v.digest(cancel)

    def test_bad_header_index_and_block(self):
        original = self.path.read_bytes()
        for pos in (0, -8, cv._HEADER.size + 4):
            raw = bytearray(original)
            raw[pos] ^= 1
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                cv.ChunkedVoltage(self.path, len(self.x), 32000).digest(Event())
