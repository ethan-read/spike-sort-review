"""The fast path must agree with direct sample selection, including at joins."""

from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np

from spike_review import datasets, mask_io, mask_ranges
from spike_review.combinato_browser.wire_means import _event_mask_valid
from spike_review.combinato_browser.wire_store import input_snapshot


class RangeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "exclusions.h5"
        self.cancel = Event()
        self.parts = [
            dict(combined_start=0, combined_stop=2000, time_start_ms=0.0),
            dict(combined_start=2000, combined_stop=4000, time_start_ms=200.123),
        ]
        self.addCleanup(mask_ranges._cache.clear)
        mask_ranges._cache.clear()

    def save(self, values, indexed=False):
        mask_io.save_mask(self.path, values, chunk_samples=250)
        if indexed:
            mask_ranges.add_export_index(mask_io.load_mask(self.path), self.cancel)
        return dict(
            mask=self.path,
            mask_verified=datasets.stamp(self.path),
            parts=self.parts,
            rate=32000,
        )

    def test_fractional_times_and_precise_inclusive_bounds(self):
        rng = np.random.default_rng(2026)
        data = rng.random(4000) > 0.012
        data[249:251] = data[1998:2002] = False
        times = np.concatenate(
            [
                rng.uniform(-2, 270, 12000),
                np.arange(2000) / 32,
                200.123 + np.arange(2000) / 32,
            ]
        )
        expected = _event_mask_valid((data, self.parts, 32000), times, self.cancel)
        self.assertTrue(expected.any() and not expected.all())
        for indexed in (False, True):
            mask = datasets.mask_data(self.save(data, indexed))
            actual = _event_mask_valid((mask, self.parts, 32000), times, self.cancel)
            np.testing.assert_array_equal(expected, actual)

    def test_timeline_splits_at_join_and_reuses_index(self):
        data = np.ones(4000, bool)
        data[:250] = data[1999:2001] = data[3750:] = False
        record = self.save(data)
        intervals = datasets.mask_intervals(record, cancel=self.cancel)
        np.testing.assert_allclose(
            intervals,
            [
                [0, 250 / 32],
                [1999 / 32, 62.5],
                [200.123, 200.123 + 1 / 32],
                [200.123 + 1750 / 32, 200.123 + 62.5],
            ],
        )
        with patch.object(mask_ranges, "_build", side_effect=AssertionError):
            r = mask_ranges.excluded_ranges(datasets.mask_data(record), self.cancel)
            np.testing.assert_array_equal(r, [[0, 250], [1999, 2001], [3750, 4000]])
            self.assertFalse(r.flags.writeable)

    def test_verified_embedded_index_needs_no_scan(self):
        for state in (False, True):
            record = self.save(np.full(4000, state), True)
            with patch.object(mask_ranges, "_build", side_effect=AssertionError):
                mask = datasets.mask_data(record)
                actual = _event_mask_valid(
                    (mask, self.parts, 32000), np.array([10.0, 210.0]), self.cancel
                )
                np.testing.assert_array_equal(actual, [state, state])

    def test_dense_masks_fall_back_to_original_lookup(self):
        data = np.arange(4000) % 2 == 0
        with patch.object(mask_ranges, "_MAX_BYTES", 16):
            mask = datasets.mask_data(self.save(data, True))
            self.assertIsNone(mask_ranges.excluded_ranges(mask, self.cancel))
            self.assertFalse(
                _event_mask_valid(
                    (mask, self.parts, 32000), np.array([12.0]), self.cancel
                )[0]
            )

    def test_replacement_invalidates_index_and_saved_means(self):
        old = self.save(np.ones(4000, bool))
        mask = datasets.mask_data(old)
        self.assertEqual(len(mask_ranges.excluded_ranges(mask, self.cancel)), 0)
        new = self.save(np.zeros(4000, bool))
        with self.assertRaisesRegex(ValueError, "changed"):
            mask_ranges.excluded_ranges(mask, self.cancel)
        with patch.object(datasets, "wires", return_value={"A": old}):
            with self.assertRaisesRegex(ValueError, "changed"):
                input_snapshot(dict(portable=True), [])
        np.testing.assert_array_equal(
            mask_ranges.excluded_ranges(datasets.mask_data(new), self.cancel),
            [[0, 4000]],
        )

    def test_malformed_embedded_index_and_cancellation(self):
        data = np.ones(4000, bool)
        data[200:300] = False
        record = self.save(data, True)
        with h5py.File(self.path, "r+") as f:
            f[mask_ranges._DATASET][0] = [200, 299]
        with self.assertRaisesRegex(ValueError, "disagree"):
            mask_ranges.validate_export_index(mask_io.load_mask(self.path), self.cancel)
        with h5py.File(self.path, "r+") as f:
            f[mask_ranges._DATASET][0] = [300, 290]
        record["mask_verified"] = datasets.stamp(self.path)
        mask = datasets.mask_data(record)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            mask_ranges.excluded_ranges(mask, self.cancel)
        self.cancel.set()
        with self.assertRaises(CancelledError):
            mask_ranges.excluded_ranges(mask, self.cancel)
        self.assertFalse(mask_ranges._cache)
