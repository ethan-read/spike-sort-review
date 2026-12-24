"""Synthetic regressions for the on-demand phase histogram."""

import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np

from spike_review.combinato_browser import phase


class PhaseTests(unittest.TestCase):
    def test_reuse_across_groups_and_invalidation(self):
        fs = phase.FS
        n = 14 * fs
        samples = np.rint(1000 * np.cos(2 * np.pi * 60.01 * np.arange(n) / fs)).astype(
            np.int16
        )
        reader = SimpleNamespace(
            sample_starts=np.arange(0, n, 512),
            sample_stops=np.arange(512, n + 1, 512),
            valid_counts=np.full(n // 512, 512),
            timestamps_us=np.arange(n // 512) * 16000,
            clock_gap_seconds=np.zeros(n // 512),
            read_counts=Mock(side_effect=lambda a, b: samples[a:b, None]),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "reference.ncs"
            raw.touch()
            np.savez(
                root / "clock.npz",
                source_sample_starts=reader.sample_starts,
                packet_timestamps_us=reader.timestamps_us,
                valid_sample_counts=reader.valid_counts,
            )
            run = dict(
                sample_rate_hz=fs,
                waveform_guard_samples=[-24, 50],
                timestamp_units="ms since first retained sample",
                mask="mask.h5",
            )
            meta = dict(source_clock="clock.npz")
            part = dict(
                combined_start=0,
                combined_stop=n,
                source_sample_start=0,
                time_start_ms=0,
            )
            with h5py.File(root / run["mask"], "w") as f:
                f["mask"] = np.ones(n, bool)
                f["mask"][fs] = False
            cache = {}
            cancel = Event()

            def plot(indices, store=cache):
                return phase.calculate(
                    root, {}, {}, np.array(indices) * 1000 / fs, store, cancel=cancel
                )

            with (
                patch.object(
                    phase, "manifest_for", return_value=(run, meta, root / "manifest")
                ),
                patch.object(phase, "segment_map", return_value=[part]),
                patch.object(phase, "sources", side_effect=lambda *_: [raw]),
                patch.object(phase, "reference_reader", return_value=(reader, 1.0)),
            ):
                edge = 10 * fs + phase.STEP
                plot([fs * 2, edge])
                self.assertEqual(reader.read_counts.call_count, 2)
                indices = [edge, edge - 1, edge, fs - 50, fs - 49, fs + 24, fs + 25]
                observed, expected = plot(indices)
                self.assertEqual(reader.read_counts.call_count, 2)
                self.assertEqual(observed.sum(), 5)
                self.assertAlmostEqual(expected.sum(), 5)
                np.testing.assert_array_equal((observed, expected), plot(indices, None))
                with h5py.File(root / run["mask"], "r+") as f:
                    f["mask"][fs] = True
                    f.attrs["revision"] = 2
                self.assertEqual(plot(indices)[0].sum(), 7)
                raw.write_bytes(b"changed")
                samples[:] = 0
                with self.assertRaisesRegex(ValueError, "No events"):
                    plot(indices)
                cancel.set()
                with self.assertRaises(CancelledError):
                    plot(indices)
