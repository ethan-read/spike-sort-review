"""Synthetic coverage for movement data and the place field tab."""

from concurrent.futures import CancelledError
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication
from portable_fixture import make_run
from spike_review import datasets, import_behavior, movement
from spike_review.inventory import Inventory
from spike_review.place_fields import GRID, measure_occupancy, project, spatial_firing

CLOCK_US = 1_600_000_000_000_000
START_MS = CLOCK_US // 1000 - 100


def swim(visits):
    """Visit a 3 x 3 x 3 voxel block repeatedly, with time elsewhere in between."""
    block = np.stack(np.meshgrid(*[[5, 15, 25]] * 3, indexing="ij"), -1).reshape(-1, 3)
    away = np.stack(np.meshgrid(np.arange(105, 355, 10), np.arange(5, 175, 10), [35]), -1)
    inside = np.repeat(block, 10, axis=0)
    return np.concatenate([inside, away.reshape(-1, 3)] * visits).astype(float), len(inside)


class PlaceFields(unittest.TestCase):
    def fire(self, visits, usable=None):
        positions, inside = swim(visits)
        usable = np.ones(len(positions), bool) if usable is None else usable
        occupancy = measure_occupancy(positions, usable, cancel=Event())
        period = len(positions) // visits
        spikes = np.concatenate([np.arange(5, inside, 10) + n * period for n in range(visits)])
        return occupancy, spatial_firing(occupancy, spikes, cancel=Event())

    def test_rate_is_highest_where_the_group_fired(self):
        _, firing = self.fire(2)
        self.assertLess(np.unravel_index(firing.smooth_rate.argmax(), GRID)[0], 4)
        self.assertEqual(firing.smooth_rate[20, 5, 3], 0)

    def test_unusable_time_is_not_counted(self):
        positions, inside = swim(2)
        usable = np.arange(len(positions)) >= inside
        occupancy, firing = self.fire(2, usable)
        self.assertEqual(firing.outside, 27)
        self.assertEqual(len(firing.spikes), 27)
        everything = self.fire(2)[0]
        self.assertTrue((occupancy.smooth_dwell <= everything.smooth_dwell).all())
        self.assertLess(occupancy.smooth_dwell[1, 1, 1], everything.smooth_dwell[1, 1, 1])

    def test_rates_and_projections_are_in_hz(self):
        positions, _ = swim(2)
        occupancy = measure_occupancy(positions, np.ones(len(positions), bool), cancel=Event())
        spikes = np.arange(0, len(positions), 1)
        firing = spatial_firing(occupancy, spikes, cancel=Event())
        visited = occupancy.smooth_dwell > 0
        np.testing.assert_allclose(firing.smooth_rate[visited], 1000)
        for axis in range(3):
            flat = project(firing.smooth_rate, visited, axis)
            np.testing.assert_array_equal(np.isnan(flat), ~visited.any(axis=axis))
            np.testing.assert_allclose(flat[~np.isnan(flat)], 1000)

    def test_two_detections_in_one_millisecond_count_twice(self):
        occupancy = measure_occupancy(
            np.full((1000, 3), 5.0), np.ones(1000), cancel=Event()
        )
        firing = spatial_firing(occupancy, np.array([87, 87]), cancel=Event())
        self.assertEqual(len(firing.spikes), 2)
        self.assertEqual(firing.smooth_rate[0, 0, 0], 2.0)

    def test_cancellation(self):
        cancel = Event()
        cancel.set()
        positions, _ = swim(1)
        with self.assertRaises(CancelledError):
            measure_occupancy(positions, np.ones(len(positions), bool), cancel=cancel)


class MovementData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.folder = self.root / "data"
        self.run_folder = make_run(self.folder, trace=False)
        self.add_clock()

    def add_clock(self):
        counts = np.full(125, 512)
        starts = np.arange(125) * 512
        timestamps = CLOCK_US + starts * 1000 // 32
        np.savez(
            self.run_folder / "clock.npz",
            source_sample_starts=starts,
            packet_timestamps_us=timestamps,
            valid_sample_counts=counts,
        )
        path = self.run_folder / "sort.json"
        data = json.loads(path.read_text())
        data["provenance"] = {"clock": "clock.npz"}
        data["packet_clock_sha256"] = hashlib.sha256(
            timestamps.astype("<i8").tobytes() + counts.astype("<i8").tobytes()
        ).hexdigest()
        path.write_text(json.dumps(data), encoding="utf-8")

    def import_sessions(self, starts):
        processed = self.root / "processed"
        for name in starts:
            source = processed / "subject_91" / name
            source.mkdir(parents=True)
            (source / "behav.parquet").touch()

        def read(path, columns):
            positions = np.resize(swim(1)[0], (2300, 3))
            return pd.DataFrame(positions, columns=columns[1:]).assign(
                ts=starts[path.parent.name] + np.arange(2300)
            )

        with patch.object(import_behavior.pd, "read_parquet", read):
            return import_behavior.import_behavior(processed, self.folder)

    def launch(self):
        window = Inventory(self.folder, self.root / "profile")
        self.addCleanup(window.close)
        self.wait(lambda: not window.job.busy, window.poll)
        self.assertIsNotNone(window.browser.backend, window.info.text())
        return window.browser

    def wait(self, ready, poll):
        deadline = time.monotonic() + 15
        while not ready() and time.monotonic() < deadline:
            poll()
            time.sleep(0.01)
        self.assertTrue(ready())

    def show(self, browser):
        panel = browser.place_fields
        browser.tabWidget.setCurrentWidget(panel)
        self.wait(lambda: not panel.job.busy, panel.poll)
        return panel

    def test_tab_pairs_spikes_by_clock(self):
        self.import_sessions({"2001-01-02": START_MS, "2001-01-03": START_MS + 10**7})
        browser = self.launch()
        panel = self.show(browser)
        self.assertEqual(panel.session_box.count(), 1)
        occupancy, firing = panel.result
        self.assertEqual((occupancy.usable.argmax(), occupancy.usable.sum()), (100, 2001))
        times = browser.current_group().times
        np.testing.assert_array_equal(
            firing.spikes, occupancy.positions[np.floor(times + 0.5).astype(int) + 100]
        )
        self.assertEqual(len(panel.figure.axes), 3)

    def test_group_switch_and_changed_file(self):
        component = self.import_sessions({"2001-01-02": START_MS})
        browser = self.launch()
        panel = self.show(browser)
        occupancy, firing = panel.result
        names = [browser.groupComboBox.itemText(i) for i in range(browser.groupComboBox.count())]
        other = next(
            n for n in names
            if n != browser.groupComboBox.currentText()
            and len(browser.backend.sessions.groupsByName[n].times)
        )
        browser.groupComboBox.setCurrentText(other)
        self.wait(lambda: not panel.job.busy, panel.poll)
        self.assertIs(panel.result[0], occupancy)
        self.assertNotEqual(len(panel.result[1].spikes), len(firing.spikes))
        next(component.glob("*/positions.h5")).write_bytes(b"changed")
        # Even the same selected group must refresh when its inputs change.
        panel.ensure_current()
        self.wait(lambda: not panel.job.busy, panel.poll)
        self.assertIsNone(panel.result)
        self.assertIn("checksum", panel.status.text())

    def test_missing_or_foreign_movement_disables_tab(self):
        browser = self.launch()
        index = browser.tabWidget.indexOf(browser.place_fields)
        self.assertFalse(browser.tabWidget.isTabEnabled(index))
        self.import_sessions({"2001-01-02": START_MS + 10**7})
        records, errors = datasets.scan(self.folder, self.root / "other")
        self.assertFalse(errors)
        opened = datasets.open_run(records, "one", {}, cancel=Event())
        self.assertFalse(datasets.capabilities(opened[0], opened)["behavior"])

    def test_clock_mismatch_is_reported(self):
        self.import_sessions({"2001-01-02": START_MS})
        records, _ = datasets.scan(self.folder, self.root / "other")
        record = dict(records[0], clock="b" * 64)
        movement.attach(record)
        self.assertEqual(record["behavior"], [])
        self.assertIn("clock differs", record["warning"])

    def test_masked_time_and_gaps(self):
        record = dict(
            rate=32000,
            parts=[
                dict(combined_start=0, combined_stop=3200, time_start_ms=0.0),
                dict(combined_start=3200, combined_stop=6400, time_start_ms=150.0),
            ],
            offsets=(0, 3200),
        )
        clock = np.array([0, 3200]), np.array([1_000_000, 1_150_000])
        session = dict(start_ms=990, sample_count=300)
        with patch.object(
            datasets, "mask_intervals", return_value=np.array([[20.0, 30.0]])
        ):
            spans = movement.valid_spans(record, Event())
            dwell = movement.exposure_ms(record, session, clock, spans)
        usable = dwell > 0
        self.assertEqual(dwell.sum(), 190)
        np.testing.assert_array_equal(dwell[[10, 30, 40, 110, 160, 260]], 0.5)
        expected = np.zeros(300, bool)
        expected[10:111] = expected[160:261] = True
        expected[31:40] = False
        np.testing.assert_array_equal(usable, expected)

    def test_fractional_exposure_with_nonzero_source_offset(self):
        record = dict(
            rate=32000,
            parts=[dict(combined_start=0, combined_stop=32, time_start_ms=0.0)],
            offsets=[960000],
        )
        clock = np.array([960000]), np.array([CLOCK_US + 123])
        session = dict(start_ms=CLOCK_US // 1000, sample_count=3)
        spans = np.array([[0.0, 1.0]])
        dwell = movement.exposure_ms(record, session, clock, spans)
        np.testing.assert_allclose(dwell, [0.377, 0.623, 0], atol=1e-12, rtol=0)
        occupancy = measure_occupancy(np.full((3, 3), 5.0), dwell, cancel=Event())
        self.assertAlmostEqual(occupancy.smooth_dwell[0, 0, 0], 1.0)

    def test_mask_and_clock_changes_invalidate_cached_dwell(self):
        self.import_sessions({"2001-01-02": START_MS})
        records, errors = datasets.scan(self.folder, self.root / "other")
        self.assertFalse(errors)
        record = datasets.open_run(records, "one", {}, cancel=Event())[0]
        session = record["behavior"][0]
        cache = {}
        # These detections map to the same position, across a mask boundary.
        times = np.array([20.125, 20.25, 20.375])

        def compute():
            return movement.calculate(record, session, times, cache, cancel=Event())

        mask = self.root / "mask.npy"
        valid = np.ones(64000, dtype=bool)
        valid[648:652] = False
        np.save(mask, valid)
        record.update(mask=mask, mask_verified=datasets.stamp(mask))
        first, firing = compute()
        self.assertEqual((len(firing.spikes), firing.outside), (2, 1))
        self.assertIs(compute()[0], first)
        valid[:] = False
        np.save(mask, valid)
        with self.assertRaisesRegex(ValueError, "Mask changed"):
            compute()
        record["mask_verified"] = datasets.stamp(mask)
        empty, firing = compute()
        self.assertFalse(empty.usable.any())
        self.assertFalse(empty.smooth_dwell.any())
        self.assertEqual(firing.outside, 3)
        record["mask_verified"] = None
        restored, firing = compute()
        self.assertEqual(len(firing.spikes), 3)
        # Samples 270 and 271 have distinct coordinates in the synthetic swim.
        _, tie = movement.calculate(
            record, session, np.array([170.5]), cache, cancel=Event()
        )
        np.testing.assert_array_equal(tie.spikes, restored.positions[[271]])
        with np.load(record["clock_file"]) as f:
            data = dict(f)
        data["packet_timestamps_us"] += 1000
        np.savez(record["clock_file"], **data)
        record["clock"] = hashlib.sha256(
            data["packet_timestamps_us"].astype("<i8").tobytes()
            + data["valid_sample_counts"].astype("<i8").tobytes()
        ).hexdigest()
        shifted, _ = compute()
        self.assertEqual(shifted.usable.argmax(), restored.usable.argmax() + 1)

    def test_import_never_replaces_or_leaves_partial_data(self):
        with patch.object(
            import_behavior, "import_session", side_effect=OSError("full")
        ):
            with self.assertRaises(OSError):
                self.import_sessions({"2001-01-02": START_MS})
        self.assertEqual([p.name for p in self.folder.iterdir()], ["one"])
        (self.folder / "behavior").mkdir()
        with self.assertRaisesRegex(ValueError, "Preserved existing"):
            import_behavior.import_behavior(self.root / "processed", self.folder)


if __name__ == "__main__":
    unittest.main()
