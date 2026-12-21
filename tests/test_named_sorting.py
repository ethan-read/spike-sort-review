"""A synthetic named run exercises the production CLI and GUI without native SPC."""

import argparse
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch
import unittest

import h5py
import numpy as np
from PyQt5.QtWidgets import QApplication

from spike_review import cli, datasets, exporter, sorting
from spike_review.combinato_browser.window import SessionBrowser
import test_exporter


class NamedSorting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        fixture = test_exporter.ExportTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        folder = fixture.folder
        run = folder / "A1/combinato/RUN.json"
        info = json.loads(run.read_bytes())
        info.update(
            combinato_revision=sorting.REVISION,
            threshold="5 × median(|valid voltage|) / 0.6745 per 60 s core",
            waveform_guard_samples=[-24, 50],
        )
        exporter.write_json(run, info)
        volts = np.random.default_rng(4).normal(0, 10, 64000).astype("<i2")
        volts[200::1000] = 300
        np.save(folder / "A1/voltage.npy", volts)
        new = fixture.src / "spectral" / "segment"
        new.parent.mkdir()
        folder.rename(new)
        self.data = fixture.out
        exporter.export(fixture.src, self.data, [("custom label", new)])
        self.workspace = fixture.root / "private workspace"
        parser = argparse.ArgumentParser()
        cli.sorting_arguments(parser)
        self.args = parser.parse_args(
            [
                "--dataset",
                str(self.data),
                "--recording",
                "day",
                "--channel",
                "A1",
                "--method",
                "si",
                "--name",
                "Trial A",
                "--threshold",
                "4.5",
                "--polarity",
                "pos",
                "--features",
                "8",
                "--group-distance",
                "1.7",
            ]
        )

    @staticmethod
    def mock_cluster(folder, sign, settings, binary):
        path = folder / "catalog.h5"
        with (
            h5py.File(folder / "wire/data_wire.h5") as events,
            h5py.File(path, "w") as cat,
        ):
            t = events[sign + "/times"][:]
            assert len(t) >= 50 and t[0] > 10 and np.all(np.diff(t) > 0)
            cat["index"] = np.arange(len(t))
            cat["classes"] = np.ones(len(t), dtype=int)
            cat["matches"] = np.zeros(len(t), dtype=int)
            for key in ("groups", "types", "groups_orig", "types_orig"):
                cat[key] = [[1, 1]]
        return path

    def inventory(self):
        rows, errors = sorting.inventory(self.data, self.workspace, {}, cancel=Event())
        self.assertFalse(errors)
        return rows

    def test_named_run(self):
        before = exporter.hashes(self.data)
        with (
            patch("spike_review.cli.executable", return_value=Path(__file__)),
            patch.object(sorting, "cluster", self.mock_cluster),
        ):
            sorting.run(self.args, self.workspace)
            self.args.name = "trial a"
            with self.assertRaisesRegex(ValueError, "already used"):
                sorting.run(self.args, self.workspace)
        settings = json.loads(
            next(self.workspace.rglob("sorting_settings.json")).read_bytes()
        )
        self.assertEqual(settings["clustering"]["nFeatures"], 8)
        self.assertEqual(settings["clustering"]["MaxDistMatchGrouping"], 1.7)
        self.assertEqual(settings["extraction"]["threshold_factor"], 4.5)
        self.assertEqual(settings["seed"], 42)
        self.data = self.data.rename(self.data.with_name("moved data"))
        rows = self.inventory()
        self.assertEqual(len(rows), 3)
        opened = datasets.open_run(rows, rows[0]["run_key"], {}, cancel=Event())
        self.assertTrue(all(datasets.available(r) for r in opened))
        b = SessionBrowser(project_root=self.workspace, records=opened)
        self.addCleanup(b.close)
        b.open_selection()
        original = b.opened_sort
        b.sorting_box.setCurrentText("Trial A")
        self.assertEqual(len(b.navigation.version_records()), 1)
        b.open_selection()
        self.assertNotEqual(original, b.opened_sort)
        self.assertEqual(b.polarity_tabs.count(), 1)
        b.sorting_box.setCurrentText("Original")
        b.open_selection()
        self.assertEqual(original, b.opened_sort)
        self.assertEqual(exporter.hashes(self.data), before)

    def test_failed_run_hidden(self):
        with (
            patch("spike_review.cli.executable", return_value=Path(__file__)),
            patch.object(sorting, "cluster", side_effect=RuntimeError("SPC failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "SPC failed"):
                sorting.run(self.args, self.workspace)
        self.assertTrue(list(self.workspace.rglob("failure.json")))
        self.assertEqual(len(self.inventory()), 2)

    def test_missing_trace_and_tampering(self):
        next(self.data.rglob("voltage.srv")).unlink()
        with self.assertRaisesRegex(ValueError, "matching cleaned trace"):
            sorting.select(self.args, self.workspace)
        next(self.data.rglob("sorting_settings.json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            sorting.select(self.args, self.workspace)
