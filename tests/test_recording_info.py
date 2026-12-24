"""Metadata and optional RMS plot checks with disposable run files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget
from spike_review.combinato_browser.methods import describe
from spike_review.combinato_browser.recording import RecordingInfo, moving_rms


class RecordingTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.comb = self.root / "run" / "A" / "combinato"
        self.comb.mkdir(parents=True)
        self.record = dict(
            datafile=str(self.comb / "A" / "data_A.h5"),
            channel="A",
            subject="subject_91",
            session="test",
            run="LR",
            version=("test", "LR"),
        )
        self.path = self.root / "run" / "MANIFEST.json"
        self.run = dict(
            input_manifest=str(self.path),
            sample_rate_hz=32000,
            source_sample_interval=[0, 320000],
            threshold="5 × MAD per 180 s",
            software_filter=False,
        )
        self.manifest = dict(
            sample_rate_hz=32000,
            source_sample_start=0,
            source_sample_stop_exclusive=320000,
            blocks_samples=[0, 160000, 320000],
            targets={
                "A": {
                    "mask_summary": dict(
                        valid_samples=240000,
                        median_rms_uv=2,
                        robust_sd_uv=1,
                        rms_intervals=7,
                        filled_gaps=1,
                    )
                }
            },
        )
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.manifest))
        (self.comb / "RUN.json").write_text(json.dumps(self.run))

    def test_blocks_mask_threshold_and_valid_time(self):
        left, right, details = describe(self.root, self.record, cancel=Event())
        self.assertIn("75.00%", left[0][1])
        self.assertIn("2 equal blocks", right[0][1])
        self.assertIn("00:05–00:10", right[0][1])
        self.assertEqual(right[1][0], "Residual RMS mask")
        self.assertIn("Threshold 6.500 µV", "\n".join([right[1][1], *details]))
        self.assertIn("180 s", right[-1][1])

    def test_combined_gap(self):
        self.manifest.pop("blocks_samples")
        self.manifest["concatenated_segments"] = [
            dict(
                combined_start=0,
                combined_stop=160000,
                time_start_ms=0,
                source_session="day1",
            ),
            dict(
                combined_start=160000,
                combined_stop=320000,
                time_start_ms=6200,
                source_session="day2",
            ),
        ]
        self.write()
        left, _, _ = describe(self.root, self.record, cancel=Event())
        self.assertIn("2 separate recordings", left[0][1])
        self.assertIn("1.200 s", left[0][1])
        self.assertIn("00:11.20 elapsed", left[0][1])

    def test_rms_window_and_hop(self):
        data = np.arange(15, dtype=float)
        mask = np.ones(15, bool)
        mask[:3] = False
        result = moving_rms(data, mask, 0, 15, 100, 2, Event())
        self.assertEqual(len(result), 6)
        self.assertTrue(np.isnan(result[0]))
        self.assertAlmostEqual(result[1], np.sqrt(np.mean((data[3:11] * 2) ** 2)))
        self.assertEqual(len(moving_rms(data, None, 5, 15, 100, 1, Event())), 1)

    def test_on_demand(self):
        from PyQt5.QtTest import QTest

        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.project_root = self.root
        panel = RecordingInfo(parent)
        self.addCleanup(panel.job.close)

        def wait():
            for _ in range(200):
                if not panel.job.busy:
                    return
                QTest.qWait(10)
                panel.poll()
            self.fail("worker timed out")

        result = ([(np.array([0, 1]), np.array([1, 2]), 6.5)], None, "")
        with patch(
            "spike_review.combinato_browser.recording.calculate_plot", return_value=result
        ) as calc:
            panel.show_record(self.record)
            wait()
            calc.assert_not_called()
            self.assertTrue(panel.canvas.isHidden())
            panel.button.click()
            wait()
            calc.assert_called_once()
            self.assertEqual(len(panel.canvas.figure.axes[0].collections), 1)
            panel.reset()
            self.assertTrue(panel.canvas.isHidden())
            self.assertFalse(panel.canvas.figure.axes)
            app.processEvents()
