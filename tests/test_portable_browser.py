"""End-to-end synthetic coverage through the installed Qt adapter."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox
from portable_fixture import make_run
from spike_review import datasets
from spike_review.inventory import Inventory
from spike_review.combinato_browser.individual_events import extract_event
from spike_review.combinato_browser.recording import calculate_plot
from spike_review.combinato_browser.wire_means import calculate_wire_means
from spike_review.combinato_cross_channel_overlap import calculate


class PortableBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.folder = self.root / "test data"
        self.profile = self.root / "first person"
        self.cancel = Event()

    def ready(self, inventory):
        deadline = time.monotonic() + 15
        while inventory.job.busy and time.monotonic() < deadline:
            inventory.poll()
            time.sleep(0.01)
        self.assertFalse(inventory.job.busy, inventory.info.text())

    def launch(self, profile):
        with patch.object(QMessageBox, "critical") as critical:
            w = Inventory(self.folder, profile)
            self.addCleanup(w.close)
            self.ready(w)
            critical.assert_not_called()
        self.assertIsNotNone(w.browser.backend, w.info.text())
        return w

    def test_no_voltage_then_refresh(self):
        folder = make_run(self.folder)
        raw = folder / "voltage.npy"
        raw.rename(self.root / "saved.npy")
        w = self.launch(self.profile)
        b = w.browser
        b.thumbnails.request()
        self.assertIn("64 samples", b.thumbnail_status.text())
        self.assertFalse(b.current_group().clusters[0].image.isNull())
        self.assertFalse(b.individual_events.isEnabled())
        self.assertFalse(b.wire_panel.isEnabled())
        self.assertFalse(b.individual_events.job.busy)
        self.assertEqual(b.polarity_tabs.count(), 2)
        b.polarity_tabs.setCurrentIndex(1 - b.polarity_tabs.currentIndex())
        self.assertFalse(b.individual_events.isEnabled())
        (self.root / "saved.npy").rename(raw)
        b.navigation.refresh_records()
        self.ready(w)
        self.assertTrue(w.browser.individual_events.isEnabled())
        self.assertFalse(w.browser.wire_panel.isEnabled())
        raw.rename(self.root / "saved.npy")
        w.browser.navigation.refresh_records()
        self.ready(w)
        self.assertFalse(w.browser.individual_events.isEnabled())

    def test_read_only_profiles_and_relocation(self):
        folder = make_run(self.folder, trace=False)

        def snapshot():
            return {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.iterdir()
            }

        before = snapshot()
        for p in folder.iterdir():
            p.chmod(0o444)
        self.addCleanup(
            lambda: [p.chmod(0o644) for p in self.folder.rglob("*") if p.is_file()]
        )
        w = self.launch(self.profile)
        b = w.browser
        gid = b.current_group().groupId
        original = b.current_group().group_type
        new = 1 if original != 1 else 2
        b.notes_view.setPlainText("Private observation")
        b.save_type(new)
        self.assertEqual(b.current_group().group_type, new)
        self.assertTrue(w.close())
        self.assertEqual(before, snapshot())
        self.folder = self.folder.rename(self.root / "moved")
        reopened = self.launch(self.profile)
        rb = reopened.browser
        rb.groupComboBox.setCurrentText(rb.backend.sessions.groupsById[gid].name)
        self.assertEqual(rb.current_group().group_type, new)
        self.assertEqual(
            reopened.browser.notes_view.toPlainText(), "Private observation"
        )
        independent = self.launch(self.root / "another")
        self.assertEqual(independent.browser.current_group().group_type, original)
        self.assertEqual(independent.browser.notes_view.toPlainText(), "")

    def test_peer_calibration_and_timing(self):
        make_run(self.folder)
        make_run(self.folder, "two", "B")
        records, errors = datasets.scan(self.folder, self.profile)
        self.assertFalse(errors)
        opened = datasets.open_run(records, "one", {}, cancel=self.cancel)
        r = opened[0]
        self.assertTrue(datasets.capabilities(r, opened)["stack"])
        x, _, waves, warnings = extract_event(r, opened, ["A1", "B"], 10.0, self.cancel)
        self.assertFalse(warnings)
        self.assertEqual(len(waves), 2)
        expected = (np.arange(192, 449) % 101 - 50) * 0.5
        np.testing.assert_array_equal(
            next(iter(waves.values())), expected - np.median(expected[:32])
        )
        result = calculate_wire_means(r, opened, [10.0, 60.0], self.cancel)
        self.assertEqual(result["events_included"], 2)
        self.assertEqual(len(result["means_uv"]), 2)
        self.assertTrue(calculate_plot(r, cancel=self.cancel)[0])
        other = [p for p in opened if p["channel"] == "B"]
        payload = calculate(
            r, other, [10.0, 60.0], {"id": 1, "classes": [1]}, self.profile
        )
        self.assertTrue(payload["inputs"])
        for p in other:
            p["clock"] = "b" * 64
        caps = datasets.capabilities(r, opened)
        self.assertFalse(caps["stack"])
        self.assertFalse(caps["overlap"])

    def test_reset_everything_uses_private_reviews_even_for_unopened_runs(self):
        import h5py
        from PyQt5.QtWidgets import QDialog, QRadioButton

        for uid in ("one", "two"):
            folder = make_run(self.folder, uid, trace=False)
            path = folder / "sort.json"
            meta = json.loads(path.read_text())
            meta["run_id"] = uid
            meta["recording"] = uid
            path.write_text(json.dumps(meta))
            for cat in folder.glob("sort_*.h5"):
                with h5py.File(cat, "a") as h:
                    h["groups_orig"] = h["groups"][:]
                    h["types_orig"] = h["types"][:]

        inventory = self.launch(self.profile)
        b = inventory.browser
        def confirm(dialog):
            radio = next(r for r in dialog.findChildren(QRadioButton) if r.text().startswith("Everything"))
            radio.click()
            return QDialog.Accepted
        with patch.object(QDialog, "exec_", confirm), patch.object(QMessageBox, "critical") as error:
            b.reset_sort_button.click()
            error.assert_not_called()
        self.assertEqual(b.current_group().group_type, 1)
        other = datasets.open_run(inventory.records, "two", {}, cancel=self.cancel)
        for r in other:
            with h5py.File(Path(r["sortdir"]) / "sort_cat.h5") as h:
                self.assertEqual(dict(h["types"][:])[2], 1)
        for cat in self.folder.rglob("sort_*.h5"):
            with h5py.File(cat) as h:
                self.assertEqual(dict(h["types"][:])[2], 2)

    def test_two_named_sorts_can_use_one_source(self):
        make_run(self.folder)
        other = make_run(self.folder, "two", trace=False)
        path = other / "sort.json"
        metadata = json.loads(path.read_text())
        metadata["run_id"] = "second"
        metadata["source"]["id"] = "trace-one"
        path.write_text(json.dumps(metadata))
        records, errors = datasets.scan(self.folder, self.profile)
        self.assertFalse(errors)
        a, b = [
            datasets.open_run(records, k, {}, cancel=self.cancel)[0]
            for k in ("one", "two")
        ]
        self.assertEqual(a["source"].path, b["source"].path)
        self.assertNotEqual(a["sortdir"], b["sortdir"])

    def test_raw_clock_and_mask_are_verified_independently(self):
        from spike_review.combinato_browser.recording import HEADER, PACKET, overview

        d = make_run(self.folder, trace=False)
        path = d / "sort.json"
        meta = json.loads(path.read_text())
        h = (
            "-FileType NCS\n-RecordSize 1044\n-AcqEntName A1\n-SamplingFrequency 32000\n"
            "-ADBitVolts 0.000001\n-InputInverted False\n-ADMaxValue 32767\n"
        )
        packets = np.zeros(125, dtype=PACKET)
        packets["time"] = np.arange(125) * 16000
        packets["rate"] = 32000
        packets["valid"] = 512
        packets["samples"] = 3
        raw = d / "raw.ncs"
        raw.write_bytes(h.encode().ljust(HEADER, b"\0") + packets.tobytes())
        mask = np.ones(64000, dtype=bool)
        mask[320:640] = False
        np.save(d / "mask.npy", mask)
        clock = hashlib.sha256(
            b"".join(packets[k].astype("<i8").tobytes() for k in ("time", "valid"))
        ).hexdigest()
        meta.update(
            raw=raw.name,
            raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
            mask="mask.npy",
            mask_sha256=hashlib.sha256((d / "mask.npy").read_bytes()).hexdigest(),
            packet_clock_sha256=clock,
        )

        def read_inputs():
            path.write_text(json.dumps(meta))
            records, errors = datasets.scan(self.folder, self.profile)
            self.assertFalse(errors)
            return datasets.open_run(records, "one", {}, cancel=self.cancel)[0]

        r = read_inputs()
        self.assertTrue(datasets.capabilities(r, [r])["raw"], r["warning"])
        self.assertFalse(datasets.available(r))
        self.assertTrue(overview(self.folder, r, cancel=self.cancel)[1])
        np.testing.assert_array_equal(
            datasets.mask_intervals(r, cancel=self.cancel), [[10.0, 20.0]]
        )
        meta["packet_clock_sha256"] = "f" * 64
        r = read_inputs()
        self.assertFalse(datasets.capabilities(r, [r])["raw"])
        self.assertIsNotNone(datasets.mask_data(r))

    def test_no_intervals_and_concurrent_review(self):
        folder = make_run(self.folder)
        path = folder / "sort.json"
        meta = json.loads(path.read_text())
        del meta["segments"]
        path.write_text(json.dumps(meta))
        w = self.launch(self.profile)
        self.assertFalse(w.browser.timeline.windows)
        self.assertFalse(w.browser.caps["events"])
        from spike_review.combinato_browser.session import LoadedRun

        with self.assertRaisesRegex(RuntimeError, "in use"):
            LoadedRun.open(w.browser.navigation.records, w.browser.backend_factory)

    def test_fast_open_skips_attachments_and_refresh_restores_group(self):
        make_run(self.folder)
        with patch.object(datasets, "digest", wraps=datasets.digest) as digest:
            w = Inventory(self.folder, self.profile, voltage=False)
            self.addCleanup(w.close)
            self.ready(w)
            self.assertTrue(
                all(
                    call.args[0].suffix not in (".npy", ".ncs")
                    for call in digest.call_args_list
                )
            )
        b = w.browser
        self.assertFalse(b.caps["events"])
        b.polarity_tabs.setCurrentIndex(1)
        b.groupComboBox.setCurrentText(b.backend.sessions.groupsById[2].name)
        b.navigation.refresh_records()
        self.ready(w)
        self.assertTrue(w.browser.caps["events"])
        self.assertEqual(w.browser.polarity_tabs.currentIndex(), 1)
        self.assertEqual(w.browser.current_group().groupId, 2)

    def test_empty_home_then_refresh(self):
        with patch.object(Path, "home", return_value=self.root), patch.dict(
            "os.environ", {"SPIKE_REVIEW_DATA": ""}
        ):
            w = Inventory(None, self.profile)
        self.addCleanup(w.close)
        self.assertIn("SpikeReviewData", w.info.text())
        self.assertFalse(w.browser.open_button.isEnabled())
        make_run(self.root / "SpikeReviewData" / "core", trace=False)
        w.browser.navigation.refresh_records()
        self.ready(w)
        self.assertIsNotNone(w.browser.backend, w.info.text())
        self.assertFalse(w.browser.caps["events"])

    def test_switch_method_and_resume_without_picker(self):
        for uid in ("one", "two"):
            path = make_run(self.folder, uid, trace=False) / "sort.json"
            meta = json.loads(path.read_text())
            meta.update(run_id=uid, method_id="lrr" if uid == "one" else "si")
            path.write_text(json.dumps(meta))
        w = self.launch(self.profile)
        b = w.browser
        self.assertEqual(b.opened_run, "one")
        self.assertEqual(b.version_box.count(), 2)
        b.version_box.setCurrentIndex(1 - b.version_box.currentIndex())
        b.open_button.click()
        self.ready(w)
        self.assertEqual(b.opened_run, "two", w.info.text())
        b.polarity_tabs.setCurrentIndex(1)
        w.close()
        again = Inventory(None, self.profile)
        self.addCleanup(again.close)
        self.ready(again)
        self.assertEqual(again.browser.opened_run, "two", again.info.text())
        self.assertEqual(again.browser.polarity_tabs.currentIndex(), 1)

    def test_shared_note_is_separate_and_bound_to_events(self):
        from spike_review.combinato_browser.manual import event_digest

        make_run(self.folder, trace=False)
        path = self.folder / "shared-notes.json"
        w = self.launch(self.profile)
        b = w.browser
        note = dict(sort_id="one", sign=b.session.record["sign"], group_id=1,
                    event_digest=event_digest(range(16)), text="Observation\n- Reviewer")
        path.write_text(json.dumps(dict(schema=1, notes=[note])))
        b.navigation.refresh_records()
        self.ready(w)
        self.assertEqual(b.shared_notes_view.toPlainText(), note["text"])
        self.assertTrue(b.shared_notes_view.isReadOnly())
        self.assertEqual(b.notes_view.toPlainText(), "")
        b.notes_view.setPlainText("Private")
        self.assertTrue(b.notes.save())
        b.polarity_tabs.setCurrentIndex(1 - b.polarity_tabs.currentIndex())
        self.assertTrue(b.shared_notes_view.isHidden())
        b.polarity_tabs.setCurrentIndex(1 - b.polarity_tabs.currentIndex())
        self.assertEqual(b.notes_view.toPlainText(), "Private")
        self.assertNotIn("Private", path.read_text())
        note["event_digest"] = event_digest([2])
        path.write_text(json.dumps(dict(schema=1, notes=[note])))
        b.navigation.refresh_records()
        self.ready(w)
        self.assertTrue(b.shared_notes_view.isHidden())
        self.assertIn("membership changed", b.notes_status.text())
