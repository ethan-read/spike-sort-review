"""GUI regressions using synthetic sortings; no project curation is opened."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tables

import spike_review.combinato_session_browser as browser


class SessionBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Browser = browser.create_browser_class()
        from PyQt5.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PyQt5.QtGui import QColor, QPixmap

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        channel = self.root / "run/combinato/A"
        channel.mkdir(parents=True)
        times = np.arange(24, dtype=float) * 50 + 10
        classes = np.repeat([1, 2, 3], 8)
        waves = np.random.default_rng(42).normal(0, 3, (24, 64))
        waves += (np.sin(np.arange(64) / 5) * 40)[None, :]
        with tables.open_file(str(channel / "data_A.h5"), "w") as data:
            data.create_array("/", "thr", np.array([[0.0, 1200.0, 20.0]]))
            for sign in ("pos", "neg"):
                data.create_group("/", sign)
                data.create_array("/" + sign, "times", times)
                data.create_array("/" + sign, "spikes", waves)
        self.records = []
        for polarity, sign in [("Positive", "pos"), ("Negative", "neg")]:
            sorting = channel / f"sort_{sign}_review"
            sorting.mkdir()
            with tables.open_file(str(sorting / "sort_cat.h5"), "w") as saved:
                arrays = dict(
                    index=np.arange(24),
                    classes=classes,
                    matches=np.zeros(24, dtype=int),
                    groups=np.array([[1, 1], [2, 1], [3, 2]]),
                    types=np.array([[1, 1], [2, 2]]),
                )
                for name, array in arrays.items():
                    saved.create_array("/", name, array)
                saved.root._v_attrs.sign = sign
            image = QPixmap(200, 200)
            image.fill(QColor("red"))
            for cid in (1, 2, 3):
                image.save(str(sorting / f"class_{cid:03d}.png"))
                image.save(str(sorting / f"class_{cid:03d}_minus1_5_plus1_5ms.png"))
                np.savez_compressed(sorting / f"class_{cid:03d}_minus1_5_plus1_5ms.npz", shown=np.zeros((1, 97)), shown_types=np.array([0]), mean=np.zeros(97), counts=np.array([0, 0, 1]))
            self.records.append(
                dict(
                    subject="subject_91",
                    session="2001-01-02",
                    channel="A",
                    polarity=polarity,
                    run="Test / Segment 000",
                    segment="Segment 000",
                    version=("sorting_comparison", "Test"),
                    category="sorting_comparison",
                    run_key=str(channel),
                    datafile=str(channel / "data_A.h5"),
                    sortdir=str(sorting),
                )
            )
        self.window = self.Browser(project_root=self.root, records=self.records)
        self.addCleanup(self.close_window)
        self.window.open_selection()
        def preview(datafile, indices, times, matches, priority=(), *, cancel):
            chosen = np.arange(min(len(indices), 120))
            return dict(indices=indices[chosen], waves=np.zeros((len(chosen), 41)),
                        matches=matches[chosen], time_ms=np.linspace(-1, 1.5, 41),
                        eligible=len(indices), total=len(indices), warning="")
        self.window.projection_pane.preview_extract = preview

    def close_window(self):
        self.window.close()
        self.app.processEvents()

    def select_cluster(self, group_name="1"):
        from PyQt5.QtCore import QItemSelectionModel

        w = self.window
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText(group_name))
        model = w.listView.model()
        w.listView.selectionModel().select(model.index(0), QItemSelectionModel.ClearAndSelect)

    def test_phase_panel_tracks_membership_and_polarity(self):
        from spike_review.combinato_browser import phase_panel, phase
        w = self.window
        w.tabWidget.setCurrentWidget(w.oneGroupTab)
        panel = w.phase_panel
        result = np.arange(72), np.ones(72)
        with patch.object(phase_panel, "reference_for", return_value={"channel":"B"}), \
                patch.object(phase_panel, "calculate", return_value=result) as calculate:
            panel.clear()
            w.updateGroupInfo()
            self.assertTrue(panel.canvas.isHidden())
            calculate.assert_not_called()
            panel.button.click()
            self.wait_for_job(panel.job, panel.poll)
            self.assertFalse(panel.canvas.isHidden(), panel.status.text())
            self.assertEqual(len(panel.axes.patches), 72)
            self.assertEqual(panel.axes.patches[18].get_height(), 18)
            panel.button.click()
            self.wait_for_job(panel.job, panel.poll)
            self.assertEqual(calculate.call_count, 2)
            self.select_cluster("2")
            self.assertTrue(panel.canvas.isHidden())
            panel.button.click()
            w.polarity_tabs.setCurrentIndex(1-w.polarity_tabs.currentIndex())
            self.assertFalse(panel.job.busy)
            self.assertTrue(panel.canvas.isHidden())
        samples = np.rint(1000*np.cos(2*np.pi*60*np.arange(64000)/32000)).astype(np.int16)
        bins = phase.phase_bins(samples, 1)
        self.assertEqual(len(bins),32000)
        self.assertTrue(np.all(bins < 72))
        samples[16000] = 32767
        self.assertTrue(np.all(phase.phase_bins(samples, 1) == 255))

    def test_preprocessing_labels_keep_the_selected_run_and_hide_old_methods(self):
        w = self.window
        nav = w.navigation
        base = nav.records[0]
        methods = ["main / spectral_sixth_order_low_comb", "main / blocked_lrr_sixth_order",
                   "main / adaptive_lrr_sixth_order", "car"]
        nav.records[:] = [
            dict(base, version=("sorting_comparison", name)) for name in methods
        ]
        nav.populate_segments()
        self.assertEqual([w.version_box.itemText(i) for i in range(w.version_box.count())],
                         ["Spectral interpolation (SI)", "SI + linear regression reference"])
        for i in range(2):
            w.version_box.setCurrentIndex(i)
            self.assertEqual(nav.version_records(), [nav.records[i]])
        self.assertEqual(len(nav.records), 4)
        nav.records[:] = [
            dict(base, version=("sorting_comparison", run + " / spectral_sixth_order"),
                 segment="Full recording" if run == "run_combined" else "Segment 000")
            for run in ("run_combined", "run_unsuffixed", "run_0001")
        ]
        nav.populate_segments()
        self.assertEqual(w.segment_box.count(), 3)
        for i in range(3):
            w.segment_box.setCurrentIndex(i)
            self.assertEqual(w.version_box.count(), 1)
            self.assertEqual(w.version_box.currentText(), "Spectral interpolation (SI)")
            self.assertEqual(nav.version_records(), [nav.records[i]])

    def test_new_recording_defaults_to_regression_and_refresh_keeps_manual_si(self):
        w = self.window
        nav = w.navigation
        base = nav.records[0]
        nav.records[:] = [
            dict(base, session=session, version=("sorting_comparison", method))
            for session in ("A", "B")
            for method in ("Spectral interpolation", "Blocked LR")
        ]
        nav.fill_sessions()
        self.assertEqual(w.version_box.currentText(), "SI + linear regression reference")
        w.version_box.setCurrentText("Spectral interpolation (SI)")
        nav.fill_sessions()
        self.assertEqual(nav.version_records(), [nav.records[0]])
        w.session_box.setCurrentIndex(1)
        self.assertEqual(nav.version_records(), [nav.records[3]])

    def test_single_segment_groups_methods_without_changing_source_records(self):
        w = self.window
        nav = w.navigation
        self.assertEqual(w.segment_box.currentText(), "Full recording")
        full = dict(nav.records[0], segment="Full recording", version=("sorting_comparison", "Spectral"))
        nav.records.append(full)
        nav.populate_segments()
        self.assertEqual(w.segment_box.count(), 1)
        self.assertEqual(w.version_box.count(), 2)
        for i in range(2):
            w.version_box.setCurrentIndex(i)
            expected = "Full recording" if w.version_box.currentData() == full["version"] else "Segment 000"
            self.assertEqual({r["segment"] for r in nav.version_records()}, {expected})
        nav.records.append(dict(nav.records[0], segment="Segment 001"))
        nav.populate_segments()
        self.assertEqual(w.segment_box.count(), 3)
        self.assertEqual(nav.segment_records(), [full])

    def test_recording_info_raw_reference_gaps_and_flags(self):
        from spike_review.combinato_browser.recording import PACKET, HEADER
        w = self.window
        self.assertEqual(w.tabWidget.indexOf(w.rastersTab), -1)
        folder = self.root / "raw_neural/subject_91/2001-01-02"
        folder.mkdir(parents=True)
        packets = np.zeros(3, dtype=PACKET)
        packets["time"] = [0, 16000, 100000]
        packets["rate"] = 32000
        packets["valid"] = [512, 512, 100]
        packets["samples"][:] = 5
        packets["samples"][0, 300:] = 0
        packets["samples"][1, :108] = 0
        packets["samples"][1, 150] = 32767
        packets["samples"][2, 100:] = -32768
        for name, ad, session in (("A", 1, "one"), ("B", 79, "one"), ("C", 79, "two")):
            fields = dict(FileType="NCS", RecordSize=1044, SamplingFrequency=32000,
                          ADBitVolts=.000002, InputInverted=True, ADMaxValue=32767,
                          SessionUUID=session, AcqEntName=name, ADChannel=ad,
                          ReferenceChannel="AD Channel 0079")
            data = "".join(f"-{k} {v}\n" for k,v in fields.items()).encode()
            (folder / f"{name}.ncs").write_bytes(data.ljust(HEADER, b"\0") + packets.tobytes())
        from spike_review.combinato_browser.recording import overview
        from threading import Event
        ref, traces, zeros, rms = overview(self.root, self.records[0], cancel=Event())
        self.assertIn("AD Channel 0079 [B]", ref)
        self.assertEqual(len(traces), 2)
        self.assertEqual(len(zeros), 1)
        self.assertEqual(len(rms), 2)

    def test_selected_recording_rms_excludes_masked_values(self):
        from threading import Event
        from types import SimpleNamespace
        from spike_review.combinato_browser.recording import selected_overview
        source = SimpleNamespace(data=np.array([1., 2., 100., 4.]), sample_rate=1.,
                                 parts=(), uv_per_count=1., warning="")
        mask = np.array([True, True, False, True])
        record = self.records[0]
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source), \
             patch("spike_review.combinato_mask_regions.open_mask", return_value=(mask, None, 1.)), \
             patch("spike_review.combinato_mask_regions.masked_intervals", return_value=np.array([[2000., 3000.]])):
            _, traces, excluded, _ = selected_overview(self.root, record, cancel=Event())
        np.testing.assert_allclose(traces[0][1], [np.sqrt(2.5), 4.])
        np.testing.assert_array_equal(excluded, [[2000., 3000.]])

    def test_job_routes_cannot_replace_the_active_sorting(self):
        w = self.window
        active = (w.backend, w.opened_sort, w.opened_run, w.notes.key)
        for action in (w.actionOpenJobs, w.actionNextJob, w.actionGotoJob):
            self.assertFalse(action.isEnabled())
            action.trigger()
        with self.assertRaisesRegex(RuntimeError, "Job-list loading is disabled"):
            w.open_job(0)
        self.assertEqual(active, (w.backend, w.opened_sort, w.opened_run, w.notes.key))

    def test_command_shortcuts_respect_notes(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        w = self.window
        w.show()
        w.activateWindow()
        w.notes_view.setFocus()
        self.app.processEvents()
        w.notes_view.setPlainText("review")
        QTest.keyClick(w.notes_view, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(w.notes_view.textCursor().selectedText(), "review")
        QTest.keyClick(w.notes_view, Qt.Key_Right, Qt.ControlModifier)
        self.assertEqual(w.current_group().groupId, 1)
        self.assertEqual(w.current_group().group_type, 1)
        modifiers = Qt.ControlModifier | Qt.AltModifier
        QTest.keyClick(w.notes_view, Qt.Key_A, modifiers)
        self.assertEqual(w.current_group().group_type, -1)
        self.assertEqual(w.notes_view.toPlainText(), "review")
        w.undo_button.click()
        w.notes_view.setFocus()
        QTest.keyClick(w.notes_view, Qt.Key_Right, modifiers)
        self.assertEqual(w.current_group().groupId, 2)
        w.listView.setFocus()
        QTest.keyClick(w.listView, Qt.Key_Left, modifiers)
        self.assertEqual(w.current_group().groupId, 1)
        QTest.keyClick(w.listView, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(w.current_group().group_type, 1)
        self.assertEqual(len(w.listView.selectedIndexes()), 2)
        QTest.keyClick(w.listView, Qt.Key_A, modifiers)
        self.assertEqual(w.current_group().group_type, -1)
        w.undo_button.click()
        self.assertEqual(w.current_group().group_type, 1)

    def test_arrows_edit_notes_without_switching_groups(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QTextCursor
        from PyQt5.QtTest import QTest

        w = self.window
        w.show()
        w.activateWindow()
        w.notes_view.setFocus()
        w.notes_view.setPlainText("first line\nsecond line")
        w.notes_view.moveCursor(QTextCursor.End)
        self.app.processEvents()
        group = w.groupComboBox.currentText()
        key = w.notes.key
        QTest.keyClick(w.notes_view, Qt.Key_Up)
        self.assertEqual(w.groupComboBox.currentText(), group)
        self.assertEqual(w.notes.key, key)
        self.assertLess(w.notes_view.textCursor().position(), len("first line\nsecond line"))
        QTest.keyClick(w.notes_view, Qt.Key_Down)
        self.assertEqual(w.groupComboBox.currentText(), group)
        self.assertEqual(w.notes_view.toPlainText(), "first line\nsecond line")

    def test_thumbnail_is_single_column_and_loads_precomputed_image(self):
        from PyQt5.QtWidgets import QListView

        w = self.window
        self.assertFalse(w.listView.isWrapping())
        self.assertEqual(w.listView.flow(), QListView.TopToBottom)
        self.select_cluster()
        cluster = w.current_group().clusters[0]
        self.assertFalse(cluster.image.isNull())
        self.assertEqual((cluster.image.width(), cluster.image.height()), (720, 360))
        self.assertIn("−1.5 to +1.5 ms", w.thumbnail_status.text())

    def test_idle_thumbnail_reuse_and_eviction(self):
        w = self.window
        thumbs = w.thumbnails
        first = w.current_group()
        second = w.backend.sessions.groupsById[2]
        self.assertTrue(all(c.image.isNull() for c in second.clusters))
        thumbs.idle.stop()
        thumbs._warm_next()
        self.assertTrue(thumbs.prefetch.busy)
        self.wait_for_job(thumbs.prefetch, thumbs._warm_next)
        self.assertTrue(all(c.image.isNull() for c in second.clusters))
        with patch("spike_review.combinato_browser.thumbnails._render_group", side_effect=AssertionError), \
             patch("spike_review.combinato_browser.wire_panel.input_snapshot", side_effect=AssertionError):
            thumbs.request()
            w.navigation.open_next_summary_group()
            self.assertIs(w.current_group(), second)
            self.assertTrue(all(c.image.isNull() for c in first.clusters))
            self.assertTrue(all(not c.image.isNull() for c in second.clusters))
            w.navigation.move_local_group(-1)
            self.assertIs(w.current_group(), first)
        with patch("spike_review.combinato_browser.thumbnails.CACHE_ROWS", 2):
            thumbs.invalidate()
            thumbs.request()
            w.navigation.move_local_group(1)
            self.assertLessEqual(sum(map(len, thumbs.cache)), 2)
        thumbs.invalidate()
        self.assertFalse(thumbs.cache)
        self.assertFalse(thumbs.idle.isActive())

    def test_replaced_prefetched_thumbnail_is_revalidated(self):
        w = self.window
        thumbs = w.thumbnails
        thumbs.idle.stop()
        thumbs._warm_next()
        self.wait_for_job(thumbs.prefetch, thumbs._warm_next)
        path = Path(w.opened_sort) / "class_003_minus1_5_plus1_5ms.npz"
        path.write_bytes(b"invalid")
        w.navigation.move_local_group(1)
        self.assertTrue(w.current_group().clusters[0].image.isNull())
        self.assertIn("Cannot display", w.thumbnail_status.text())

    def test_bad_thumbnails_clear_old_images_and_explain_recovery(self):
        w = self.window
        self.select_cluster()
        for cid in (1, 2):
            path = Path(w.opened_sort) / f"class_{cid:03d}_minus1_5_plus1_5ms.npz"
            if cid == 1:
                path.unlink()
            else:
                path.write_bytes(b"PK\x03\x04broken")
        w.thumbnails.request()
        self.assertTrue(all(c.image.isNull() for c in w.current_group().clusters))
        self.assertIn("Missing thumbnails for clusters 1", w.thumbnail_status.text())
        self.assertIn("Cannot display thumbnails for clusters 2", w.thumbnail_status.text())
        self.assertIn("cleaned trace", w.thumbnail_status.text())

    def test_thumbnail_scale_tracks_current_group(self):
        from unittest.mock import patch
        from PyQt5.QtGui import QImage

        w = self.window
        group = w.current_group()
        for cluster, values in zip(group.clusters, ([-10.2, 3.1], [-4.1, 8.3])):
            path = Path(w.opened_sort) / f"class_{int(cluster.name):03d}_minus1_5_plus1_5ms.npz"
            shown = np.zeros((1, 97))
            shown[0, 48:50] = values
            shown[0, 0], shown[0, -1] = -500, 500
            mean = np.zeros(97)
            mean[48] = values[0]
            count = 1 if int(cluster.name) == 1 else 3
            np.savez_compressed(path, shown=shown, shown_types=np.array([0]), mean=mean, counts=np.array([0, 0, count]))
        w.thumbnails.invalidate()
        with patch("spike_review.combinato_browser.thumbnails.render_thumbnail", return_value=QImage(480, 240, QImage.Format_RGB32)) as render:
            w.thumbnails.request()
            self.assertEqual(render.call_count, 2)
            for call in render.call_args_list:
                self.assertAlmostEqual(call.args[1][0], -9.5625)
                self.assertAlmostEqual(call.args[1][1], 9.5625)
            group.clusters.pop()
            w.thumbnails.invalidate()
            w.thumbnails.request()
            self.assertAlmostEqual(render.call_args.args[1][0], -17.34)
            self.assertAlmostEqual(render.call_args.args[1][1], 17.34)

    def test_group_dropdown_is_above_classification_buttons(self):
        w = self.window
        w.show()
        self.app.processEvents()
        self.assertLess(w.groupComboBox.geometry().bottom(), w.artifactRadioButton.geometry().top())
        self.assertLess(w.groupComboBox.geometry().bottom(), w.multiRadioButton.geometry().top())
        self.assertLess(w.groupComboBox.geometry().bottom(), w.singleRadioButton.geometry().top())

    def test_one_group_view_keeps_only_requested_plots_visible(self):
        w = self.window
        figure = w.groupOverviewFigure
        for axes in (figure.meanDensAx, figure.meanDensLogAx, figure.meanAx):
            self.assertFalse(axes.get_visible())
        for axes in (figure.isiAx, figure.cumSpikeAx, figure.maxDistrAx, figure.overTimeAx):
            self.assertTrue(axes.get_visible())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        w.polarity_tabs.setCurrentIndex(1)
        self.assertFalse(figure.meanAx.get_visible())
        self.assertTrue(figure.overTimeAx.get_visible())

    def test_plot_corner_labels_survive_refresh_and_autocorrelogram_changes(self):
        w = self.window
        figure = w.groupOverviewFigure
        expected = (
            (figure.isiAx, "Inter-spike intervals"),
            (figure.cumSpikeAx, "Autocorrelogram"),
            (figure.maxDistrAx, "Distribution of amplitudes"),
            (figure.overTimeAx, "Amplitude over time"),
        )
        for _ in range(2):
            w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
            w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("1"))
            w.acg_range.setCurrentIndex(1)
            w.acg_range.setCurrentIndex(0)
            for axes, label in expected:
                self.assertEqual(sum(text.get_text() == label for text in axes.texts), 1)
            self.assertNotIn(
                "Cumulative spike count", [t.get_text() for t in figure.cumSpikeAx.texts]
            )

    def test_fano_uses_complete_one_second_bins_and_updates_for_group(self):
        w = self.window
        w.timeline.windows = [(0.0, 3000.0), (5000.0, 5500.0)]
        group = w.current_group()
        group.times = np.array([100.0, 1100.0, 1200.0, 1300.0, 5100.0])
        w.timeline.draw_rate()
        self.assertIn("5 s moving average", w.rate_axes.get_title(loc="right"))
        # Complete-bin counts [1, 3, 0]: population variance / mean = 7/6.
        self.assertIn("Fano (1 s): 1.17", w.groupOverviewFigure.overTimeAx.get_title(loc="center"))
        w.timeline.windows = [(0.0, 500.0)]
        w.timeline.draw_rate()
        self.assertIn("unavailable", w.groupOverviewFigure.overTimeAx.get_title(loc="center"))

    def test_all_groups_cross_polarities_and_channels_in_both_directions(self):
        w = self.window
        self.add_second_channel()
        w.polarity_tabs.setCurrentIndex(1)
        w.groupComboBox.setCurrentIndex(0)
        expected = [(channel, polarity, name)
                    for channel in ("A", "B")
                    for polarity in ("Negative", "Positive")
                    for name in ("Artifacts", "Unassigned", "1", "2")]
        for reverse in (False, True):
            for i, target in enumerate(reversed(expected) if reverse else expected):
                if i:
                    (w.prev_local_group if reverse else w.next_local_group).click()
                r = w.session.record
                self.assertEqual((r["channel"], r["polarity"], w.groupComboBox.currentText()), target)
                self.assertEqual(w.prev_local_group.isEnabled(), target != expected[0])
                self.assertEqual(w.next_local_group.isEnabled(), target != expected[-1])

    def test_group_boundary_respects_failed_save_and_selection_scope(self):
        w = self.window
        self.add_second_channel()
        w.polarity_tabs.setCurrentIndex(0)
        w.groupComboBox.setCurrentIndex(w.groupComboBox.count() - 1)
        with patch.object(w, "allow_switch", return_value=False):
            w.next_local_group.click()
        self.assertEqual(w.session.record["channel"], "A")
        self.assertEqual(w.channel_box.currentData(), "A")
        for record in w.catalog.records:
            if record["channel"] == "B":
                record["session"] = "2002-01-01"
        w.navigation.populate_channels()
        self.assertFalse(w.next_local_group.isEnabled())

    def test_group_and_non_artifact_navigation_have_distinct_scopes(self):
        w = self.window
        w.polarity_tabs.setCurrentIndex(1)
        box = w.groupComboBox
        box.setCurrentIndex(0)
        self.assertEqual(box.currentText(), "Artifacts")
        self.assertFalse(w.prev_local_group.isEnabled())
        w.next_local_group.click()
        self.assertEqual(box.currentText(), "Unassigned")
        w.next_local_group.click()
        self.assertEqual(box.currentText(), "1")
        w.save_type(-1)
        # Summary's show-all setting must not turn non-artifact navigation
        # into artifact navigation.
        w.navigation.summary_scope = w.navigation.selection_scope()
        w.navigation.summary_show_all = True
        w.navigation.update_navigation_buttons()
        self.assertFalse(w.previous_group.isEnabled())
        w.next_group.click()
        self.assertEqual(box.currentText(), "2")
        self.assertTrue(w.next_local_group.isEnabled())
        w.prev_local_group.click()
        self.assertEqual(box.currentText(), "1")
        self.assertEqual(w.current_group().group_type, -1)

    def test_first_thumbnail_click_highlights_its_waveform_and_isi(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        w = self.window
        w.show()
        self.app.processEvents()
        view = w.listView
        model = view.model()
        self.assertEqual(len(model.clusters), 2)
        self.assertFalse(view.selectedIndexes())
        # Ensure each cluster has an ISI within Combinato's plotted range.
        for cluster in model.clusters:
            cluster.times[:] = np.arange(len(cluster.times), dtype=float) * 2
        for row in (0, 1, 0):
            QTest.mouseClick(
                view.viewport(), Qt.LeftButton, pos=view.visualRect(model.index(row)).center()
            )
            self.app.processEvents()
            self.assertEqual(view.selectedIndexes()[0].row(), row)
            self.assertEqual(w.groupOverviewFigure.meanAx.lines[row].get_color(), "r")
            self.assertEqual(w.groupOverviewFigure.overTimeAx.lines[row].get_color(), "r")
            self.assertTrue(w.groupOverviewFigure.additionalIsiPatches)

    def test_reset_scope_notes_and_labels(self):
        from PyQt5.QtWidgets import QDialog, QRadioButton
        w = self.window
        self.assertTrue(w.reset_sort_button.isEnabled())
        for backend, _ in w.backends.values():
            f = backend.sorting_manager.sorting.h5fid
            f.create_array("/", "groups_orig", np.array([[1, 1], [2, 1], [3, -1]]))
            f.create_array("/", "types_orig", np.array([[-1, -1], [1, 1]]))
            f.flush()
        self.assertEqual(w.current_group().groupId, 1)
        w.curation.set_type(-1)
        w.notes_view.setPlainText("Preserve this note")
        w.confidence_options["high"].click()
        key = w.notes.key
        other = dict(w.catalog.records[0], session="other", run_key="other",
                     sortdir=str(self.root / "other"))
        path = Path(other["sortdir"]) / "sort_cat.h5"
        path.parent.mkdir()
        w.backend.sorting_manager.sorting.snapshot(path)
        w.catalog.records.append(other)
        with patch.object(QDialog, "exec_", return_value=QDialog.Rejected):
            w.reset_sort_button.click()
        self.assertEqual(w.current_group().group_type, -1)
        self.assertTrue(w.confidence_options["high"].isChecked())
        with patch.object(QDialog, "exec_", return_value=QDialog.Accepted), patch(
                "PyQt5.QtWidgets.QMessageBox.critical") as error:
            w.reset_sort_button.click()
            error.assert_not_called()
        self.assertEqual(w.notes_view.toPlainText(), "Preserve this note")
        self.assertTrue(w.confidence_options["low"].isChecked())
        self.assertEqual(w.notes.store.load(key)["confidence"], "low")
        self.assertFalse(w.curation.can_undo())
        for backend, _ in w.backends.values():
            self.assertEqual(backend.sessions.groupsById[1].group_type, 1)
            self.assertEqual(backend.sessions.groupsById[2].group_type, -1)
            root = backend.sorting_manager.sorting.h5fid.root
            self.assertEqual(dict(root.types[:])[2], -1)
            self.assertEqual(dict(root.groups[:])[3], 2)
            self.assertEqual(dict(root.groups_orig[:])[3], -1)
        with tables.open_file(path) as f:
            self.assertEqual(dict(f.root.types[:])[2], 2)
        def choose_all(dialog):
            next(r for r in dialog.findChildren(QRadioButton) if r.text().startswith("Everything")).click()
            return QDialog.Accepted
        with patch.object(QDialog, "exec_", choose_all), patch(
                "PyQt5.QtWidgets.QMessageBox.critical") as error:
            w.reset_sort_button.click()
            error.assert_not_called()
        with tables.open_file(path) as f:
            self.assertEqual(dict(f.root.types[:])[2], -1)
        w.curation.set_type(2)
        self.assertEqual(w.current_group().group_type, 2)

    def test_reset_failure_rolls_back(self):
        from PyQt5.QtWidgets import QDialog
        import os
        w = self.window
        for backend, _ in w.backends.values():
            f = backend.sorting_manager.sorting.h5fid
            f.create_array("/", "groups_orig", f.root.groups[:])
            f.create_array("/", "types_orig", f.root.types[:])
        w.confidence_options["high"].click()
        w.notes.save()
        original = os.replace
        calls = []
        def fail_second(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("test write failure")
            return original(src, dst)
        with patch.object(QDialog, "exec_", return_value=QDialog.Accepted), patch(
                "PyQt5.QtWidgets.QMessageBox.critical") as error, patch("os.replace", fail_second):
            w.reset_sort_button.click()
            error.assert_called_once()
        self.assertIn("test write failure", str(error.call_args))
        self.assertEqual(w.notes.store.load(w.notes.key)["confidence"], "high")
        for backend, _ in w.backends.values():
            self.assertEqual(dict(backend.sorting_manager.sorting.h5fid.root.types[:])[2], 2)

    def test_confidence_persists_per_group_and_defaults_low(self):
        w = self.window
        self.assertTrue(w.confidence_options["low"].isChecked())
        w.confidence_options["high"].click()
        self.assertTrue(w.notes.save())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertTrue(w.confidence_options["low"].isChecked())
        w.confidence_options["low"].click()
        self.assertTrue(w.notes.save())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("1"))
        self.assertTrue(w.confidence_options["high"].isChecked())
        w.confidence_options["low"].click()
        self.assertTrue(w.notes.save())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertTrue(w.confidence_options["low"].isChecked())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("1"))
        self.assertTrue(w.confidence_options["low"].isChecked())

    def test_membership_warning_survives_saves_and_clears_after_undo(self):
        w = self.window
        self.select_cluster()
        w.notes_view.setPlainText("Review before moving a cluster")
        self.assertTrue(w.notes.save())
        w.move(w.backend.sessions.groupsByName["2"])
        self.assertIn("membership changed", w.notes_status.text())
        self.assertTrue(w.notes.save())
        self.assertIn("membership changed", w.notes_status.text())
        w.updateGroupsList("1")
        self.assertIn("membership changed", w.notes_status.text())
        saved = json.loads(w.notes.path(w.notes.key).read_text())
        self.assertEqual(saved["classes_at_note_creation"], [1, 2])
        w.undo_curation()
        self.assertNotIn("membership changed", w.notes_status.text())

    def test_tidy_checks_notes_against_renumbered_membership(self):
        w = self.window
        self.select_cluster()
        w.notes_view.setPlainText("Original group one")
        w.notes.save()
        w.move(w.backend.sessions.groupsByName["2"])
        w.actionTidyGroups_triggered()
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("1"))
        self.assertIn("membership changed", w.notes_status.text())

    def test_supported_edits_and_undo_restore_group_state(self):
        w = self.window

        def state():
            return sorted(
                (gid, g.name, g.group_type, tuple(c.name for c in g.clusters))
                for gid, g in w.backend.sessions.groupsById.items()
            )

        actions = [
            lambda: w.save_type(2),
            lambda: w.move(w.backend.sessions.groupsByName["2"]),
            w.split_selected,
            w.actionNewGroup_triggered,
            lambda: w.merge_groups("1", "2"),
            w.actionTidyGroups_triggered,
        ]
        for action in actions:
            self.select_cluster()
            before = state()
            action()
            w.undo_curation()
            self.assertEqual(state(), before)
            self.assertFalse(w.backend.sessions.dirty)

    def test_failed_autosave_retains_edits_and_blocks_switch_until_retry(self):
        from PyQt5.QtWidgets import QMessageBox

        w = self.window
        self.select_cluster()
        with patch.object(
            w.backend.sessions, "save", side_effect=OSError("injected failure")
        ), patch.object(QMessageBox, "critical"):
            w.save_type(2)
            self.assertTrue(w.backend.sessions.dirty)
            self.assertFalse(w.allow_switch())
        self.assertEqual(w.backend.sessions.groupsByName["1"].group_type, 2)
        self.assertTrue(w.allow_switch())
        self.assertFalse(w.backend.sessions.dirty)

    def add_second_channel(self):
        w = self.window
        original = Path(self.records[0]["run_key"])
        destination = original.parent / "B"
        # Snapshot open HDF5 handles through their owning libraries.
        handles = {Path(f.filename): f for backend, _ in w.backends.values()
                   for f in self.handles_for(backend)}

        def copy_fixture(src, dst):
            handle = handles.get(Path(src))
            if handle is None:
                return shutil.copy2(src, dst)
            handle.flush()
            Path(dst).write_bytes(handle.get_file_image())
            return dst

        shutil.copytree(original, destination, copy_function=copy_fixture)
        records = [
            dict(
                record,
                channel="B",
                run_key=str(destination),
                datafile=str(destination / "data_A.h5"),
                sortdir=str(destination / Path(record["sortdir"]).name),
            )
            for record in self.records
        ]
        w.catalog.records.extend(records)
        w.navigation.populate_channels()
        return records

    @staticmethod
    def handles_for(backend):
        manager = backend.sorting_manager
        return [manager.h5datafile, manager.sorting.h5fid]

    def wait_for_job(self, job, poll):
        from PyQt5.QtTest import QTest

        deadline = time.monotonic() + 3
        while job.busy and time.monotonic() < deadline:
            QTest.qWait(5)
            poll()
        self.assertFalse(job.busy, "Background operation timed out")

    def test_channel_pca_defaults_to_wavelets_and_tracks_labels_and_polarity(self):
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        self.assertFalse(hasattr(pane, "input_mode"))
        self.assertEqual(set(pane.payload["groups"]), {1, 2})
        w.save_type(-1)
        self.wait_for_job(pane.job, pane._poll)
        self.assertEqual(set(pane.payload["types"][pane.payload["groups"] == 1]), {-1})
        w.polarity_tabs.setCurrentIndex(1)
        self.wait_for_job(pane.job, pane._poll)
        self.assertIn("Negative", pane.status.text())
        self.assertEqual(set(pane.payload["types"][pane.payload["groups"] == 1]), {1})

    def test_pca_right_plot_tracks_selected_group_and_assignment_layers(self):
        from matplotlib.colors import to_hex

        w = self.window
        pane = w.projection_pane
        sorting = w.backend.sorting_manager.sorting
        sorting.matches[:] = np.tile([0, 1, 2], 8)
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        legend = [text.get_text() for text in pane.ax_clusters.get_legend().get_texts()]
        self.assertIn("Group 1 · MU", legend)
        self.assertIn("Group 2 · SU", legend)
        self.assertEqual(
            [to_hex(artist.get_facecolors()[0]) for artist in pane.ax_matches.collections],
            ["#ff7700", "#00aaff", "#0000ff"],
        )
        for artist in pane.ax_matches.collections:
            self.assertTrue(np.all(pane.payload["groups"][pane.pick_map[artist]] == 1))
        original_result = pane.result
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertIs(pane.result, original_result)
        self.assertIn("Selected group 2", pane.ax_matches.get_title())
        for artist in pane.ax_matches.collections:
            self.assertTrue(np.all(pane.payload["groups"][pane.pick_map[artist]] == 2))

    def test_pca_highlights_selected_thumbnails_without_changing_lasso(self):
        from PyQt5.QtCore import QItemSelectionModel

        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        view = w.listView
        model = view.model()
        selection = view.selectionModel()
        pane.ax_matches.set_xlim(-3, 3)
        pane.selected_events = np.array([np.flatnonzero(pane.payload["groups"] == 2)[0]])
        for rows in ((0,), (0, 1), (1,), ()):
            selection.clearSelection()
            for row in rows:
                selection.select(model.index(row), QItemSelectionModel.Select)
            selected_ids = [int(model.clusters[row].name) for row in rows]
            chosen = pane.result["chosen"]
            mask = np.isin(chosen, pane.selected_events)
            artists = {c.get_label(): c for c in pane.ax_clusters.collections}
            np.testing.assert_allclose(artists["Selected"].get_offsets(), pane.result["scores"][mask])
            self.assertEqual("Thumbnail" in artists, bool(rows))
            if rows:
                thumbnail = np.isin(pane.payload["clusters"][chosen], selected_ids)
                np.testing.assert_allclose(artists["Thumbnail"].get_offsets(), pane.result["scores"][thumbnail])
                self.assertFalse(np.array_equal(artists["Thumbnail"].get_edgecolors(),
                                                artists["Selected"].get_edgecolors()))
            self.assertEqual(len(pane.selected_events), 1)
            self.assertEqual(pane.ax_matches.get_xlim(), (-3, 3))
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertEqual(len(pane.selected_events), 0)
        self.assertNotIn("Selected", pane.ax_matches.get_legend_handles_labels()[1])

    def test_pca_thumbnail_click_toggles_highlight(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        w = self.window
        w.show()
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        view = w.listView
        model = view.model()
        self.app.processEvents()
        def click(row, modifiers=Qt.NoModifier):
            QTest.mouseClick(view.viewport(), Qt.LeftButton, modifiers,
                             view.visualRect(model.index(row)).center())
            self.app.processEvents()
        click(0)
        self.assertTrue(view.selectionModel().isSelected(model.index(0)))
        self.assertIn('Thumbnail', pane.ax_matches.get_legend_handles_labels()[1])
        click(0)
        self.assertFalse(view.selectedIndexes())
        self.assertNotIn('Thumbnail', pane.ax_matches.get_legend_handles_labels()[1])
        click(0)
        click(1, Qt.ControlModifier)
        self.assertEqual(len(view.selectedIndexes()), 2)
        click(0)
        self.assertEqual([i.row() for i in view.selectedIndexes()], [1])

    def test_pca_lasso_previews_all_selected_group_events_and_clears(self):
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        # Simulate a plot sample smaller than the full PCA population.
        pane.result["chosen"] = pane.result["chosen"][:3]
        pane.result["scores"] = pane.result["all_scores"][pane.result["chosen"]]
        pane._draw()
        coords = pane.result["all_scores"]
        lo, hi = coords.min(axis=0) - 1, coords.max(axis=0) + 1
        pane.lasso_button.setChecked(True)
        self.assertIsNotNone(pane.lasso)
        pane._select_region([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])])
        expected = np.flatnonzero(pane.payload["groups"] == 1)
        np.testing.assert_array_equal(pane.selected_events, expected)
        self.wait_for_job(pane.preview_job, pane._poll_preview)
        self.assertIn(f"Selected: {len(expected)} events", pane.ax_wave.get_title())
        self.assertEqual(len(pane.ax_wave.lines), len(expected))
        self.assertIsNotNone(pane.lasso)
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertEqual(len(pane.selected_events), 0)
        self.assertEqual(len(pane.ax_wave.lines), 0)
        pane.lasso_button.setChecked(False)
        self.assertIsNone(pane.lasso)

    def test_pca_left_lasso_includes_all_groups_even_unsampled(self):
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.result["chosen"] = pane.result["chosen"][:3]
        pane.result["scores"] = pane.result["all_scores"][pane.result["chosen"]]
        pane._draw()
        scores = pane.result["all_scores"]
        lo, hi = scores.min(axis=0) - 1, scores.max(axis=0) + 1
        pane._select_region([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], all_groups=True)
        self.assertEqual(len(pane.selected_events), len(pane.payload["groups"]))
        self.assertEqual(set(pane.payload["groups"][pane.selected_events]), {1, 2})
        self.assertIn("2 group(s)", pane.ax_wave.get_title())

    def test_pca_waveform_peak_aligned_time_limits(self):
        w = self.window
        pane = w.projection_pane
        self.assertEqual(pane.navigation_buttons["save_figure"].text(), "Save IMG")
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.selected_events = np.flatnonzero(pane.payload["groups"] == 1)
        pane._preview_selection()
        self.wait_for_job(pane.preview_job, pane._poll_preview)
        self.assertEqual(pane.ax_wave.get_xlim(), (-1, 1.5))
        self.assertEqual(pane.ax_wave.get_xlabel(), "Time from saved detection (ms)")

    def test_pca_save_and_load_selection_uses_stored_event_ids(self):
        from PyQt5.QtWidgets import QInputDialog
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        expected = np.array([0, 3, 10])
        pane.selected_events = expected.copy()
        with patch.object(QInputDialog, "getText", return_value=("Tight center", True)):
            pane._save_selection()
        files = list(pane._selection_directory().glob("*.json"))
        self.assertEqual(len(files), 1)
        value = json.loads(files[0].read_text())
        np.testing.assert_array_equal(value["event_ids"], pane.payload["event_ids"][expected])
        pane._clear_selection()
        with patch.object(QInputDialog, "getItem", side_effect=lambda *args: (args[3][0], True)):
            pane._load_selection()
        np.testing.assert_array_equal(pane.selected_events, expected)
        self.wait_for_job(pane.preview_job, pane._poll_preview)
        self.assertIn("Selected: 3 events", pane.ax_wave.get_title())

    def test_pca_compact_buttons_switch_navigation_and_lasso(self):
        w = self.window
        pane = w.projection_pane
        w.show()
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        self.app.processEvents()
        self.assertLessEqual(pane.status.height(), pane.status.sizeHint().height() + 2)
        self.assertLess(pane.canvas.y() - pane.status.geometry().bottom(), 15)
        pane.navigation_buttons["pan"].click()
        self.assertTrue(pane.toolbar._actions["pan"].isChecked())
        self.assertTrue(pane.navigation_buttons["pan"].isChecked())
        pane.lasso_button.click()
        self.assertTrue(pane.lasso_button.isChecked())
        self.assertFalse(pane.toolbar._actions["pan"].isChecked())
        self.assertIsNotNone(pane.lasso)
        pane.navigation_buttons["zoom"].click()
        self.assertFalse(pane.lasso_button.isChecked())
        self.assertTrue(pane.navigation_buttons["zoom"].isChecked())
        self.assertIsNone(pane.lasso)

    def test_pca_lasso_accepts_mouse_gesture(self):
        from matplotlib.backend_bases import MouseEvent
        w = self.window
        pane = w.projection_pane
        w.show()
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.lasso_button.setChecked(True)
        pane.canvas.draw()
        xlo, xhi = pane.ax_matches.get_xlim()
        ylo, yhi = pane.ax_matches.get_ylim()
        vertices = [(xlo + (xhi-xlo)*a, ylo + (yhi-ylo)*b)
                    for a, b in ((.01, .01), (.99, .01), (.99, .99), (.01, .99), (.01, .01))]
        for name, vertex in zip(["button_press_event", "motion_notify_event", "motion_notify_event", "motion_notify_event", "button_release_event"], vertices):
            x, y = pane.ax_matches.transData.transform(vertex)
            event = MouseEvent(name, pane.canvas, x, y, button=1)
            pane.canvas.callbacks.process(name, event)
        self.assertGreater(len(pane.selected_events), 0)
        self.assertIn("Selected:", pane.ax_wave.get_title())
        pane.canvas.draw()
        xlo, xhi = pane.ax_clusters.get_xlim()
        ylo, yhi = pane.ax_clusters.get_ylim()
        vertices = [(xlo + (xhi-xlo)*a, ylo + (yhi-ylo)*b)
                    for a, b in ((.01, .01), (.99, .01), (.99, .99), (.01, .99), (.01, .01))]
        for name, vertex in zip(["button_press_event", "motion_notify_event", "motion_notify_event", "motion_notify_event", "button_release_event"], vertices):
            x, y = pane.ax_clusters.transData.transform(vertex)
            pane.canvas.callbacks.process(name, MouseEvent(name, pane.canvas, x, y, button=1))
        self.assertEqual(set(pane.payload["groups"][pane.selected_events]), {1, 2})

    def test_pca_click_toggles_and_lasso_adds_to_selection(self):
        from matplotlib.backend_bases import MouseEvent

        w = self.window
        pane = w.projection_pane
        w.show()
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.lasso_button.setChecked(True)
        pane.canvas.draw()
        group_indices = np.flatnonzero(pane.payload["groups"] == 1)
        first, second = group_indices[:2]

        def click(index):
            x, y = pane.ax_matches.transData.transform(pane.result["all_scores"][index])
            for name in ("button_press_event", "button_release_event"):
                pane.canvas.callbacks.process(name, MouseEvent(name, pane.canvas, x, y, button=1))
            self.app.processEvents()

        for button, size in ((3, 12), (1, 1)):
            x, y = pane.ax_matches.transData.transform(pane.result["all_scores"][first])
            for name, dx, dy in (("button_press_event", -1, -1), ("motion_notify_event", 2, -1),
                                 ("motion_notify_event", 2, 2), ("motion_notify_event", -1, 2),
                                 ("button_release_event", -1, -1)):
                event = MouseEvent(name, pane.canvas, x + dx*size, y + dy*size, button=button)
                pane.canvas.callbacks.process(name, event)
            self.app.processEvents()
            np.testing.assert_array_equal(pane.selected_events, [] if button == 3 else [first])
        self.assertEqual(pane.clicked_events, {first})
        self.wait_for_job(pane.preview_job, pane._poll_preview)
        self.assertEqual(len(pane.ax_wave.lines), 1)
        click(second)
        np.testing.assert_array_equal(pane.selected_events, np.sort([first, second]))
        click(first)
        np.testing.assert_array_equal(pane.selected_events, [second])
        scores = pane.result["all_scores"]
        lo, hi = scores.min(axis=0) - 1, scores.max(axis=0) + 1
        pane._select_region([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], all_groups=True)
        np.testing.assert_array_equal(pane.selected_events, np.arange(len(scores)))
        pane._clear_selection()
        self.assertEqual(len(pane.selected_events), 0)

    def test_failed_comparison_removes_old_plot_and_allows_retry(self):
        pane = self.window.wire_panel
        pane.figure.subplots().plot([0, 1])
        with patch("spike_review.combinato_browser.wire_panel.calculate_wire_means",
                   side_effect=FileNotFoundError(2, "Missing", "/run/RUN.json")):
            pane.calculate()
            self.wait_for_job(pane.job, pane.poll)
        self.assertFalse(pane.figure.axes)
        self.assertTrue(pane.button.isEnabled())
        self.assertIn("Restore the run metadata", pane.status.text())

    def test_preview_failure_keeps_selection(self):
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.selected_events = np.array([0, 1])
        with patch.object(pane, "preview_extract", side_effect=ValueError("No run metadata for this sorting")):
            pane._preview_selection()
            self.wait_for_job(pane.preview_job, pane._poll_preview)
        np.testing.assert_array_equal(pane.selected_events, [0, 1])
        self.assertIn("RUN.json", pane.ax_wave.texts[0].get_text())
        pane._preview_selection()
        self.wait_for_job(pane.preview_job, pane._poll_preview)
        self.assertTrue(pane.ax_wave.lines)

    def test_wire_panel_is_on_demand_and_shows_common_event_count(self):
        import numpy as np
        from unittest.mock import patch

        w = self.window
        pane = w.wire_panel
        self.assertEqual(w.tabWidget.indexOf(w.allGroupsTab), -1)
        self.assertEqual(w.tabWidget.indexOf(w.compareTab), -1)
        self.assertGreaterEqual(w.tabWidget.indexOf(pane), 0)
        w.tabWidget.setCurrentWidget(pane)
        self.assertIs(w.overlap_button.parentWidget(), pane)
        self.assertIs(w.overlap_view.parentWidget(), pane)
        self.assertFalse(pane.job.busy)
        result = dict(
            channels=["A1", "A2"],
            means_uv={
                ("Spectral interpolation", "A1"): np.arange(97),
                ("Linear regression", "A1"): np.arange(97),
            },
            time_ms=np.linspace(-1.5, 1.5, 97),
            events_included=5,
            events_eligible=5,
            events_total=6,
            mask_count=1,
            source_count=2,
            unavailable=["Linear regression A2: unavailable"],
        )
        with patch("spike_review.combinato_browser.wire_panel.calculate_wire_means", return_value=result):
            pane.calculate()
            self.wait_for_job(pane.job, pane.poll)
        self.assertEqual(len(pane.figure.axes), 2)
        self.assertIn("5 / 6 events", pane.figure._suptitle.get_text())
        self.assertIn("A2: unavailable", pane.status.text())
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.assertEqual(len(pane.figure.axes), 0)
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("1"))
        self.assertEqual(len(pane.figure.axes), 2)
        self.assertIn("Loaded saved wire means", pane.status.text())
        pane.reset()
        pane.refresh_context()
        self.assertEqual(len(pane.figure.axes), 2)
        self.assertIn("Loaded saved wire means", pane.status.text())
        w.tabWidget.setCurrentWidget(w.oneGroupTab)
        with patch("spike_review.combinato_browser.wire_panel.input_snapshot") as snapshot:
            w.navigation.move_local_group(1)
            w.navigation.move_local_group(-1)
            snapshot.assert_not_called()
            self.assertFalse(pane.figure.axes)
        w.tabWidget.setCurrentWidget(pane)
        self.assertIn("Loaded saved wire means", pane.status.text())

    def test_polarities_have_independent_undo_histories(self):
        w = self.window
        self.select_cluster()
        w.save_type(2)
        w.polarity_tabs.setCurrentIndex(1)
        self.select_cluster()
        w.save_type(-1)
        w.polarity_tabs.setCurrentIndex(0)
        self.select_cluster()
        self.assertEqual(w.current_group().group_type, 2)
        w.undo_curation()
        self.assertEqual(w.current_group().group_type, 1)
        w.polarity_tabs.setCurrentIndex(1)
        self.select_cluster()
        self.assertEqual(w.current_group().group_type, -1)
        w.undo_curation()
        self.assertEqual(w.current_group().group_type, 1)

    def test_split_is_one_transaction_and_failed_edit_rolls_back(self):
        from PyQt5.QtWidgets import QMessageBox

        w = self.window
        self.select_cluster()
        w.split_selected()
        self.assertEqual(len(w.curation.history[w.opened_sort]), 1)
        self.assertEqual(len(w.current_group().clusters), 1)
        w.undo_curation()
        self.assertEqual([c.name for c in w.current_group().clusters], [1, 2])
        self.assertFalse(w.curation.can_undo())
        sessions = w.backend.sessions
        create = sessions.newGroup

        def partial_failure():
            create()
            raise ValueError("injected mutation failure")

        before_ids = set(sessions.groupsById)
        with patch.object(sessions, "newGroup", side_effect=partial_failure), patch.object(
            QMessageBox, "critical"
        ):
            w.split_selected()
        self.assertEqual(set(sessions.groupsById), before_ids)
        self.assertEqual([c.name for c in w.current_group().clusters], [1, 2])
        self.assertFalse(w.curation.can_undo())
        self.assertFalse(sessions.dirty)

    def test_failed_open_preserves_active_run_and_releases_partial_open(self):
        from PyQt5.QtWidgets import QMessageBox

        w = self.window
        records = self.add_second_channel()
        current = (w.backend, w.opened_sort, w.notes.key)
        factory = w.backend_factory
        prepared = []

        def fail_second(datafile, sortdir, *args):
            if sortdir == records[1]["sortdir"]:
                raise OSError("injected open failure")
            candidate = factory(datafile, sortdir, *args)
            prepared.append(candidate)
            return candidate

        w.backend_factory = fail_second
        w.channel_box.setCurrentIndex(w.channel_box.findData("B"))
        with patch.object(QMessageBox, "critical"):
            w.open_selection()
        self.assertEqual((w.backend, w.opened_sort, w.notes.key), current)
        self.assertEqual(len(prepared), 1)
        self.assertTrue(all(not handle.isopen for handle in self.handles_for(prepared[0])))
        self.assertTrue(all(handle.isopen for handle in self.handles_for(w.backend)))

    def test_switch_and_close_explicitly_release_handles_and_history(self):
        w = self.window
        self.add_second_channel()
        old_handles = [
            handle for backend, _ in w.backends.values() for handle in self.handles_for(backend)
        ]
        w.save_type(2)
        self.assertTrue(w.curation.can_undo())
        w.channel_box.setCurrentIndex(w.channel_box.findData("B"))
        w.open_selection()
        self.assertTrue(all(not handle.isopen for handle in old_handles))
        self.assertFalse(w.curation.can_undo())
        self.assertEqual(w.notes.key[0], w.opened_sort)
        self.assertEqual(w.session.record["channel"], "B")
        new_handles = [
            handle for backend, _ in w.backends.values() for handle in self.handles_for(backend)
        ]
        w.close()
        self.assertTrue(all(not handle.isopen for handle in new_handles))
        self.assertIsNone(w.backend)
        for feature in (w.timeline, w.overlap, w.wire_panel):
            self.assertFalse(feature.job.busy)
            with self.assertRaises(RuntimeError):
                feature.job.submit(lambda: None)

    def test_summary_shows_saved_and_default_confidence(self):
        from PyQt5.QtWidgets import QApplication, QDialog, QTableWidget
        w = self.window
        w.confidence_options["high"].click()

        # Keep assertions on the unittest stack. Exceptions in a Qt timer can
        # terminate the interpreter or leave the modal loop running in CI.
        def check(dialog):
            dialog.show()
            self.addCleanup(dialog.close)
            QApplication.processEvents()
            table = dialog.findChild(QTableWidget)
            headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
            self.assertIn("Confidence", headers)
            # The offscreen Windows font can require more than 160 pixels
            # for a single label. Check that labels fit without excess space.
            metrics = table.fontMetrics()
            longest = max(metrics.horizontalAdvance(label)
                          for label in ("Artifact", "Unassigned", "Multi-unit", "Single-unit"))
            width = table.columnWidth(3)
            self.assertGreaterEqual(width, longest)
            self.assertLessEqual(width, longest + 32)
            values = {(table.item(r, 1).text(), table.item(r, 2).text()): table.item(r, 4).text()
                      for r in range(table.rowCount())}
            self.assertEqual(values[("Positive", "1")], "High")
            self.assertEqual(values[("Positive", "2")], "Low")
            dialog.accept()
        with patch.object(QDialog, "exec_", check):
            w.navigation.show_recording_summary()

    def test_summary_navigation_opens_the_requested_channel_polarity_and_group(self):
        w = self.window
        self.add_second_channel()
        row = next(
            row
            for row in w.navigation.recording_summary_rows()
            if row[0]["channel"] == "B" and row[0]["polarity"] == "Negative" and row[2] == 2
        )
        self.assertTrue(w.navigation.open_summary_row(row, w))
        self.assertEqual(w.session.record["channel"], "B")
        self.assertEqual(w.session.record["polarity"], "Negative")
        self.assertEqual(w.groupComboBox.currentText(), "2")

    def test_pca_tracks_group_changes_and_overlap_errors_return_control(self):
        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        self.assertIsNotNone(pane.result)
        self.assertEqual(set(pane.payload["groups"]), {1, 2})
        w.groupComboBox.setCurrentIndex(w.groupComboBox.findText("2"))
        self.wait_for_job(pane.job, pane._poll)
        self.assertEqual(set(pane.payload["groups"]), {1, 2})
        # The synthetic fixture deliberately has no timing metadata.
        w.tabWidget.setCurrentWidget(w.wire_panel)
        w.overlap.calculate()
        self.wait_for_job(w.overlap.job, w.overlap.poll)
        self.assertTrue(w.overlap_button.isEnabled())
        self.assertIn("Overlap unavailable", w.overlap_view.toPlainText())
        self.select_cluster()
        self.assertEqual(w.overlap_view.toPlainText(), "")


if __name__ == "__main__":
    unittest.main()


class CandidateButtonTests(SessionBrowserTests):
    def test_candidate_buttons_follow_boundaries_and_curation(self):
        w = self.window
        w.polarity_tabs.setCurrentIndex(1)
        self.select_cluster("1")
        self.assertFalse(w.previous_group.isEnabled())
        self.assertTrue(w.next_group.isEnabled())
        w.next_group.click()
        self.assertEqual(w.groupComboBox.currentText(), "2")
        self.assertTrue(w.previous_group.isEnabled())
        w.polarity_tabs.setCurrentIndex(0)
        self.select_cluster("2")
        self.assertFalse(w.next_group.isEnabled())
        w.previous_group.click()
        self.assertEqual(w.groupComboBox.currentText(), "1")
        w.save_type(-1)
        self.assertTrue(w.next_group.isEnabled())
        w.undo_curation()
        self.assertEqual(w.current_group().group_type, 1)
