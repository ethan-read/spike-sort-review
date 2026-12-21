"""End-to-end edits on the session browser's disposable channel."""

import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import test_combinato_session_browser as gui


class ManualTests(unittest.TestCase):
    setUpClass = classmethod(gui.SessionBrowserTests.setUpClass.__func__)
    setUp = gui.SessionBrowserTests.setUp
    close_window = gui.SessionBrowserTests.close_window
    wait_for_job = gui.SessionBrowserTests.wait_for_job

    def edit(self, action, ids, target=None):
        from PyQt5.QtWidgets import QMessageBox

        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.object(QMessageBox, "critical") as error,
            patch.object(QMessageBox, "warning") as warning,
        ):
            self.window.curation.edit_events(action, ids, target)
            error.assert_not_called()
            warning.assert_not_called()

    def test_delete_selected_manual_cluster(self):
        from PyQt5.QtWidgets import QMessageBox
        from PyQt5.QtCore import QItemSelectionModel
        w = self.window
        button = w.delete_cluster_button
        group = w.current_group()
        w.listView.setCurrentIndex(group.index(0))
        self.assertFalse(button.isEnabled())
        self.edit("create", [0, 8])
        self.edit("create", [0])
        self.assertTrue(button.isEnabled())
        selection = w.listView.selectionModel()
        selection.select(group.index(0), QItemSelectionModel.Select)
        self.assertFalse(button.isEnabled())
        selection.select(group.index(0), QItemSelectionModel.Deselect)
        self.assertTrue(button.isEnabled())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
            button.click()
        self.assertEqual(len(group.clusters), 4)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            button.click()
        self.assertFalse(button.isEnabled())
        self.assertEqual(len(group.clusters), 3)
        np.testing.assert_array_equal(group.clusters[-1].ids, [0, 8])
        w.undo_curation()
        self.assertEqual(len(w.current_group().clusters), 4)

    def test_individual_automatic_navigation(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        w = self.window
        self.edit("create", [0, 8])
        pane = w.individual_events
        w.show()
        w.activateWindow()
        w.tabWidget.setCurrentWidget(pane)
        pane.scope.setFocus()
        self.app.processEvents()
        self.assertEqual(pane.scope.count(), 1 + len(w.current_group().clusters))
        c = next(c for c in w.current_group().clusters if not c.manual and len(c.times) > 1)
        pane.scope.setCurrentIndex(pane.scope.findData(int(c.name)))
        np.testing.assert_array_equal(pane.times, np.sort(c.times))
        QTest.keyClick(pane.scope, Qt.Key_Right)
        self.assertEqual(pane.number.value(), 2)
        QTest.keyClick(pane.scope, Qt.Key_Left)
        self.assertEqual(pane.number.value(), 1)
        self.assertFalse(pane.remove_event.isEnabled())

    def test_individual_event_removal(self):
        from PyQt5.QtWidgets import QMessageBox
        w = self.window
        self.edit("create", [0, 8])
        self.edit("create", [0])
        pane = w.individual_events
        def trace(record, records, channels, time, **kwargs):
            return np.arange(3), [("current", record)], {("current", channels[0]): np.ones(3)}, []
        with patch("spike_review.combinato_browser.individual_events.extract_event", trace):
            w.tabWidget.setCurrentWidget(pane)
            pane.scope.setCurrentIndex(1)
            self.wait_for_job(pane.job, pane.poll)
            self.assertTrue(pane.remove_event.isEnabled())
            self.assertEqual(pane.ids[0], 0)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                pane.remove_event.click()
            np.testing.assert_array_equal(pane.ids, [8])
            self.assertIn(0, pane.events[pane.scope.itemData(2)][1])
            w.undo_curation()
            np.testing.assert_array_equal(pane.ids, [0, 8])
            pane.scope.setCurrentIndex(0)
            self.assertFalse(pane.remove_event.isEnabled())

    def test_edit_and_reopen(self):
        w = self.window
        from PyQt5.QtWidgets import QMessageBox

        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        s = w.backend.sorting_manager.sorting
        original = s.classes.copy()
        times = w.current_group().times.copy()
        w.notes_view.setPlainText("retain this")
        w.notes.save()
        scores = pane.result["all_scores"]
        pane.selected_events = np.flatnonzero(
            np.isin(pane.payload["event_ids"], [0, 8])
        )
        pane._draw()
        pane.ax_matches.set_xlim(-2, 2)
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.object(QMessageBox, "critical") as error,
        ):
            pane.edit_buttons["create"].click()
            error.assert_not_called()
        np.testing.assert_array_equal(s.classes[[0, 8]], [1, 2])
        self.assertIs(pane.result["all_scores"], scores)
        self.assertEqual(pane.ax_matches.get_xlim(), (-2, 2))
        self.assertNotIn("membership changed", w.notes_status.text())
        self.assertEqual(w.listView.selectedIndexes()[0].row(), 2)
        np.testing.assert_array_equal(times, w.current_group().times)
        self.assertEqual([len(c.times) for c in w.current_group().clusters], [8, 8, 2])
        self.edit("add", [1], 4)
        self.edit("remove", [1, 8])
        self.assertEqual(s.classes[1], 1)
        self.assertEqual(s.classes[8], 2)
        w.close()
        self.window = w = self.Browser(project_root=self.root, records=self.records)
        w.open_selection()
        s = w.backend.sorting_manager.sorting
        self.assertEqual(s.classes[0], 1)
        self.assertTrue(w.current_group().clusters[-1].manual)
        np.testing.assert_array_equal(w.backend.sessions.manual.original, original)
        self.edit("remove", [0])
        np.testing.assert_array_equal(s.classes, original)
        self.assertEqual(len(s.groups), 3)
        w.undo_curation()
        self.assertEqual(s.classes[0], 1)
        self.assertEqual(len(s.groups), 3)

    def test_limits_and_moves(self):
        from spike_review.combinato_browser.manual import propose

        w = self.window
        g = w.current_group()
        sessions = w.backend.sessions
        for ids, op in [
            ([], "create"),
            ([0, 16], "create"),
            ([0, 0], "create"),
            ([0], "remove"),
            ([50], "create"),
        ]:
            with self.assertRaises(ValueError):
                propose(sessions, g, ids, op)
        self.edit("create", [0, 8])
        w.move(sessions.groupsById[2])
        w.groupComboBox.setCurrentText("2")
        self.edit("remove", [0, 8])
        self.assertEqual(len(g.times), 16)
        self.assertEqual(len(sessions.groupsById[2].times), 8)
        self.assertFalse(sessions.manual.manual)
        self.edit("create", [16])
        self.assertEqual(sessions.manual.manual, {5})
        for _ in range(4):
            w.undo_curation()
        self.assertFalse(sessions.manual.manual)
        self.assertEqual(len(g.times), 16)

    def test_failed_publish_retry_and_undo(self):
        from PyQt5.QtWidgets import QMessageBox
        import shutil
        import tables

        w = self.window
        path = Path(w.opened_sort) / "sort_cat.h5"
        s = w.backend.sorting_manager.sorting
        original = s.classes.copy()
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.object(QMessageBox, "critical") as errors,
            patch(
                "combinato.manager.manager_cat.os.replace",
                side_effect=OSError("disk error"),
            ),
        ):
            w.curation.edit_events("create", [0])
            self.assertTrue(w.backend.sessions.dirty)
            self.assertEqual(s.classes[0], 1)
            errors.assert_called_once()
            shutil.copyfile(path, self.root / "check.h5")
            with tables.open_file(str(self.root / "check.h5")) as saved:
                np.testing.assert_array_equal(saved.root.classes[:], original)
                self.assertNotIn("curation", saved.root)
        self.assertTrue(w.allow_switch())
        self.assertEqual(s.h5fid.root.classes[0], 1)
        w.undo_curation()
        np.testing.assert_array_equal(s.h5fid.root.classes[:], original)
        self.assertFalse(len(s.h5fid.root.curation.manual_clusters[:]))
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.object(QMessageBox, "critical"),
            patch(
                "spike_review.combinato_browser.manual.ManualState.stage",
                side_effect=OSError("write error"),
            ),
        ):
            w.curation.edit_events("create", [0])
            self.assertTrue(w.backend.sessions.dirty)
            self.assertEqual(s.classes[0], 1)
        w.undo_curation()
        self.assertFalse(w.backend.sessions.dirty)
        np.testing.assert_array_equal(s.h5fid.root.classes[:], original)

    def test_thumbnail_membership_and_categories(self):
        from types import SimpleNamespace

        w = self.window
        s = w.backend.sorting_manager.sorting
        s.matches[:] = np.arange(len(s.matches)) % 3
        s.h5fid.root.matches[:] = s.matches
        matches = s.matches.copy()
        source = SimpleNamespace(
            data=np.arange(40000, dtype=float),
            parts=(),
            sample_rate=32000,
            uv_per_count=0.01,
        )
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
            self.edit("create", [0, 1, 2, 8])
            self.wait_for_job(w.thumbnails.job, w.thumbnails.poll)
        self.assertEqual(set(w.thumbnails.paths), {4})
        for cid, path in w.thumbnails.paths.items():
            with np.load(path, allow_pickle=False) as payload:
                expected = matches[[0, 1, 2, 8]]
                np.testing.assert_array_equal(
                    np.sort(payload["shown_types"]), np.sort(expected)
                )
                self.assertEqual(payload["counts"].sum(), len(expected))
        self.assertTrue(all(not c.image.isNull() for c in w.current_group().clusters))
        np.testing.assert_array_equal(s.h5fid.root.matches[:], matches)
        w.undo_curation()
        self.assertFalse(w.thumbnails.paths)
        self.assertTrue(all(not c.image.isNull() for c in w.current_group().clusters))

    def test_saved_selection_tracks_manual_and_moved_original(self):
        from PyQt5.QtWidgets import QInputDialog

        w = self.window
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        pane.selected_events = np.array([0, 3])
        with patch.object(QInputDialog, "getText", return_value=("Selected", True)):
            pane._save_selection()
        self.edit("create", [0, 3])
        self.wait_for_job(w.thumbnails.job, w.thumbnails.poll)
        self.assertIn("RUN.json", w.thumbnail_status.text())
        with patch.object(
            QInputDialog, "getItem", side_effect=lambda *args: (args[3][0], True)
        ):
            pane._load_selection()
        np.testing.assert_array_equal(
            pane.payload["clusters"][pane.selected_events], [1, 1]
        )
        self.assertTrue(pane.edit_buttons["remove"].isEnabled())
        w.listView.setCurrentIndex(w.current_group().index(0))
        w.move(w.backend.sessions.groupsById[2])
        self.edit("remove", [0, 3])
        np.testing.assert_array_equal(pane.payload["groups"][[0, 3]], [2, 2])
        np.testing.assert_array_equal(pane.payload["clusters"][[0, 3]], [1, 1])
        self.assertEqual(len(w.backend.sessions.groupsById[2].times), 16)

    def test_transfer_between_manual_clusters_and_move_to_new_group(self):
        w = self.window
        self.edit("create", [0, 1])
        self.edit("create", [1, 9])
        self.edit("add", [0], 5)
        self.assertEqual(w.backend.sessions.manual.manual, {4, 5})
        w.split_selected()
        self.assertEqual(w.current_group().groupId, 3)
        self.assertEqual(len(w.current_group().times), 3)
        self.edit("remove", [0, 1, 9])
        self.assertFalse(w.current_group().clusters)
        self.assertEqual(len(w.backend.sessions.groupsById[1].times), 16)
        w.undo_curation()
        self.assertEqual(len(w.current_group().times), 3)
        self.assertIn(
            "Combinato clusters 1, 2", w.current_group().clusters[0].manual_tip
        )

    def test_overlapping_manual_group_survives_reopen(self):
        w = self.window
        s = w.backend.sorting_manager.sorting
        before = {
            key: s.h5fid.root._f_get_child(key)[:]
            for key in ("index", "classes", "matches", "groups", "types")
        }
        g = w.current_group()
        density = g.densitydata.copy()
        self.edit("create", [0, 1, 2])
        self.edit("create", [1, 2, 8])
        np.testing.assert_array_equal(g.densitydata, density)
        self.assertEqual(len(w.overlap.target()[2]), 16)
        red = [
            line
            for line in w.groupOverviewFigure.overTimeAx.lines
            if line.get_gid() == "manual-highlight"
        ]
        self.assertEqual(len(red), 1)
        np.testing.assert_array_equal(
            red[0].get_xdata(),
            (g.clusters[-1].times - w.groupOverviewFigure.startTime) / 60000,
        )
        from PyQt5.QtCore import QItemSelectionModel

        w.listView.selectionModel().select(g.index(2), QItemSelectionModel.Select)
        w.split_selected()
        self.assertEqual(len(w.current_group().times), 4)
        self.assertEqual(len(g.times), 16)
        for key, arr in before.items():
            np.testing.assert_array_equal(s.h5fid.root._f_get_child(key)[:], arr)
        w.close()
        self.window = w = self.Browser(project_root=self.root, records=self.records)
        self.assertIn((3, 1, 2, 4), w.catalog.groups_for(self.records[0]))
        w.open_selection()
        w.groupComboBox.setCurrentText("3")
        self.assertEqual(len(w.current_group().times), 4)
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        self.assertEqual(len(pane.payload["event_ids"]), 24)
        self.assertEqual(pane._in_group(w.current_group()).sum(), 4)
        self.edit("remove", [1], 4)
        self.assertEqual(len(w.current_group().times), 4)
        self.edit("remove", [1], 5)
        self.assertEqual(len(w.current_group().times), 3)
        w.undo_curation()
        self.assertEqual(len(w.current_group().times), 4)

    def test_legacy_exclusive_split_upgrades_on_save(self):
        import json
        import tables
        from spike_review.combinato_browser.manual import event_digest

        self.window.close()
        path = Path(self.records[0]["sortdir"]) / "sort_cat.h5"
        with tables.open_file(str(path), "r+") as file:
            node = file.create_group("/", "curation")
            node._v_attrs.version = 1
            original = file.root.classes[:]
            file.create_array(node, "original_classes", original)
            file.create_array(node, "manual_clusters", np.array([4]))
            source = {"event_digest": event_digest(file.root.index[:])}
            for name, obj in (("source", source), ("edit_history", [{"created": 4}])):
                file.create_array(
                    node, name, np.frombuffer(json.dumps(obj).encode(), dtype=np.uint8)
                )
            file.root.classes[0] = 4
            groups = np.vstack((file.root.groups[:], [4, 1]))
            file.remove_node("/groups")
            file.create_array("/", "groups", groups)
        self.window = w = self.Browser(project_root=self.root, records=self.records)
        w.open_selection()
        self.assertEqual([len(c.ids) for c in w.current_group().clusters], [8, 8, 1])
        self.edit("add", [1], 4)
        root = w.backend.sorting_manager.sorting.h5fid.root
        np.testing.assert_array_equal(root.classes[:], original)
        self.assertEqual(root.curation._v_attrs.version, 2)
        self.assertEqual(len(root.curation.members), 2)

    def test_equal_times_keep_distinct_detection_ids(self):
        w = self.window
        manager = w.backend.sorting_manager
        manager.times[manager.sign][1] = manager.times[manager.sign][0]
        self.edit("create", [0, 1])
        w.split_selected()
        self.assertEqual(len(w.overlap.target()[2]), 2)
        self.assertEqual(w.current_group().isidata.tolist(), [0])
        self.edit("create", [0, 1])
        self.assertEqual(len(w.current_group().times), 2)
        self.edit("remove", [0, 1], 5)
        self.assertEqual(len(w.current_group().times), 2)

    def test_subtract_only_overlap_from_selected_thumbnail(self):
        from PyQt5.QtWidgets import QMessageBox, QInputDialog
        w = self.window
        self.edit("create", [0, 1, 2])
        self.edit("create", [1, 3])
        pane = w.projection_pane
        w.tabWidget.setCurrentWidget(pane)
        self.wait_for_job(pane.job, pane._poll)
        group = w.current_group()
        w.listView.setCurrentIndex(group.index(2))
        button = pane.edit_buttons["remove"]
        pane.selected_events = np.array([3])
        pane._draw()
        self.assertFalse(button.isEnabled())
        pane.selected_events = np.array([1, 2, 3, 16])
        pane._draw()
        self.assertTrue(button.isEnabled())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as confirm, \
             patch.object(QInputDialog, "getItem") as choose:
            button.click()
            choose.assert_not_called()
            self.assertIn("ignored (2)", confirm.call_args.args[2])
        np.testing.assert_array_equal(group.clusters[2].ids, [0])
        np.testing.assert_array_equal(group.clusters[3].ids, [1, 3])
        self.assertEqual(w.backend.sessions.manual.history[-1]["event_ids"], [1, 2])
        w.undo_curation()
        np.testing.assert_array_equal(group.clusters[2].ids, [0, 1, 2])

    def test_redo_per_polarity_and_new_edit(self):
        w = self.window
        self.edit("create", [0, 1])
        self.edit("remove", [0], 4)
        w.undo_button.click()
        w.undo_button.click()
        self.assertFalse(w.undo_button.isEnabled())
        w.polarity_tabs.setCurrentIndex(1)
        self.assertFalse(w.redo_button.isEnabled())
        w.polarity_tabs.setCurrentIndex(0)
        w.redo_button.click()
        np.testing.assert_array_equal(w.current_group().clusters[-1].ids, [0, 1])
        w.redo_button.click()
        self.assertFalse(w.redo_button.isEnabled())
        np.testing.assert_array_equal(w.current_group().clusters[-1].ids, [1])
        root = w.backend.sorting_manager.sorting.h5fid.root
        np.testing.assert_array_equal(root.curation.members[:, 2], [1])
        w.undo_button.click()
        self.edit("add", [2], 4)
        self.assertFalse(w.redo_button.isEnabled())
