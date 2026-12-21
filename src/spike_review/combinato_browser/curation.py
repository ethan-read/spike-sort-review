"""Curation transactions, bounded per-sorting undo, and one save/refresh path."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from .manual import propose, apply_edit, record_edit, rebuild, overlays
import numpy as np
from PyQt5.QtWidgets import QMessageBox


@dataclass
class GroupSnapshot:
    model: object
    name: str
    group_id: int
    group_type: int
    clusters: tuple


@dataclass
class CurationSnapshot:
    groups: dict
    group_table: np.ndarray
    type_table: np.ndarray
    selected: str
    dirty: bool
    classes: np.ndarray
    manual: object

    @classmethod
    def capture(cls, sessions, selected):
        groups = {
            gid: GroupSnapshot(g, g.name, g.groupId, g.group_type, tuple(g.clusters))
            for gid, g in sessions.groupsById.items()
        }
        return cls(
            groups,
            sessions.group_table.copy(),
            sessions.type_table.copy(),
            selected,
            sessions.dirty,
            sessions.sorting_manager.sorting.classes,
            sessions.manual,
        )

    def restore(self, sessions, action=None):
        sorting = sessions.sorting_manager.sorting
        state = sessions.manual
        if action and state is not self.manual:
            entry = record_edit(action, restored_clusters=sorted(self.manual.manual))
            state = replace(self.manual, history=state.history + (entry,))
        elif not action:
            state = self.manual
        sessions.manual = state
        sorting.classes = self.classes
        restored = {}
        for gid, snapshot in self.groups.items():
            group = snapshot.model
            group.beginResetModel()
            try:
                group.name = snapshot.name
                group.groupId = snapshot.group_id
                group.group_type = snapshot.group_type
                group.clusters = list(snapshot.clusters)
                group.assignAxis = None
                rebuild(group)
            finally:
                group.endResetModel()
            restored[gid] = group
        sessions.groupsById = restored
        sessions.group_table = self.group_table.copy()
        sessions.type_table = self.type_table.copy()
        sessions.dirty = self.dirty
        sessions.updateGroupsByName()


class CurationController:
    def __init__(self, browser, undo_limit=30):
        self.browser = browser
        self.history = defaultdict(lambda: deque(maxlen=undo_limit))
        self.future = defaultdict(lambda: deque(maxlen=undo_limit))

    def update_buttons(self):
        if hasattr(self.browser, "reset_sort_button"):
            self.browser.reset_sort_button.setEnabled(self.browser.backend is not None)
        self.browser.undo_button.setEnabled(self.can_undo())
        self.browser.redo_button.setEnabled(bool(self.future.get(self.browser.opened_sort)))

    def can_undo(self):
        return bool(self.history.get(self.browser.opened_sort))

    def clear(self):
        self.history.clear()
        self.future.clear()
        self.update_buttons()

    def save(self):
        b = self.browser
        b.notes.update_status()
        if b.backend is None or not b.backend.sessions.dirty:
            return True
        try:
            sessions = b.backend.sessions
            if sessions.manual.history:
                sessions.manual.save(sessions)
            else:
                sessions.save()
        except Exception as exc:
            QMessageBox.critical(b, "Automatic save needs attention",
                                 f"{exc}\nYour edit is still in memory. Retry saving or undo the edit.")
            return False
        b.backend.sessions.dirty = False
        if b.tabWidget.currentWidget() is b.wire_panel:
            b.overlap.refresh()
        return True

    def _refresh(self, selected):
        b = self.browser
        b.allGroupsFigureDirty = True
        b.thumbnails.invalidate()
        b.updateGroupsList(selected)
        self.update_buttons()

    def _apply(self, mutation):
        """One user action creates one snapshot, one refresh and one save attempt.

        Mutation functions may return a group name to select after the edit.
        An edit failure restores the in-memory state before reporting the error.
        A save failure retains the completed edit and its undo snapshot for retry.
        """
        b = self.browser
        if b.backend is None:
            return False
        sessions = b.backend.sessions
        before = CurationSnapshot.capture(sessions, b.groupComboBox.currentText())
        try:
            old_locations = {cid: gid for cid, (gid, _) in overlays(sessions).items()}
            selected = mutation() or before.selected
            moved = {cid: gid for cid, (gid, _) in overlays(sessions).items()
                     if cid in old_locations and old_locations[cid] != gid}
            if moved:
                sessions.manual = replace(sessions.manual, history=sessions.manual.history +
                                          (record_edit("move", destinations=moved),))
        except Exception as exc:
            b._set_cluster_model(None)
            before.restore(sessions)
            self._refresh(before.selected)
            QMessageBox.critical(b, "Curation failed", str(exc))
            return False
        self.future.pop(b.opened_sort, None)
        self.history[b.opened_sort].append(before)
        sessions.dirty = True
        self._refresh(selected)
        self.save()
        return True

    def selected_manual_cluster(self):
        view = self.browser.listView
        group = self.browser.current_group()
        if group is None or view.model() is not group:
            return None
        selected = view.selectedIndexes()
        if len(selected) != 1 or not 0 <= selected[0].row() < len(group.clusters):
            return None
        cluster = group.clusters[selected[0].row()]
        return cluster if cluster.manual else None

    def delete_selected_cluster(self):
        cluster = self.selected_manual_cluster()
        if cluster is not None:
            self.edit_events("remove", cluster.ids.copy(), int(cluster.name), deleting=True)

    def edit_events(self, action, ids, target=None, *, deleting=False):
        b = self.browser
        group = b.current_group()
        if group is None:
            return
        sessions = b.backend.sessions
        try:
            edit = propose(sessions, group, ids, action, target)
        except (ValueError, OverflowError, OSError) as exc:
            QMessageBox.warning(b, "Cannot edit selection", str(exc))
            return
        title = {"create": "Create manual cluster", "add": "Add to manual cluster",
                 "remove": "Remove from manual cluster"}[action]
        summary = edit.summary
        if deleting:
            title = "Delete manual cluster"
            summary = (f"Delete manual cluster {target} ({len(ids):,} events) from group {group.name}?\n"
                       "Original assignments and other manual clusters will stay unchanged.")
        if QMessageBox.question(b, title, summary, QMessageBox.Yes | QMessageBox.Cancel,
                                QMessageBox.Cancel) != QMessageBox.Yes:
            return
        if not self._apply(lambda: apply_edit(sessions, edit)):
            return
        if len(edit.ids):
            row = next(i for i, c in enumerate(group.clusters) if c.name == edit.target)
            b.listView.setCurrentIndex(group.index(row))
            b.listView.scrollTo(group.index(row))

    def reset_sort(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QRadioButton, QVBoxLayout
        from .decision_reset import reset_reviews

        b = self.browser
        if b.backend is None:
            return
        name, current, available = b.navigation.reset_scope()
        dialog = QDialog(b)
        dialog.setWindowTitle("Reset sorting decisions")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Which sorting decisions should be reset?"))
        here = QRadioButton(f"Current session · {name}")
        all_reviews = QRadioButton("Everything available · all subjects and recordings")
        here.setChecked(True)
        layout.addWidget(here)
        layout.addWidget(all_reviews)
        details = QLabel()
        details.setWordWrap(True)
        details.setMinimumWidth(400)
        layout.addWidget(details)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        confirm = buttons.addButton("Reset decisions", QDialogButtonBox.DestructiveRole)
        confirm.setAutoDefault(False)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.rejected.connect(dialog.reject)
        confirm.clicked.connect(dialog.accept)
        layout.addWidget(buttons)

        def describe():
            rows = available if all_reviews.isChecked() else current
            count = len({r["run_key"] for r in rows})
            details.setText(
                f"Includes {count} channel sorts across all segments, preprocessing methods, "
                "sorting versions and polarities in this selection.\n\n"
                "• Keep automatic artifacts as Artifact and leave Unassigned separate.\n"
                "• Set all other groups to Multi-unit and all confidence ratings to Low.\n"
                "• Keep note text, group membership and individual event edits.\n\n"
                "Changes are saved immediately. A local backup is created before changes. "
                "This clears the current undo and redo history."
            )
            confirm.setEnabled(bool(rows))
            confirm.setText("Reset everything" if all_reviews.isChecked() else "Reset session")
        all_reviews.toggled.connect(describe)
        describe()
        if dialog.exec_() != QDialog.Accepted or not b.allow_switch():
            return
        selected = available if all_reviews.isChecked() else current
        live = {r["sortdir"]: backend.sessions for backend, r in b.backends.values()}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            targets = b.navigation.reset_targets(selected)
            backup = reset_reviews(targets, b.notes.store, b.project_root, live)
        except Exception as exc:
            QMessageBox.critical(b, "Could not reset sorting decisions", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.clear()
        b.catalog._summaries.clear()
        b.navigation.summary_rows = []
        b.navigation.summary_scope = None
        b.navigation.summary_position = None
        b.notes.key = None
        self._refresh(b.groupComboBox.currentText())
        message = f"Sorting decisions reset. Backup saved in {backup}" if backup else "Sorting decisions already at defaults."
        b.statusBar().showMessage(message, 15000)

    def set_type(self, group_type):
        b = self.browser
        if b.backend is None:
            return
        group = b.backend.sessions.groupsByName.get(b.groupComboBox.currentText())
        if group is not None and group.group_type != group_type:
            self._apply(lambda: setattr(group, "group_type", group_type))

    @staticmethod
    def _move_clusters(source, destination, rows):
        selected = [source.clusters[row] for row in rows]
        source.beginResetModel()
        destination.beginResetModel()
        try:
            for row in reversed(rows):
                source.clusters.pop(row)
            destination.clusters.extend(selected)
            rebuild(source)
            rebuild(destination)
        finally:
            destination.endResetModel()
            source.endResetModel()

    def move(self, destination, view=None):
        b = self.browser
        view = b.listView if view is None else view
        source = view.model()
        rows = sorted({index.row() for index in view.selectedIndexes()})
        if b.backend is None or source is None or source is destination or not rows:
            return
        self._apply(lambda: self._move_clusters(source, destination, rows))

    def move_selected(self):
        b = self.browser
        if b.backend is not None:
            target = b.backend.sessions.groupsByName.get(b.destination_box.currentText())
            if target is not None:
                self.move(target)

    def split(self):
        b = self.browser
        if b.backend is None or not b.listView.selectedIndexes():
            return
        source = b.listView.model()
        rows = sorted({index.row() for index in b.listView.selectedIndexes()})
        sessions = b.backend.sessions

        def mutation():
            prior_ids = set(sessions.groupsById)
            sessions.newGroup()
            (target_id,) = set(sessions.groupsById) - prior_ids
            target = sessions.groupsById[target_id]
            self._move_clusters(source, target, rows)
            return target.name

        self._apply(mutation)

    def merge(self, source, target, mode="by-name", finalize=True):
        b = self.browser
        if b.backend is None or mode not in ("by-name", "by-id"):
            return
        groups = (
            b.backend.sessions.groupsByName if mode == "by-name" else b.backend.sessions.groupsById
        )
        if (
            source == target
            or source not in groups
            or target not in groups
            or not groups[source].clusters
        ):
            return
        source, target = groups[source], groups[target]
        self._apply(lambda: self._move_clusters(source, target, list(range(len(source.clusters)))))

    def new_group(self):
        if self.browser.backend is not None:
            self._apply(self.browser.backend.sessions.newGroup)

    def tidy(self):
        b = self.browser
        if b.backend is None:
            return
        sessions = b.backend.sessions

        def mutation():
            sessions.reorganize_groups()
            sessions.type_table = np.asarray(
                [(gid, g.group_type) for gid, g in sorted(sessions.groupsById.items())],
                dtype=sessions.type_table.dtype,
            )

        self._apply(mutation)

    def undo(self):
        self._restore_change(self.history, self.future, "undo")

    def redo(self):
        self._restore_change(self.future, self.history, "redo")

    def _restore_change(self, source, destination, action):
        b = self.browser
        key = b.opened_sort
        if b.backend is None or not source.get(key):
            return
        sessions = b.backend.sessions
        current = CurationSnapshot.capture(sessions, b.groupComboBox.currentText())
        snapshot = source[key][-1]
        b._set_cluster_model(None)
        try:
            snapshot.restore(sessions, action=action)
        except Exception as exc:
            current.restore(sessions)
            self._refresh(current.selected)
            QMessageBox.critical(b, "Could not restore change", str(exc))
            return
        source[key].pop()
        destination[key].append(current)
        sessions.dirty = True
        self._refresh(snapshot.selected)
        self.save()
