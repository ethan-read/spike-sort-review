"""Application adapter: upstream hooks, sorting lifecycle and feature coordination."""

from pathlib import Path
from types import SimpleNamespace
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import QEvent, Qt, QSignalBlocker, QItemSelectionModel, pyqtSlot
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QDialog,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
)
from combinato import TYPE_MU
from combinato.guisort.backend import Backend
from combinato.guisort.sorter import SpikeSorter
from .catalog import SortingCatalog
from .session import LoadedRun
from .manual import initialize
from .curation import CurationController
from .navigation import NavigationController
from .notes import NotesController
from .overlap import OverlapController
from .thumbnails import ThumbnailController
from .timeline import GROUP_BLUE, TimelineController, style_group_lines
from .widgets import build_browser_ui
from .runtime import PROJECT_ROOT


class SessionBrowser(SpikeSorter):
    # Trusted launchers can customize legacy folder discovery and navigation.
    catalog_class = SortingCatalog
    navigation_class = NavigationController

    def __init__(self, *, project_root=PROJECT_ROOT, records=None, backend_factory=Backend, inventory=None):
        if inventory is not None:
            self.inventory = inventory
        self.project_root = Path(project_root)
        self.backend_factory = backend_factory
        self.summary_target = None
        self._syncing_type = False
        self._opening_sort = False
        self.caps = {}
        self.session = LoadedRun()
        self._closed = False
        self.curation = CurationController(self)
        self.catalog = self.catalog_class(self.project_root, records)
        self.navigation = self.navigation_class(self, self.catalog)
        self.notes = NotesController(self)
        self.overlap = OverlapController(self)
        self.thumbnails = ThumbnailController(self)
        self.timeline = TimelineController(self)
        super().__init__(parent=None, arg=[])
        build_browser_ui(self)
        self.sort_features = (self.thumbnails, self.timeline, self.overlap, self.wire_panel, self.individual_events, self.place_fields)
        self.navigation.fill_sessions()
        self.navigation.update_navigation_buttons()
        message = (
            "Choose a subject, recording, segment, preprocessing version and channel, then click Open."
            if self.navigation.records
            else "No review sortings found in the configured output folders."
        )
        self.folderLabel.setText(message)

    def eventFilter(self, watched, event):
        if (hasattr(self, "projection_pane") and watched is self.listView.viewport()
                and self.tabWidget.currentWidget() is self.projection_pane):
            if event.type() == QEvent.MouseButtonRelease and getattr(self, "_thumbnail_toggle_release", False):
                self._thumbnail_toggle_release = False
                return True
            if (event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton
                    and event.modifiers() == Qt.NoModifier):
                self._thumbnail_toggle_release = False
                index = self.listView.indexAt(event.pos())
                selection = self.listView.selectionModel()
                if index.isValid() and selection is not None and selection.isSelected(index):
                    selection.select(index, QItemSelectionModel.Deselect)
                    self._thumbnail_toggle_release = True
                    return True
        if (event.type() in (QEvent.ShortcutOverride, QEvent.KeyPress)
                and event.key() in (Qt.Key_Left, Qt.Key_Right)
                and event.modifiers() == Qt.NoModifier
                and hasattr(self, "individual_events")
                and self.tabWidget.currentWidget() is self.individual_events
                and self.isActiveWindow()
                and QApplication.activePopupWidget() is None
                and QApplication.activeModalWidget() is None
                and not isinstance(QApplication.focusWidget(), (QPlainTextEdit, QTextEdit, QLineEdit))):
            event.accept()
            if event.type() == QEvent.KeyPress:
                self.individual_events.number.stepBy(1 if event.key() == Qt.Key_Right else -1)
            return True
        # Qt maps ControlModifier to Command and AltModifier to Option on macOS.
        if (event.type() in (QEvent.ShortcutOverride, QEvent.KeyPress)
                and event.key() in (Qt.Key_A, Qt.Key_Left, Qt.Key_Right)
                and event.modifiers() == (Qt.ControlModifier | Qt.AltModifier)
                and self.isActiveWindow() and self.backend is not None
                and QApplication.activePopupWidget() is None
                and QApplication.activeModalWidget() is None):
            event.accept()
            if event.type() == QEvent.KeyPress and not event.isAutoRepeat():
                if event.key() == Qt.Key_A:
                    self.mark_group_artifact()
                elif event.key() == Qt.Key_Left:
                    self.previous_group.click()
                else:
                    self.next_group.click()
            return True
        if (
            event.type() == QEvent.KeyPress
            and event.key() in (Qt.Key_Up, Qt.Key_Down)
            and event.modifiers() == Qt.NoModifier
            and self.isActiveWindow()
            and QApplication.activePopupWidget() is None
            and self.backend is not None
        ):
            focus = QApplication.focusWidget()
            if not isinstance(
                focus,
                (
                    QComboBox,
                    QAbstractSpinBox,
                    QLineEdit,
                    QDialog,
                    QAbstractItemView,
                    QHeaderView,
                    QPlainTextEdit,
                    QTextEdit,
                ),
            ):
                step = -1 if event.key() == Qt.Key_Up else 1
                index = self.groupComboBox.currentIndex() + step
                if 0 <= index < self.groupComboBox.count():
                    self.groupComboBox.setCurrentIndex(index)
                return True
        return super().eventFilter(watched, event)

    def mark_group_artifact(self):
        if self.backend is not None and self.groupComboBox.currentIndex() >= 0:
            self.artifactRadioButton.click()

    def setRadioButtons(self, index):
        self._syncing_type = True
        try:
            super().setRadioButtons(index)
        finally:
            self._syncing_type = False

    @property
    def backend(self):
        return self.session.backend

    @backend.setter
    def backend(self, value):
        # Upstream construction sets None. Later backend changes must also
        # update the active record, through LoadedRun.activate().
        if value is not None:
            raise RuntimeError("Activate a sorting through the browser session")
        self.session.active = None

    @property
    def backends(self):
        return self.session.entries

    @property
    def opened_sort(self):
        return self.session.sortdir

    @property
    def opened_run(self):
        return self.session.key

    def current_group(self):
        if self.backend is None:
            return None
        return self.backend.sessions.groupsByName.get(self.groupComboBox.currentText())

    def save_type(self, new_type):
        if not self._syncing_type:
            self.curation.set_type(new_type)

    def actionOpen_triggered(self, checked=False, filename=None):
        # File → Open uses the same selector, avoiding the old folder picker.
        self.open_selection()

    def open_job(self, job_to_open):
        # Also guard programmatic entry, not just the disabled menu actions.
        raise RuntimeError("Job-list loading is disabled; use the session browser selectors.")

    def actionOpenJobs_triggered(self):
        """Job lists are unavailable in the session browser."""

    def actionNextJob_triggered(self):
        """Navigate with the browser selectors instead of legacy job state."""

    def actionGotoJob_triggered(self):
        """Navigate with the browser selectors instead of legacy job state."""

    @pyqtSlot(bool)
    def on_actionMakeArtifact_triggered(self, checked=False):
        if self.backend is None or not self.listView.selectedIndexes():
            return
        artifacts = self.backend.sessions.groupsByName["Artifacts"]
        if self.listView.model() is artifacts:
            return
        self.move(artifacts)

    def _set_cluster_model(self, model):
        view = self.listView
        if view.model() is model:
            return
        self.delete_cluster_button.setEnabled(False)
        previous = view.selectionModel()
        if previous is not None and view.model() is not None:
            previous.selectionChanged.disconnect(self.on_actionMarkCluster_triggered)
            previous.selectionChanged.disconnect(self._pca_cluster_selection_changed)
            previous.selectionChanged.disconnect(self._update_delete_cluster)
            view.model().modelReset.disconnect(self._update_delete_cluster)
        view.setModel(model)
        if previous is not None and previous is not view.selectionModel():
            # QListView leaves the previous selection model alive.
            previous.deleteLater()
        if model is not None:
            # currentChanged fires before Qt updates selectedIndexes() on the
            # first click. The upstream handler reads selectedIndexes(), so it
            # must run after the selection itself has changed.
            view.selectionModel().selectionChanged.connect(self.on_actionMarkCluster_triggered)
            view.selectionModel().selectionChanged.connect(self._pca_cluster_selection_changed)

            view.selectionModel().selectionChanged.connect(self._update_delete_cluster)
            model.modelReset.connect(self._update_delete_cluster)

    def _update_delete_cluster(self, *_):
        self.delete_cluster_button.setEnabled(self.curation.selected_manual_cluster() is not None)

    def _pca_cluster_selection_changed(self, *_args):
        if (hasattr(self, "projection_pane") and
                self.tabWidget.currentWidget() is self.projection_pane):
            self.projection_pane.cluster_selection_changed()

    def updateListView(self, index):
        if index < 0 or self.backend is None:
            return
        name = self.groupComboBox.currentText()
        self._set_cluster_model(self.backend.sessions.groupsByName[name])
        self.setRadioButtons(name)
        self.notes.load()
        # Do not walk peer manifests or build Matplotlib plots for a hidden tab.
        if self.tabWidget.currentWidget() is not self.wire_panel:
            if self.overlap.key is not None:
                self.overlap.reset()
            if self.wire_panel.key is not None:
                self.wire_panel.reset()
        if self.caps.get("events",True):
            self.individual_events.refresh_context()
        self.navigation.update_navigation_buttons()
        self.updateActiveTab()

    def navigation_target(self, gid):
        groups = self.backend.sessions.groupsById
        if groups and gid in ("first", "last"):
            gid = min(groups) if gid == "first" else max(groups)
        return groups.get(gid)

    def updateGroupsList(self, oldtext=None):
        if self._opening_sort and self.summary_target and self.summary_target[0] == self.opened_sort:
            target = self.navigation_target(self.summary_target[1])
            if target is not None:
                oldtext = target.name
        if self._opening_sort and oldtext is None:
            for _, group in sorted(self.backend.sessions.groupsById.items()):
                if group.group_type == TYPE_MU and group.clusters:
                    oldtext = group.name
                    break
        with QSignalBlocker(self.groupComboBox):
            super().updateGroupsList(oldtext)
        self.updateListView(self.groupComboBox.currentIndex())
        if hasattr(self, "destination_box"):
            previous = self.destination_box.currentText()
            self.destination_box.clear()
            self.destination_box.addItems(
                [self.groupComboBox.itemText(i) for i in range(self.groupComboBox.count())]
            )
            index = self.destination_box.findText(previous)
            if index >= 0:
                self.destination_box.setCurrentIndex(index)

    def _clear_group_plots(self):
        overview = self.groupOverviewFigure
        # Upstream deletePlots uses an unconsumed map in Python 3.
        for artists in (
            overview.meanAx.lines,
            overview.isiAx.patches,
            overview.overTimeAx.lines,
            overview.meanDensAx.images,
            overview.cumSpikeAx.lines,
            overview.meanDensLogAx.images,
            overview.maxDistrAx.patches,
            overview.maxDistrAx.lines,
        ):
            for artist in tuple(artists):
                artist.remove()
        overview.additionalIsiPatches = []

    def on_actionMarkCluster_triggered(self, *_):
        if self.tabWidget.currentWidget() is not self.oneGroupTab:
            return
        group = self.listView.model()
        figure = self.groupOverviewFigure
        for artist in tuple(figure.overTimeAx.lines):
            if artist.get_gid() == "manual-highlight":
                artist.remove()
        if group is None or not self.listView.selectedIndexes():
            figure.draw_idle()
            return
        cluster = group.clusters[self.listView.selectedIndexes()[0].row()]
        if not cluster.manual:
            super().on_actionMarkCluster_triggered()
            style_group_lines(figure)
            figure.draw_idle()
            return
        for patch in tuple(figure.additionalIsiPatches):
            if patch.axes is not None:
                patch.remove()
        figure.additionalIsiPatches = []
        for line in (*figure.meanAx.lines, *figure.overTimeAx.lines[:len(group.plot_clusters)]):
            line.set_color(GROUP_BLUE)
        values = cluster.spikes.max(1) if figure.sign == "pos" else cluster.spikes.min(1)
        figure.overTimeAx.plot((cluster.times - figure.startTime) / 60000, values,
                               "r.", markersize=6, zorder=100, gid="manual-highlight",
                               scalex=False, scaley=False)
        figure.draw_idle()

    def updateGroupInfo(self):
        if self.tabWidget.currentWidget() is self.oneGroupTab:
            self._clear_group_plots()

            name = self.groupComboBox.currentText()
            if self.backend is None or not name:
                self.phase_panel.clear()
                return
            group = self.backend.sessions.groupsByName[name]
            overview = self.groupOverviewFigure
            # Combinato draws synchronously before we replace its cumulative
            # plot with the ACG. Coalesce that paint with the final draw_idle.
            original_draw = overview.draw
            overview.draw = overview.draw_idle
            try:
                overview.updateInfo(SimpleNamespace(
                    clusters=getattr(group, "plot_clusters", group.clusters),
                    times=group.times, isidata=group.isidata,
                    meandata=group.meandata, densitydata=group.densitydata,
                ))
            finally:
                overview.draw = original_draw
            if overview.thresholds is not None and overview.overTimeAx.lines:
                threshold_line = overview.overTimeAx.lines[-1]
                threshold_line.set_linewidth(1.4)
                threshold_line.set_linestyle(":")
            style_group_lines(overview)
            for axes in (overview.isiAx, overview.maxDistrAx):
                for patch in axes.patches:
                    patch.set_color(GROUP_BLUE)
            self.timeline.draw_autocorrelogram(group)
            self.groupOverviewFigure.overTimeAx.set_title(
                f"{len(group.times):,} events", loc="right", fontsize=10
            )
            self.timeline.draw_mask()
            self.timeline.draw_rate()
            self.phase_panel.show_group(self.project_root, self.session.record, group)
            if self.listView.selectedIndexes():
                self.on_actionMarkCluster_triggered()
            self.groupOverviewFigure.draw_idle()

    def _reset_sort_views(self):
        self.phase_panel.clear()
        self._set_cluster_model(None)
        self._clear_group_plots()
        all_groups = self.allGroupsFigure
        if getattr(all_groups, "session", None) is not None:
            for group in all_groups.session.groupsById.values():
                group.assignAxis = None
        all_groups.session = None
        all_groups.fig.clear()
        all_groups.texts.clear()
        all_groups.spikecounts.clear()
        if self.groupsComparisonFigure.fig.axes:
            self.groupsComparisonFigure.fig.clear()
            self.groupsComparisonFigure.draw_idle()
        if self.projection_pane.signature is not None:
            self.projection_pane.reset(
                redraw=self.tabWidget.currentWidget() is self.projection_pane
            )

    def updateActiveTab(self):
        if self._opening_sort or self.backend is None:
            return
        super().updateActiveTab()
        if self.tabWidget.currentWidget() is self.wire_panel:
            if self.caps.get("overlap",True):
                self.overlap.refresh()
            else:
                self.overlap_button.setEnabled(False)
                self.overlap_button.setToolTip("Needs another channel with matching clock and events.")
            if self.caps.get("stack",True):
                self.wire_panel.refresh_context()
            else:
                self.wire_panel.button.setEnabled(False)
                self.wire_panel.status.setText("Wire means need compatible verified traces and shared timing.")
        if self.tabWidget.currentWidget() is self.recording_info:
            self.recording_info.show_record(self.session.record)
        if self.tabWidget.currentWidget() is self.individual_events:
            if self.caps.get("events",True):
                self.individual_events.request()
        self.thumbnails.request()
        if self.tabWidget.currentWidget() is self.projection_pane:
            self.projection_pane.ensure_current()
        else:
            self.projection_pane.timer.stop()
        if self.tabWidget.currentWidget() is self.place_fields:
            self.place_fields.ensure_current()

    def _autosave(self):
        return self.curation.save()

    def allow_switch(self):
        return self.notes.save() and self.curation.save()

    # These methods are the extension points invoked by the upstream GUI.
    # All mutations, including context-menu and plot-click moves, share the
    # curation controller's transaction and refresh path.
    def undo_curation(self):
        self.curation.undo()

    def move(self, dst, src=None):
        self.curation.move(dst, src)

    def move_selected_to_group(self):
        self.curation.move_selected()

    def split_selected(self):
        self.curation.split()

    def merge_groups(self, src, tgt, mode="by-name", finalize=True):
        self.curation.merge(src, tgt, mode, finalize)

    def actionNewGroup_triggered(self):
        self.curation.new_group()

    def actionTidyGroups_triggered(self):
        self.curation.tidy()

    def actionSave_triggered(self):
        self.curation.save()

    def _leave_sort(self):
        self.recording_info.reset()
        self._reset_sort_views()
        for feature in self.sort_features:
            feature.reset()

    def open_selection(self):
        if hasattr(self, "inventory"):
            if self.inventory.job.busy:
                return
            choice = next((r for r in self.navigation.selected_records()
                           if r["channel"] == self.channel_box.currentData()), None)
            if choice is None:
                return
            if not any(r["run_key"] == choice["run_key"] for r in self.catalog.records):
                return self.inventory.prepare(choice["run_key"])
        records = [
            r
            for r in self.navigation.version_records()
            if r["channel"] == self.channel_box.currentData()
        ]
        if not records:
            QMessageBox.warning(self, "No sorting selected", "Choose an available review sorting.")
            return
        if records[0]["run_key"] == self.opened_run or not self.allow_switch():
            return
        try:
            prepared = LoadedRun.open(records, self.backend_factory)
            try:
                for backend, record in prepared.entries.values():
                    initialize(backend, record)
                    # Upstream eagerly loads legacy PNGs. The custom delegate
                    # only displays the verified, group-scaled NPZ thumbnails.
                    for group in backend.sessions.groupsById.values():
                        for cluster in group.clusters:
                            cluster.image = QPixmap()
            except Exception:
                prepared.close()
                raise
        except Exception as exc:
            QMessageBox.critical(self, "Could not open sorting", str(exc))
            return
        self._leave_sort()
        previous = self.session
        self.session = prepared
        previous.close()
        self.curation.clear()
        with QSignalBlocker(self.polarity_tabs):
            while self.polarity_tabs.count():
                self.polarity_tabs.removeTab(0)
            for name in ("Positive", "Negative"):
                if name in prepared.entries:
                    self.polarity_tabs.addTab(name)
            initial = 0
            if self.summary_target:
                for index in range(self.polarity_tabs.count()):
                    name = self.polarity_tabs.tabText(index)
                    if prepared.entries[name][1]["sortdir"] == self.summary_target[0]:
                        initial = index
                        break
            self.polarity_tabs.setCurrentIndex(initial)
        self.activate_polarity(initial)

    def activate_polarity(self, index):
        if index < 0 or not self.backends:
            return
        name = self.polarity_tabs.tabText(index)
        if self.session.active == name:
            return
        if not self.allow_switch():
            with QSignalBlocker(self.polarity_tabs):
                for i in range(self.polarity_tabs.count()):
                    if self.polarity_tabs.tabText(i) == self.session.active:
                        self.polarity_tabs.setCurrentIndex(i)
            return
        self._leave_sort()
        record = self.session.activate(name)
        if hasattr(self, "inventory"):
            self.inventory.remember()
        for feature in self.sort_features:
            feature.bind(record)
        if record.get("portable"):
            from ..datasets import capabilities
            self.caps = capabilities(record, self.navigation.records)
            with QSignalBlocker(self.tabWidget):
                for widget, enabled, reason in (
                    (self.individual_events,self.caps["events"],self.caps["reason"]),
                    (self.wire_panel,self.caps["stack"] or self.caps["overlap"],
                     "Needs another channel with matching packet clock."),
                    (self.place_fields,self.caps["behavior"],
                     "Needs movement data from the same time as this recording.")):
                    index=self.tabWidget.indexOf(widget)
                    if not enabled and self.tabWidget.currentWidget() is widget:
                        self.tabWidget.setCurrentWidget(self.oneGroupTab)
                    self.tabWidget.setTabEnabled(index,enabled)
                    self.tabWidget.setTabToolTip(index,"" if enabled else reason)
            self.overlap_button.setEnabled(self.caps["overlap"])
            self.wire_panel.button.setEnabled(self.caps["stack"])
        self.curation.update_buttons()
        self.status_string = record.get("display_run") or (
            f"{record['subject']} · {record['session']} · {record['channel']} · "
            f"{record['run']} · {name}"
        )
        if self.caps:
            self.status_string += " · " + self.caps["reason"]
        self.folderLabel.setText(self.status_string)
        self._opening_sort = True
        try:
            self.update_after_open()
        finally:
            self._opening_sort = False
        self.updateActiveTab()

    def closeEvent(self, event):
        if self._closed:
            event.accept()
            return
        if not self.allow_switch():
            event.ignore()
            return
        self._closed = True
        if hasattr(self, "inventory"):
            self.inventory.stop()
        self._reset_sort_views()
        self.phase_panel.job.close()
        self.notes.close()
        for feature in self.sort_features:
            feature.close()
        self.recording_info.reset()
        self.recording_info.job.close()
        self.projection_pane.close_worker()
        self.curation.clear()
        self.session.close()
        QApplication.instance().removeEventFilter(self)
        event.accept()
