"""Discover data in the background and open it in the single review window."""

import sys
from pathlib import Path

from PyQt5.QtCore import QSettings, Qt, QTimer
from PyQt5.QtWidgets import QApplication

from . import datasets, sorting
from .combinato_browser.runtime import PROJECT_ROOT, data_folder, prepare_environment
from .combinato_browser.tasks import BackgroundJob


class Inventory:
    """Keep lightweight dropdown choices separate from the verified, active run."""

    def __init__(self, folder=None, workspace=PROJECT_ROOT, *, voltage=True):
        from .combinato_browser.window import SessionBrowser

        self.workspace = Path(workspace)
        self.settings = QSettings(
            str(self.workspace / "preferences.ini"), QSettings.IniFormat
        )
        self.folder = Path(folder or data_folder(self.workspace)).expanduser().resolve()
        self.records = []
        self.cache = {}
        self.job = BackgroundJob("recordings")
        self.browser = SessionBrowser(
            project_root=self.workspace, records=[], inventory=self
        )
        self.info = self.browser.folderLabel
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        self.timer = QTimer(self.browser)
        self.timer.timeout.connect(self.poll)
        self.reload(voltage=voltage)

    def close(self):
        return self.browser.close()

    def stop(self):
        self.timer.stop()
        self.job.close()

    def _busy(self, message):
        b = self.browser
        b.review_toolbar.setEnabled(False)
        b.centralWidget().setEnabled(False)
        self.info.setText(message)
        self.timer.start(60)

    def _ready(self):
        self.timer.stop()
        b = self.browser
        b.review_toolbar.setEnabled(True)
        b.centralWidget().setEnabled(b.backend is not None)
        b.open_button.setEnabled(bool(self.records))
        b.actionOpen.setEnabled(bool(self.records))

    def reload(self, *, voltage=True):
        b = self.browser
        if self.job.busy or not b.allow_switch():
            return
        self.restore = None
        if b.current_group() is not None:
            self.restore = (b.opened_sort, b.current_group().groupId)
        self.voltage = voltage
        if not self.folder.is_dir():
            self.info.setText(
                f"Place the extracted core folder in {self.folder} and click Refresh."
            )
            self._ready()
            return
        self._busy("Finding recordings…")
        self.job.submit(
            sorting.inventory,
            self.folder,
            self.workspace,
            self.cache,
            key="scan",
            cancellable=True,
        )

    def prepare(self, run_key):
        if self.job.busy or not self.browser.allow_switch():
            return
        row = next(r for r in self.records if r["run_key"] == run_key)
        self.selected = run_key
        self._busy(
            f"Opening {row['session']} · {row['run']} and checking available data…"
        )
        self.job.submit(
            datasets.open_run,
            self.records,
            run_key,
            self.cache,
            self.voltage,
            key="open",
            cancellable=True,
        )

    def remember(self):
        record = self.browser.session.record
        if record:
            self.settings.setValue("run_key", record["run_key"])
            self.settings.setValue("polarity", record["polarity"])

    def _scan_complete(self, rows, errors):
        b = self.browser
        if not rows:
            self.info.setText(
                f"No usable sorting in {self.folder}. Add the extracted core folder and click Refresh."
                + (f"  {errors[0]}" if errors else "")
            )
            self._ready()
            return
        self.records = rows
        self.settings.setValue("folder", str(self.folder))
        self.settings.sync()
        self.info.setToolTip(str(self.folder) + "\n" + "\n".join(errors[:3]))
        if errors:
            b.statusBar().showMessage(
                f"Some files could not be opened. {errors[0]}", 15000
            )
        prior = b.opened_run or self.settings.value("run_key")
        self.first_open = not any(r["run_key"] == prior for r in rows)
        target = min(
            rows,
            key=lambda r: (
                r["run_key"] != prior,
                "sorting_name" in r,
                r["subject"].casefold(),
                r["session"],
                r.get("method_id") != "lrr",
                r["run"],
                r["channel"].casefold(),
            ),
        )
        b.navigation.select_record(target)
        self.prepare(target["run_key"])

    def _open_complete(self, rows):
        b = self.browser
        target = next(r for r in rows if r["run_key"] == self.selected)
        previous = b.catalog.records
        b.catalog.records = rows
        b.catalog._summaries.clear()
        if self.first_open:
            # Begin on a populated candidate when one is available in this run.
            for row in sorted(rows, key=lambda r: r["channel"].casefold()):
                if "sorting_name" in row:
                    continue
                candidate = next(
                    (
                        gid
                        for gid, typ, _, n in b.catalog.groups_for(row)
                        if gid > 0 and typ in (1, 2) and n
                    ),
                    None,
                )
                if candidate is not None:
                    target = row
                    self.restore = (row["sortdir"], candidate)
                    break
        elif self.restore is None and self.settings.value("run_key") == self.selected:
            for row in rows:
                if row["run_key"] == self.selected and row[
                    "polarity"
                ] == self.settings.value("polarity"):
                    self.restore = (row["sortdir"], None)
                    break
        self.first_open = False
        b.navigation.select_record(target)
        b.summary_target = self.restore
        self.restore = None
        try:
            if target["run_key"] == b.opened_run:
                # Refresh attachments without acquiring a second lock on our own review.
                for row in rows:
                    if row["run_key"] == b.opened_run:
                        backend, old = b.backends[row["polarity"]]
                        if old["sortdir"] != row["sortdir"]:
                            raise ValueError(
                                "Review identity changed. Reopen the viewer."
                            )
                        b.backends[row["polarity"]] = backend, row.copy()
                b.session.active = None
                b.activate_polarity(b.polarity_tabs.currentIndex())
            else:
                b.open_selection()
                if b.opened_run != target["run_key"]:
                    b.catalog.records = previous
                    b.catalog._summaries.clear()
                    if b.session.record:
                        b.navigation.select_record(b.session.record)
                    self.info.setText("Could not switch sorting. Choose a channel and click Open.")
        finally:
            b.summary_target = None
            self._ready()

    def poll(self):
        done = self.job.poll()
        if done is None:
            return
        self.timer.stop()
        try:
            if done.error:
                raise done.error
            if done.key == "scan":
                self._scan_complete(*done.value)
            else:
                self._open_complete(done.value)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            IndexError,
        ) as exc:
            self.restore = None
            if self.browser.session.record:
                self.browser.navigation.select_record(self.browser.session.record)
            self.info.setText(
                f"Cannot {done.key} · {exc}. Check {self.folder} and click Refresh."
            )
            self._ready()


def launch(folder=None, *, voltage=True):
    prepare_environment()
    app = QApplication(sys.argv[:1])
    controller = Inventory(folder, voltage=voltage)
    controller.browser.showMaximized()
    return app.exec_()
