"""Navigation feature: owns its state and updates the browser widgets."""

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


SI = "Spectral interpolation (SI)"
LR = "SI + linear regression reference"
# Display aliases only. The original version tuple identifies files, peers and reviews.
METHOD_LABELS = {
    "Spectral interpolation": SI,
    "spectral_cleanup_60_7000 / narrow_full_1701": SI,
    "main / spectral_sixth_order": SI,
    "main / spectral_sixth_order_low_comb": SI,
    "run_combined / spectral_sixth_order": SI,
    "run_unsuffixed / spectral_sixth_order": SI,
    "run_0001 / spectral_sixth_order": SI,
    "Blocked LR": LR,
    "Blocked LRR blended (4.5 robust SD mask, 20 ms gaps)": LR,
    "spectral_cleanup_60_7000 / blocked_lrr_rms_gap20": LR,
    "main / blocked_lrr_sixth_order": LR,
}
ARCHIVED_METHODS = {"car", "main / adaptive_lrr_sixth_order"}
RUN_LABELS = {
    "run_combined": "Full recording",
    "run_unsuffixed": "Unsuffixed run",
    "run_0001": "Run 0001",
}


def method_label(record):
    name = record["version"][1]
    if record.get("portable"):
        if record.get("method_id") in ("si", "lrr"):
            return SI if record["method_id"] == "si" else LR
        processing = record.get("source_ref", {}).get("processing", "")
        if isinstance(processing, str):
            if processing.startswith(("spectral interpolation,", "sixth-order bandpass plus spectral caps; no regression",
                                      "sixth-order bandpass plus original spectral caps,")):
                return SI
            if processing.startswith("blocked linear regression on "):
                return LR
        return {"Spectral trial": SI, "Blocked LR trial": LR}.get(name, METHOD_LABELS.get(name, name))
    return METHOD_LABELS.get(name, name)


class NavigationController:
    def __init__(self, browser, catalog):
        self.browser = browser
        self.catalog = catalog
        self._version_scope = None
        self.next_candidate_id = None
        self.summary_rows = []
        self.summary_scope = None
        self.summary_position = None
        self.summary_show_all = False

    @property
    def records(self):
        if not any("sorting_name" in r for r in self.catalog.records):
            return self.catalog.records
        # Peer plots follow the open run, even while the next choice is pending.
        current = self.browser.session.record or {}
        name = current.get("sorting_name")
        variants = [r for r in self.catalog.records if name and r.get("sorting_name") == name]
        replaced = {r["parent_id"] for r in variants}
        return variants + [r for r in self.catalog.records
                           if "sorting_name" not in r and r["run_key"] not in replaced]

    def reset_scope(self):
        """Include unopened private reviews for the currently attached dataset."""
        active = self.browser.session.record
        inventory = getattr(self.browser, "inventory", None)
        records = inventory.records if inventory is not None else self.catalog.records
        subject, day = active["subject"], active["session"]
        current = [r for r in records if (r["subject"], r["session"]) == (subject, day)]
        return f"{subject} · {day}", current, records

    def reset_targets(self, records):
        from threading import Event
        from ..datasets import prepare_review

        targets = []
        cache = {}
        for item in records:
            row = item.copy()
            if row.get("portable"):
                prepare_review(row, Event(), cache)
            targets.append(row)
        return targets

    @property
    def choices(self):
        if hasattr(self.browser, "inventory"):
            return self.browser.inventory.records
        return self.catalog.records

    def select_record(self, record):
        """Restore the exact stable identity even if two labels look alike."""
        b = self.browser
        self.fill_sessions()
        b.subject_box.setCurrentText(record["subject"])
        self.restore(b.session_box, (record["subject"], record["session"]))
        for label, rows in self.segment_choices().items():
            if any(r["run_key"] == record["run_key"] for r in rows):
                b.segment_box.setCurrentText(label)
                break
        self.restore(b.version_box, record["version"])
        b.sorting_box.setCurrentText(record.get("sorting_name", "Original"))
        b.channel_box.setCurrentText(record["channel"])

    def fill_sessions(self):
        subjects = sorted({r["subject"] for r in self.choices}, key=str.casefold)
        self.refill(self.browser.subject_box, [(subject, subject) for subject in subjects])
        self.populate_sessions()

    def populate_sessions(self, *_):
        subject = self.browser.subject_box.currentData()
        sessions = sorted({r["session"] for r in self.choices if r["subject"] == subject})
        self.refill(self.browser.session_box, [(date, (subject, date)) for date in sessions])
        self.populate_segments()

    @staticmethod
    def restore(box, value):
        if value is not None:
            for i in range(box.count()):
                if box.itemData(i) == value:
                    box.setCurrentIndex(i)
                    return
        if box.count():
            box.setCurrentIndex(0)

    def current_records(self):
        session = self.browser.session_box.currentData()
        return [r for r in self.choices if (r["subject"], r["session"]) == session]

    def refill(self, box, choices):
        prior = box.currentData()
        with QSignalBlocker(box):
            box.clear()
            for label, value in choices:
                box.addItem(label, value)
            self.restore(box, prior)
        box.setEnabled(box.count() > 1)

    def segment_choices(self):
        records = [
            r for r in self.current_records()
            if r["version"][0] != "sorting_comparison" or r["version"][1] not in ARCHIVED_METHODS
        ]
        # Some acquisitions have separate and combined sorts with the same method.
        runs = {r["version"][1].split(" / ")[0] for r in records}
        if len(runs) > 1 and runs <= RUN_LABELS.keys() and all(
            r["segment"] in ("Full recording", "Segment 000") for r in records
        ):
            return {
                label: [r for r in records if r["version"][1].startswith(run + " / ")]
                for run, label in RUN_LABELS.items() if run in runs
            }
        labels = {r["segment"] for r in records}
        # Combine display choices only. Other panels need the original run metadata.
        if "Segment 000" in labels and labels <= {"Full recording", "Segment 000"}:
            full_versions = {r["version"] for r in records if r["segment"] == "Full recording"}
            if not any(r["version"] in full_versions for r in records if r["segment"] == "Segment 000"):
                return {"Full recording": records}
        return {label: [r for r in records if r["segment"] == label] for label in sorted(labels)}

    def populate_segments(self, *_):
        self.refill(self.browser.segment_box, [(label, label) for label in self.segment_choices()])
        self.populate_versions()

    def segment_records(self):
        return self.segment_choices().get(self.browser.segment_box.currentData(), [])

    @staticmethod
    def bandpass(record):
        return record.get("bandpass")

    def populate_versions(self, *_):
        records = self.segment_records()
        names = {r["version"]: method_label(r) for r in records}
        box = self.browser.version_box
        scope = (self.browser.session_box.currentData(), self.browser.segment_box.currentData())
        choices = []
        for version, name in names.items():
            if list(names.values()).count(name) > 1:
                detail = version[1] if sum(v[1] == version[1] for v in names) == 1 else version[0]
                name = f"{name} · {detail}"
            choices.append((name, version))
        choices.sort(key=lambda item: ({SI: 0, LR: 1}.get(item[0], 2), item[0].casefold()))
        prior = box.currentData()
        self.refill(box, choices)
        # Keep a manual selection on refresh, but start each recording/segment on LR.
        if scope != self._version_scope or prior not in names:
            preferred = next((v for _, v in choices if names[v] == LR), None)
            with QSignalBlocker(box):
                self.restore(box, preferred)
        self._version_scope = scope
        for i, (_, version) in enumerate(choices):
            bands = {self.bandpass(r) for r in records if r["version"] == version}
            band = next(iter(bands)) if len(bands) == 1 else None
            box.setItemData(i, version[1] + (f" · {band}" if band else ""), Qt.ToolTipRole)
        self.populate_sortings()

    def populate_sortings(self, *_):
        if hasattr(self.browser, "sorting_box"):
            names = {r["sorting_name"] for r in self.method_records() if "sorting_name" in r}
            self.refill(self.browser.sorting_box, [(s, s) for s in ["Original", *sorted(names, key=str.casefold)]])
        self.populate_channels()

    def sorting_name(self):
        box = getattr(self.browser, "sorting_box", None)
        return box.currentData() if box is not None else "Original"

    def version_records(self):
        if not hasattr(self.browser, "inventory"):
            return self.selected_records()
        # Only verified and prepared rows can participate in curation and navigation.
        ids = {r["run_key"] for r in self.selected_records()}
        return [r for r in self.catalog.records if r["run_key"] in ids]

    def selected_records(self):
        return [r for r in self.method_records() if r.get("sorting_name", "Original") == self.sorting_name()]

    def method_records(self):
        records = [
            r
            for r in self.segment_records()
            if r["version"] == self.browser.version_box.currentData()
        ]

        return records

    def selection_scope(self):
        return (
            self.browser.session_box.currentData(),
            self.browser.segment_box.currentData(),
            self.browser.version_box.currentData(),
            self.sorting_name(),
        )

    def populate_channels(self, *_):
        channels = sorted({r["channel"] for r in self.selected_records()}, key=str.casefold)
        self.refill(self.browser.channel_box, [(channel, channel) for channel in channels])
        self.update_navigation_buttons()

    def refresh_records(self):
        if hasattr(self.browser,"inventory"):
            return self.browser.inventory.reload()
        self.catalog.refresh()
        self.fill_sessions()
        self.update_navigation_buttons()

    def ordered_sortings(self):
        """Use the same recording, segment, method and ordering for both navigators."""
        return sorted(self.version_records(), key=lambda r: (r["channel"].casefold(), r["polarity"]))

    def neighboring_sortings(self):
        records = self.ordered_sortings()
        for i, record in enumerate(records):
            if record["sortdir"] == self.browser.opened_sort:
                return (records[i - 1] if i else None,
                        records[i + 1] if i + 1 < len(records) else None)
        return None, None

    def recording_summary_rows(self):
        """Read the current selection's groups without opening the summary dialog."""
        scope = self.selection_scope()
        rows = []
        for record in self.ordered_sortings():
            try:
                loaded = self.browser.backends.get(record["polarity"])
                if loaded and loaded[1]["sortdir"] == record["sortdir"]:
                    groups = [
                        (
                            int(gid),
                            int(group.group_type),
                            len(group.clusters),
                            len(group.times),
                        )
                        for gid, group in loaded[0].sessions.groupsById.items()
                        if group.clusters
                    ]
                else:
                    groups = self.catalog.groups_for(record)
                for gid, group_type, count, events in sorted(groups):
                    rows.append((record, scope, gid, group_type, ""))
            except Exception as exc:
                rows.append((record, scope, None, None, str(exc)))

        return rows

    def show_recording_summary(self):
        session = self.browser.session_box.currentData()
        if session is None or not self.browser.allow_switch():
            return
        scope = self.selection_scope()
        rows = self.recording_summary_rows()

        dialog = QDialog(self.browser)
        dialog.setWindowTitle(f"Candidates list · {session[0]} · {session[1]}")
        dialog.resize(610, 600)
        layout = QVBoxLayout(dialog)
        controls = QHBoxLayout()
        _, segment, version, sorting = scope
        if version:
            controls.addWidget(QLabel(f"{segment} · {self.browser.version_box.currentText()} · {sorting}"))
        controls.addWidget(QLabel("Show"))
        choice = QComboBox()
        choice.addItems(["Multi-unit and single-unit", "All assigned groups"])
        if self.summary_scope == scope and self.summary_show_all:
            choice.setCurrentIndex(1)
        controls.addWidget(choice)
        controls.addStretch()
        layout.addLayout(controls)
        table = QTableWidget()
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["Channel", "Polarity", "Group", "Label", "Confidence"])
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        # The label has a small, fixed vocabulary. Reserve extra space for
        # channel names instead of stretching this column on wider dialogs.
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        labels = {-1: "Artifact", 0: "Unassigned", 1: "Multi-unit", 2: "Single-unit"}
        metrics = table.fontMetrics()
        table.setColumnWidth(3, max(metrics.horizontalAdvance(s) for s in labels.values()) + 24)
        layout.addWidget(table)
        status = QLabel()
        layout.addWidget(status)
        open_button = QPushButton("Open selected group")
        layout.addWidget(open_button)
        visible_rows = []

        def fill():
            visible_rows.clear()
            visible_rows.extend(
                row
                for row in rows
                if row[2] != 0 and (choice.currentIndex() == 1 or row[3] in (1, 2, None))
            )
            table.setRowCount(len(visible_rows))
            for number, (record, _, gid, group_type, error) in enumerate(visible_rows):
                name = (
                    "Artifacts"
                    if gid == -1
                    else "Unassigned" if gid == 0 else str(gid) if gid is not None else "—"
                )
                label = (
                    f"Unavailable: {error}"
                    if error
                    else labels.get(group_type, f"Unknown ({group_type})")
                )
                confidence = "—"
                confidence_error = None
                if gid is not None:
                    try:
                        note = self.browser.notes.store.load((record["sortdir"], gid))
                        confidence = "High" if note and note.get("confidence") == "high" else "Low"
                    except (OSError, ValueError, TypeError, KeyError) as exc:
                        confidence, confidence_error = "Unavailable", str(exc)
                values = (record["channel"], record["polarity"], name, label, confidence)
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if error or (col == 4 and confidence_error):
                        item.setToolTip(error or confidence_error)
                    table.setItem(number, col, item)
            status.setText(f"{len(visible_rows)} groups or unavailable sortings")
            if visible_rows:
                table.selectRow(0)

        def open_row():
            selected = table.currentRow()
            if selected < 0:
                return
            self.summary_rows = list(visible_rows)
            self.summary_scope = scope
            self.summary_show_all = choice.currentIndex() == 1
            self.update_navigation_buttons()
            if self.open_summary_row(self.summary_rows[selected], dialog):
                self.summary_position = selected
                dialog.accept()

        choice.currentIndexChanged.connect(fill)
        open_button.clicked.connect(open_row)
        table.cellDoubleClicked.connect(lambda *_: open_row())
        fill()
        dialog.exec_()

    def open_summary_row(self, row, parent):
        record, _, gid, _, error = row
        if error:
            QMessageBox.warning(parent, "Sorting unavailable", error)
            return False
        if not self.browser.allow_switch():
            return False
        if self.selection_scope() != row[1]:
            return False
        self.browser.channel_box.setCurrentIndex(
            self.browser.channel_box.findData(record["channel"])
        )
        # Open directly on the requested polarity and group. Otherwise the
        # browser builds the default overview(s) before reaching this row.
        self.browser.summary_target = (record["sortdir"], gid)
        try:
            self.browser.open_selection()
            if self.browser.opened_run == record["run_key"]:
                for index in range(self.browser.polarity_tabs.count()):
                    if self.browser.polarity_tabs.tabText(index) == record["polarity"]:
                        self.browser.polarity_tabs.setCurrentIndex(index)
                        break
        finally:
            self.browser.summary_target = None
        if self.browser.opened_run != record["run_key"]:
            return False
        if self.browser.opened_sort != record["sortdir"]:
            return False
        target = self.browser.navigation_target(gid)
        index = self.browser.groupComboBox.findText(target.name) if target is not None else -1
        if index < 0:
            QMessageBox.warning(
                parent,
                "Group unavailable",
                "The group has changed. Reopen the summary to refresh the list.",
            )
            return False
        self.browser.groupComboBox.setCurrentIndex(index)
        return True

    def open_previous_summary_group(self):
        self.open_adjacent_summary_group(-1)

    def open_next_summary_group(self):
        self.open_adjacent_summary_group(1)

    def adjacent_rows(self):
        eligible = [
            row for row in self.recording_summary_rows() if row[2] != 0 and row[3] in (1, 2)
        ]
        record = next(
            (r for r in self.version_records() if r["sortdir"] == self.browser.opened_sort), None
        )
        group = self.browser.current_group() if record else None
        if group is None:
            return (eligible[-1] if eligible else None, eligible[0] if eligible else None)
        key = (record["channel"].casefold(), record["polarity"], int(group.groupId))

        def row_key(row):
            record, _, gid, _, _ = row
            return (
                record["channel"].casefold(),
                record["polarity"],
                gid if gid is not None else -2,
            )

        previous = next((row for row in reversed(eligible) if row_key(row) < key), None)
        following = next((row for row in eligible if row_key(row) > key), None)
        return previous, following

    def update_navigation_buttons(self):
        if not hasattr(self.browser, "previous_group"):
            return
        self.browser.summary_button.setEnabled(bool(self.version_records()))
        previous, following = self.adjacent_rows()
        self.next_candidate_id = (
            following[2] if following and following[0]["sortdir"] == self.browser.opened_sort else None
        )
        self.browser.previous_group.setEnabled(previous is not None)
        self.browser.next_group.setEnabled(following is not None)
        box = self.browser.groupComboBox
        active = self.browser.backend is not None and box.currentIndex() >= 0
        before, after = self.neighboring_sortings() if active else (None, None)
        self.browser.prev_local_group.setEnabled(active and (box.currentIndex() > 0 or before is not None))
        self.browser.next_local_group.setEnabled(active and (box.currentIndex() < box.count() - 1 or after is not None))

    def move_local_group(self, direction):
        box = self.browser.groupComboBox
        if self.browser.backend is None or box.currentIndex() < 0:
            return
        index = box.currentIndex() + direction
        if 0 <= index < box.count():
            box.setCurrentIndex(index)
            return
        before, after = self.neighboring_sortings()
        record = before if direction < 0 else after
        if record is not None:
            # Resolve the endpoint from the live model, including empty special
            # groups and unsaved changes that are absent from catalog summaries.
            endpoint = "last" if direction < 0 else "first"
            row = (record, self.selection_scope(), endpoint, None, "")
            self.open_summary_row(row, self.browser)
            self.update_navigation_buttons()

    def open_adjacent_summary_group(self, direction):
        if not self.browser.allow_switch():
            return
        previous, following = self.adjacent_rows()
        row = previous if direction < 0 else following
        if row is not None:
            self.open_summary_row(row, self.browser)
        self.update_navigation_buttons()
