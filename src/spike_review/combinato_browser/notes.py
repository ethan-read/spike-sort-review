"""Notes feature: owns its state and updates the browser widgets."""

from .note_store import NoteStore
from .manual import group_digest
from PyQt5.QtCore import QSignalBlocker


class NotesController:
    def __init__(self, browser):
        self.browser = browser
        self.key = None
        self.classes = []
        self.digest = None
        self.store = NoteStore(browser.project_root / "outputs/combinato_group_notes")

    @property
    def pending(self):
        return self.store.pending

    def path(self, key):
        return self.store.path(key)

    def changed(self):
        if self.key is not None:
            group = self.browser.current_group()
            if group is None or self.key != (self.browser.opened_sort, int(group.groupId)):
                return
            self.classes = sorted(int(c.name) for c in group.clusters)
            self.digest = group_digest(self.browser.backend.sessions, self.classes)
            self.store.stage(self.key, self.classes, self.browser.notes_view.toPlainText(),
                             self.browser.confidence_buttons.checkedButton().property("confidence"), self.digest)
            self.browser.notes_status.setText("Saving…")
            self.timer.start()

    def save(self):
        self.timer.stop()
        errors = self.store.flush()
        if errors:
            self.browser.notes_status.setText(f"Notes not saved: {next(iter(errors.values()))}")
            return False
        self.update_status()
        return True

    def close(self):
        self.timer.stop()

    def update_status(self):
        """Keep provenance warnings visible after saves and curation."""
        if self.key is None or self.browser.backend is None:
            return
        group = self.browser.backend.sessions.groupsByName.get(
            self.browser.groupComboBox.currentText()
        )
        if group is None or self.key != (self.browser.opened_sort, int(group.groupId)):
            return
        text = self.browser.notes_view.toPlainText()
        classes = sorted(int(c.name) for c in group.clusters)
        shared = (self.browser.session.record or {}).get("shared_notes", {}).get(self.key[1])
        view = self.browser.shared_notes_view
        messages = []
        comment = ""
        if shared:
            expected, comment = shared
            if expected != group_digest(self.browser.backend.sessions, classes):
                comment = ""
                messages.append("Shared note hidden because group membership changed.")
        if view.toPlainText() != comment:
            view.setPlainText(comment)
        view.setVisible(bool(comment))
        if self.pending:
            messages.append("Some notes could not be saved; retry by switching or closing.")
        if self.digest and self.digest != group_digest(self.browser.backend.sessions, classes):
            messages.append("Group membership changed since this note or confidence was set.")
        self.browser.notes_status.setText(
            " ".join(messages)
            if messages
            else ("Saved automatically." if text else "Notes save automatically.")
        )

    def load(self):
        if (
            not hasattr(self.browser, "notes_view")
            or self.browser.backend is None
            or self.browser.opened_sort is None
        ):
            return
        group = self.browser.backend.sessions.groupsByName.get(
            self.browser.groupComboBox.currentText()
        )
        if group is None:
            return
        key = (self.browser.opened_sort, int(group.groupId))
        if key == self.key:
            self.update_status()
            return
        self.browser.shared_notes_view.hide()
        self.save()
        classes = sorted(int(c.name) for c in group.clusters)
        try:
            payload = self.store.load(key)
            text = payload["text"] if payload is not None else ""
            confidence = payload.get("confidence", "low") if payload else "low"
            if confidence == "undecided":
                confidence = "low"
            note_classes = payload.get("classes_at_note_creation", classes) if payload else classes
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.key = None
            with QSignalBlocker(self.browser.notes_view):
                self.browser.notes_view.clear()
            for button in self.browser.confidence_options.values():
                button.setEnabled(False)
            self.browser.notes_view.setEnabled(False)
            self.browser.notes_status.setText(f"Could not load notes: {exc}")
            return
        self.key = key
        self.classes = note_classes
        self.digest = payload.get("event_digest") if payload else None
        if payload and not self.digest:
            self.digest = group_digest(self.browser.backend.sessions, note_classes, original=True)
        with QSignalBlocker(self.browser.notes_view):
            self.browser.notes_view.setPlainText(text)
        with QSignalBlocker(self.browser.confidence_buttons):
            self.browser.confidence_options[confidence].setChecked(True)
        for button in self.browser.confidence_options.values():
            button.setEnabled(True)
        self.browser.notes_view.setEnabled(True)
        self.update_status()
