"""Overlap feature: owns its state and updates the browser widgets."""

import hashlib
import json
from .tasks import BackgroundJob
from .messages import input_error
import numpy as np
from PyQt5.QtGui import QFont, QTextCharFormat, QTextCursor
from PyQt5.QtWidgets import QTextEdit
from spike_review.combinato_cross_channel_overlap import calculate as calculate_overlap, payload_is_current


class OverlapController:
    def __init__(self, browser):
        self.browser = browser
        self.job = BackgroundJob("cross-channel-overlap")
        self.key = None
        self.displayed = None

    def target(self):
        if self.browser.backend is None or self.browser.opened_sort is None:
            return None
        record = self.browser.session.record
        group = self.browser.current_group()
        if record is None or group is None or not group.clusters:
            return None
        times = np.asarray(group.times, dtype=float)
        identity = {
            "id": int(group.groupId),
            "classes": sorted(int(c.name) for c in group.clusters),
        }
        digest = hashlib.sha256(times.tobytes()).hexdigest()
        return record, identity, times, digest

    def peers(self, record):
        if record.get("portable"):
            from ..datasets import compatible
            return [r for r in self.browser.navigation.records
                    if r["channel"]!=record["channel"] and compatible(record,r)]
        return [
            r
            for r in self.browser.navigation.records
            if (r["subject"], r["session"]) == (record["subject"], record["session"])
            and r["channel"] != record["channel"]
            and r["run"] == record["run"]
            and r["category"] == record["category"]
        ]

    def is_current(self, payload, target):
        if target is None:
            return False
        record, identity, _, digest = target
        return payload_is_current(payload, record, self.peers(record), identity, digest)

    def check_visible(self):
        if self.displayed is None or self.job.busy:
            return
        try:
            valid = self.is_current(self.displayed, self.target())
        except (OSError, KeyError, ValueError, TypeError):
            valid = False
        if not valid:
            payload = self.displayed
            self.displayed = None
            self.monitor.stop()
            self.show(payload, stale=True)

    def refresh(self):
        if not hasattr(self.browser, "overlap_view"):
            return
        target = self.target()
        if target is None:
            self.reset()
            return
        record, identity, _, digest = target
        key = (record["sortdir"], identity["id"], tuple(identity["classes"]), digest)
        if key == self.key:
            self.check_visible()
            return
        self.reset()
        self.key = key
        self.displayed = None
        self.monitor.stop()
        self.browser.overlap_view.clear()
        cache_key = hashlib.sha256(
            (record["sortdir"] + ":" + str(identity["id"])).encode()
        ).hexdigest()[:24]
        path = self.browser.project_root / "outputs/cross_channel_overlap" / (cache_key + ".json")
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not self.is_current(payload, target):
                self.show(payload, stale=True)
                return
            self.show(payload)
        except (OSError, KeyError, ValueError, TypeError):
            self.browser.overlap_view.setPlainText(
                "Saved result could not be verified. Calculate overlap again."
            )

    def show(self, payload, stale=False):
        lines = [
            (
                "OUTDATED saved report · inputs changed; recalculate before relying on it"
                if stale
                else "Saved result · reused while its inputs remain unchanged"
            ),
            f"±{payload['window_ms']:g} ms · one-to-one matches to all detections on each channel",
        ]
        bold_lines = []
        channels = payload["channels"]
        flagged = sum(1 for row in channels if row["review"])
        lines.append(
            f"{len(channels)} of {len(payload['expected_channels'])} recording channels checked · {flagged} with high overlap"
        )
        missing = sorted(set(payload["expected_channels"]) - {row["channel"] for row in channels})
        if missing:
            lines.append("Not checked: " + ", ".join(missing))
        for row in channels:
            if row["review"]:
                bold_lines.append(len(lines))
            high = " · HIGH OVERLAP" if row["review"] else ""
            shifted = "above" if row["above_shift_max"] else "at or below"
            lines.append(
                f"{row['channel']}: {row['target_fraction']:.0%} of this group "
                f"({row['matched']}/{row['target_events']}); "
                f"{row['channel_fraction']:.0%} of {row['channel_events']} detections; "
                f"shift max {row['shift_max']} ({shifted} shifts){high}"
            )
        lines.append(
            "HIGH OVERLAP: ≥50% of this group and ≥10 matches. Shift comparison is descriptive."
        )
        if payload["results"]:
            lines.append("Strongest individual groups · current / other")
            for row in payload["results"][:8]:
                name = (
                    "Artifacts"
                    if row["group"] == -1
                    else "Unassigned" if row["group"] == 0 else str(row["group"])
                )
                label = {-1: "artifact", 0: "unassigned", 1: "multi-unit", 2: "single-unit"}.get(
                    row["group_type"], "unknown"
                )
                lines.append(
                    f"{row['channel']} {row['polarity']} group {name} ({label}): "
                    f"{row['target_fraction']:.0%} / {row['peer_fraction']:.0%} "
                    f"({row['matched']} matches; shifted max {row['shift_max']})"
                )
        if payload["skipped"]:
            lines.append("Unchecked details:")
            lines.extend(payload["skipped"])
        self.browser.overlap_view.setPlainText("\n".join(lines))
        highlights = []
        for line in bold_lines:
            selection = QTextEdit.ExtraSelection()
            selection.cursor = QTextCursor(
                self.browser.overlap_view.document().findBlockByNumber(line)
            )
            selection.cursor.select(QTextCursor.LineUnderCursor)
            selection.format = QTextCharFormat()
            selection.format.setFontWeight(QFont.Bold)
            highlights.append(selection)
        self.browser.overlap_view.setExtraSelections(highlights)
        self.displayed = None if stale else payload
        if not stale:
            self.monitor.start()

    def calculate(self):
        if self.job.busy:
            return
        if not self.browser.allow_switch():
            return
        target = self.target()
        if target is None:
            return
        record, identity, times, digest = target
        peers = self.peers(record)
        key = (record["sortdir"], identity["id"], tuple(identity["classes"]), digest)
        self.displayed = None
        self.monitor.stop()
        self.browser.overlap_view.setPlainText("Calculating cross-channel overlap…")
        self.browser.overlap_button.setEnabled(False)
        self.job.submit(
            calculate_overlap,
            record.copy(),
            peers,
            times.copy(),
            identity.copy(),
            self.browser.project_root / "outputs/cross_channel_overlap",
            key=key,
            cancellable=True,
        )
        self.timer.start()

    def poll(self):
        completion = self.job.poll()
        if completion is None:
            if not self.job.busy:
                self.timer.stop()
            return
        key = completion.key
        self.timer.stop()
        self.browser.overlap_button.setEnabled(True)
        try:
            if completion.error is not None:
                raise completion.error
            payload = completion.value
            if key == self.key:
                if self.is_current(payload, self.target()):
                    self.show(payload)
                else:
                    self.browser.overlap_view.setPlainText(
                        "Inputs changed during calculation. Calculate overlap again."
                    )
        except Exception as exc:
            if key == self.key:
                self.browser.overlap_view.setPlainText(
                    f"Overlap unavailable: {input_error(exc)}\n"
                    "Check the other channels’ extracted events and timing files for this run, "
                    "then calculate overlap again."
                )

    def bind(self, record):
        self.reset()

    def reset(self):
        self.job.cancel()
        self.timer.stop()
        self.monitor.stop()
        self.key = None
        self.displayed = None
        self.browser.overlap_button.setEnabled(True)
        self.browser.overlap_view.clear()

    def close(self):
        self.reset()
        self.job.close()
