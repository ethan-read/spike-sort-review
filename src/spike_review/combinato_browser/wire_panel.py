"""On-demand, event-aligned mean waveforms and cross-channel overlap."""

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from .tasks import BackgroundJob
from .messages import trace_error
from .wire_means import calculate_wire_means
from .wire_store import input_snapshot, load_result, save_result, result_path


class WirePanel(QWidget):
    def __init__(self, browser):
        super().__init__(browser)
        self.browser = browser
        self.job = BackgroundJob("wire-means")
        self.key = None
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.poll)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.button = QPushButton("Calculate mean waveforms for selected group")
        self.button.clicked.connect(self.calculate)
        controls.addWidget(self.button)
        controls.addWidget(browser.overlap_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.status = QLabel("Select a group and calculate its event-aligned wire means.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.figure = Figure(figsize=(12, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        layout.addWidget(QLabel("Cross-channel overlap"))
        layout.addWidget(browser.overlap_view)
        self._empty()

    def _empty(self, message=None):
        self.figure.clear()
        self.status.setToolTip("")
        if message:
            self.figure.text(.5, .5, message, ha="center", va="center")
        self.canvas.draw_idle()

    def refresh_context(self):
        target = self.browser.overlap.target()
        key = (
            None
            if target is None
            else (target[0]["sortdir"], target[1]["id"], tuple(target[1]["classes"]), target[3])
        )
        if key != self.key:
            self.job.cancel()
            self.timer.stop()
            self.key = key
            self.button.setEnabled(target is not None)
            self.status.setText("Select a group and calculate its event-aligned wire means.")
            self._empty()
            if target is not None:
                try:
                    if not result_path(self.browser.project_root, key).is_file():
                        self.status.setText("No saved averages for this group. Calculation needs the cleaned traces and matching timing metadata.")
                        return
                    snapshot = input_snapshot(target[0], self.browser.navigation.records)
                    result = load_result(self.browser.project_root, key, snapshot)
                    if result is not None:
                        self.draw_result(result)
                        self.status.setText("Loaded saved wire means. " + self.status.text())
                    else:
                        self.status.setText("Saved averages are outdated. Calculate again for the current inputs.")
                except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    self._empty()
                    self.status.setText(f"Cannot verify saved averages. {trace_error(exc)}")

    def calculate(self):
        if not self.browser.allow_switch():
            return
        self.refresh_context()
        target = self.browser.overlap.target()
        if target is None:
            return
        record, _, times, _ = target
        self.job.submit(
            self._calculate_and_save,
            record.copy(),
            [r.copy() for r in self.browser.navigation.records],
            times.copy(), self.key, str(self.browser.project_root),
            key=self.key,
            cancellable=True,
        )
        self._empty()
        self.button.setEnabled(False)
        self.status.setText("Loading traces and calculating event-aligned means…")
        self.timer.start()

    @staticmethod
    def _calculate_and_save(record, records, times, key, root, cancel):
        try:
            before = input_snapshot(record, records)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            before = None
            snapshot_error = str(exc)
        result = calculate_wire_means(record, records, times, cancel=cancel)
        if before is None:
            return result, f"Could not verify inputs; result was not saved: {snapshot_error}"
        if cancel.is_set():
            return result, "Calculation was cancelled."
        try:
            after = input_snapshot(record, records)
            if before != after:
                raise RuntimeError("Inputs changed during calculation. Calculate again.")
            save_result(root, key, after, result)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return result, f"Could not save wire means: {exc}"
        return result, None

    def poll(self):
        completion = self.job.poll()
        if completion is None:
            return
        self.timer.stop()
        self.button.setEnabled(self.key is not None)
        if completion.key != self.key:
            return
        if completion.error is not None:
            self._empty("No comparison to display")
            error = completion.error
            if "No events have a valid complete window" in str(error):
                message = "No complete event windows remain after masks and segment boundaries. Try another group."
            elif isinstance(error, RuntimeError):
                message = str(error)
            else:
                message = trace_error(error)
            self.status.setText(f"Mean waveforms unavailable. {message}")
            self.status.setToolTip(str(error))
            return
        result, error = completion.value
        self.draw_result(result)
        self.status.setText((error + " " if error else "Saved wire means. ") + self.status.text())

    def draw_result(self, result):
        self.figure.clear()
        self.status.setToolTip("")
        target = self.browser.session.record
        names = ("Spectral interpolation", "Linear regression")
        if target.get("portable"):
            names = result["methods"]
        axes = self.figure.subplots(1, len(names), sharex=True, sharey=True, squeeze=False)[0]
        channels = result["channels"]
        levels = {name: 50 * (len(channels) - i - 1) for i, name in enumerate(channels)}
        for ax, method in zip(axes, names):
            plotted = 0
            for channel in channels:
                wave = result["means_uv"].get((method, channel))
                if wave is None:
                    continue
                selected = channel == target["channel"]
                ax.plot(
                    result["time_ms"],
                    wave + levels[channel],
                    color="#0051c7" if selected else "#404a55",
                    lw=2 if selected else 1.2,
                )
                plotted += 1
            ax.axvline(0, color="#9daab8", linestyle=":", lw=0.8)
            ax.set_title(method)
            ax.set_xlim(-1.25, 1.25)
            ax.set_yticks(list(levels.values()), list(levels))
            ax.set_xlabel("Time from selected group detection (ms)")
            ax.grid(axis="x", alpha=0.16)
            if not plotted:
                ax.text(.5, .5, "No verified traces for this method.\nSee the details above.",
                        transform=ax.transAxes, ha="center", va="center",
                        bbox=dict(facecolor="white", edgecolor="none"))
        axes[0].set_ylabel("Channel (50 µV offset)")
        self.figure.suptitle(
            f"{target['channel']} · {target['polarity']} · group {self.key[1]} · "
            f"{result['events_included']:,} / {result['events_total']:,} events"
        )
        message = (
            f"{result['events_eligible']:,} eligible events; up to 400 sampled reproducibly. "
            f"Baseline: −1.25 to −0.75 ms; same events across displayed traces. "
            f"Masks available for {result['mask_count']}/{result['source_count']} traces."
        )
        if result["unavailable"]:
            issues = result["unavailable"]
            message += " Unavailable: " + "; ".join(issues[:2])
            if len(issues) > 2:
                message += f" and {len(issues) - 2} more (hover for details)"
                self.status.setToolTip("\n".join(issues))
            message += ". Check the missing runs, traces and clock files, then calculate again."
        if result.get("missing_masks"):
            message += " Displayed without their own exclusion masks: " + ", ".join(result["missing_masks"])
        self.status.setText(message)
        self.canvas.draw_idle()

    def bind(self, record):
        self.reset()

    def reset(self):
        self.job.cancel()
        self.timer.stop()
        self.key = None
        self.button.setEnabled(False)
        self.status.setText("Select a group and calculate its event-aligned wire means.")
        self._empty()

    def close(self):
        self.reset()
        self.job.close()
