"""Generate the current group's descriptive phase histogram only on request."""

import numpy as np
from .timeline import GROUP_BLUE
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QLabel, QPushButton, QToolTip

from .messages import input_error
from .phase import calculate, reference_for
from .tasks import BackgroundJob


class PhasePanel:
    def __init__(self, layout, browser):
        self.browser = browser
        self.job = BackgroundJob("phase")
        self._cache = {}
        self.button = QPushButton("Generate phase plot")
        self.button.clicked.connect(self.generate)
        layout.addWidget(self.button, 0, Qt.AlignLeft)
        self.timer = QTimer(self.button)
        self.timer.timeout.connect(self.poll)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        figure = Figure(figsize=(10, 3), facecolor="#f5f6f8")
        figure.subplots_adjust(left=0.09, right=0.90, bottom=0.21, top=0.81)
        self.axes = figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumHeight(270)
        self.canvas.mpl_connect("motion_notify_event", self.hover)
        layout.addWidget(self.canvas)
        self.clear()

    def clear(self):
        self.job.cancel()
        self.timer.stop()
        self.context = self.values = None
        self.canvas.hide()
        self.status.hide()
        self.button.setText("Generate phase plot")
        self.button.setEnabled(False)

    def show_group(self, root, record, group):
        key = (record["sortdir"], group.groupId, id(group.times))
        if self.context == key:
            return
        self.clear()
        self.context = key
        self.reference = reference_for(record, self.browser.navigation.records)
        ready = bool(len(group.times) and self.reference)
        self.button.setEnabled(ready)
        self.button.setToolTip(
            f"60 Hz phase relative to {self.reference['channel']}"
            if ready
            else "Needs group events, a validity mask and a separate raw reference on the same clock."
        )

    def generate(self):
        if self.job.busy:
            self.job.cancel()
            self.timer.stop()
            self.button.setText("Generate phase plot")
            return
        group = self.browser.current_group()
        if group is None or not len(group.times):
            return
        self.status.hide()
        self.canvas.hide()
        self.button.setText("Cancel phase plot")
        self.job.submit(
            calculate,
            self.browser.project_root,
            self.browser.session.record.copy(),
            self.reference,
            np.array(group.times, copy=True),
            self._cache,
            key=self.context,
            cancellable=True,
        )
        self.timer.start(20)

    def poll(self):
        done = self.job.poll()
        if done is None and self.job.busy:
            return
        self.timer.stop()
        self.button.setText("Generate phase plot")
        if done is None or done.key != self.context:
            return
        if done.error:
            self.status.setText(input_error(done.error))
            self.status.show()
            return
        observed, expected = self.values = done.value
        if not hasattr(self, "bars"):
            self.build_plot()
        for bar, count in zip(self.bars, observed):
            bar.set_height(count)
        self.line.set_ydata(expected)
        self.axes.set_ylim(0, max(1, observed.max(), expected.max()) * 1.08)
        self.canvas.show()
        self.canvas.draw_idle()
        QTimer.singleShot(0, self.reveal)

    def reveal(self):
        if self.values is not None:
            self.browser.one_group_scroll.ensureWidgetVisible(self.canvas, 0, 4)

    def build_plot(self):
        ax = self.axes
        x = np.arange(-90, 270, 5) + 2.5
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde3ea", linewidth=0.7)
        for crest in (0, 180):
            ax.axvline(crest, color="gray", linestyle=":", linewidth=1, zorder=0)
        self.bars = ax.bar(
            x, np.zeros(72), width=4.7, color=GROUP_BLUE, label="Observed"
        )
        (self.line,) = ax.plot(
            x,
            np.zeros(72),
            color="m",
            linewidth=1.7,
            label="Expected from valid time",
        )
        ax.set_xticks(np.arange(-90, 271, 45))
        ax.set_xlim(-90, 270)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_ylabel("Events per 5°")
        ax.set_xlabel("60 Hz interference phase (°)")
        ax.set_title("Phase locking", loc="left")
        ax.legend(
            [self.bars, self.line],
            ["Observed", "Expected from valid time"],
            loc="lower right",
            bbox_to_anchor=(1, 1),
            borderaxespad=0,
            ncol=2,
            frameon=False,
            fontsize=9,
        )

    def hover(self, event):
        if self.values is None or event.inaxes is not self.axes or event.xdata is None:
            QToolTip.hideText()
            return
        i = min(71, max(0, int((event.xdata + 90) // 5)))
        start = (i * 5 - 90) % 360
        obs, exp = self.values
        QToolTip.showText(
            self.canvas.cursor().pos(),
            f"{start}–{start + 5}° · {int(obs[i]):,} observed · {exp[i]:.2f} expected",
            self.canvas,
        )
