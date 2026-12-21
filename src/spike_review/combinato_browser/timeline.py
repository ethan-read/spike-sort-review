"""Timeline feature: owns its state and updates the browser widgets."""

from pathlib import Path
from .tasks import BackgroundJob
from .messages import input_error
import numpy as np
from matplotlib.collections import PolyCollection
from spike_review.combinato_mask_regions import masked_intervals
from spike_review.combinato_rate_trace import recording_windows, firing_rate, display_rate
from .calculations import autocorrelogram

GROUP_BLUE = "#1b5f9b"


def style_group_lines(figure):
    # Combinato resets the series colors whenever a cluster is highlighted.
    for line in (*figure.meanAx.lines, *figure.overTimeAx.lines):
        if line.get_color() == "b":
            line.set_color(GROUP_BLUE)
    if figure.thresholds is not None and figure.overTimeAx.lines:
        figure.overTimeAx.lines[-1].set_color("m")


def fano_factor(rate_traces):
    """Variance/mean of event counts in complete, nonoverlapping 1 s bins."""
    counts = []
    for edges, rates in rate_traces:
        lengths = np.diff(edges)
        complete = np.isclose(lengths, 1000.0, rtol=0, atol=1e-6)
        counts.extend(np.asarray(rates)[complete])  # 1 s rate equals count
    counts = np.asarray(counts, dtype=float)
    if len(counts) < 2 or not np.isfinite(counts).all() or counts.mean() <= 0:
        return None
    return float(counts.var() / counts.mean())


class TimelineController:
    def __init__(self, browser):
        self.browser = browser
        self.job = BackgroundJob("exclusion-mask")
        self.intervals = None
        self.cache = {}
        self.windows = []

    def change_acg_range(self, *_):
        if (
            self.browser.backend is None
            or self.browser.tabWidget.currentWidget() is not self.browser.oneGroupTab
        ):
            return
        group = self.browser.backend.sessions.groupsByName.get(
            self.browser.groupComboBox.currentText()
        )
        if group is not None:
            self.draw_autocorrelogram(group)
            self.browser.groupOverviewFigure.draw_idle()

    def draw_autocorrelogram(self, group):
        axes = self.browser.groupOverviewFigure.cumSpikeAx
        axes.clear()
        max_lag, bin_ms = self.browser.acg_range.currentData()
        counts = autocorrelogram(group.times, max_lag, bin_ms)
        if bin_ms == 1:
            axes.stairs(counts, np.arange(len(counts) + 1), color=GROUP_BLUE)
            for lag in np.arange(16.7, 200, 16.7):
                axes.axvline(lag, color="gray", linestyle=":", linewidth=0.8, alpha=0.5, zorder=0)
            axes.set_xlabel("Lag (ms)")
            axes.set_ylabel("Spike pairs / 1 ms")
            axes.set_xlim(0, 200)
        else:
            axes.stairs(counts, np.arange(len(counts) + 1) * bin_ms / 1000, color=GROUP_BLUE)
            axes.set_xlabel("Lag (s)")
            axes.set_ylabel("Spike pairs / 200 ms" if bin_ms == 200 else "Spike pairs / 1 s")
            axes.set_xlim(0, max_lag / 1000)
        self.label_overview()

    def label_overview(self):
        """Restore corner labels after upstream clears the Matplotlib axes."""
        overview = self.browser.groupOverviewFigure
        specs = (
            (overview.isiAx, "Inter-spike intervals", "ms"),
            (overview.cumSpikeAx, "Autocorrelogram", None),
            (overview.maxDistrAx, "Distribution of amplitudes", "µV"),
            (overview.overTimeAx, "Amplitude over time", "min"),
        )
        old_labels = {
            "Inter-spike intervals",
            "Cumulative spike count",
            "Distr. of amplitudes",
            "Amplitude over time",
            "ms",
            "min",
            "µV",
        }
        for axes, title, unit in specs:
            for label in tuple(axes.texts):
                if label.get_gid() == "overview-label" or label.get_text() in old_labels:
                    label.remove()
            axes.text(
                1,
                1,
                title,
                transform=axes.transAxes,
                ha="right",
                va="top",
                backgroundcolor="white",
                fontsize=9,
                zorder=10,
                gid="overview-label",
            )
            if unit:
                axes.text(
                    1,
                    0,
                    unit,
                    transform=axes.transAxes,
                    ha="right",
                    va="bottom",
                    backgroundcolor="white",
                    fontsize=9,
                    zorder=10,
                    gid="overview-label",
                )
        overview.overTimeAx.text(
            0,
            1,
            "µV",
            transform=overview.overTimeAx.transAxes,
            ha="left",
            va="top",
            backgroundcolor="white",
            fontsize=9,
            zorder=10,
            gid="overview-label",
        )

    def cancel(self):
        self.job.cancel()
        self.timer.stop()

    def bind(self, record):
        self.load_mask(record)
        self.load_rate(record)

    def reset(self):
        self.cancel()
        self.cache.clear()
        self.intervals = None
        self.windows = []

    def close(self):
        self.reset()
        self.job.close()

    def load_mask(self, record):
        self.cancel()
        self.intervals = None
        key = record["datafile"]
        if record.get("portable"):
            from ..datasets import mask_intervals
            self.browser.mask_status.show()
            if not record.get("mask_verified"):
                self.browser.mask_status.setText("No verified exclusion mask. Exclusions cannot be shaded.")
                return
            self.browser.mask_status.setText("Loading exclusion mask…")
            self.job.submit(mask_intervals,record,key=key,cancellable=True)
            self.timer.start()
            return
        if key in self.cache:
            self.intervals, message = self.cache[key]
            self.browser.mask_status.setText(message)
            self.browser.mask_status.setVisible(bool(message))
            return
        self.browser.mask_status.setText("Loading saved exclusion mask…")
        self.browser.mask_status.show()
        self.job.submit(masked_intervals, key, key=key, cancellable=True)
        self.timer.start()

    def poll(self):
        completion = self.job.poll()
        if completion is None:
            if not self.job.busy:
                self.timer.stop()
            return
        key = completion.key
        self.timer.stop()
        try:
            if completion.error is not None:
                raise completion.error
            intervals = completion.value
            message = "No saved exclusion mask. Excluded intervals cannot be shaded." if intervals is None else ""
        except Exception as exc:
            intervals = None
            message = f"Exclusion mask unavailable: {input_error(exc)} Check the mask and run metadata."

        if intervals is not None:
            self.cache[key] = (intervals, message)
        if (
            self.browser.backend is None
            or str(Path(self.browser.backend.folder) / self.browser.backend.datafile) != key
        ):
            return
        self.intervals = intervals
        self.browser.mask_status.setText(message)
        self.browser.mask_status.setVisible(bool(message))
        if self.browser.tabWidget.currentWidget() is self.browser.oneGroupTab:
            self.draw_mask()
            self.draw_rate()
            self.browser.groupOverviewFigure.draw_idle()

    def draw_mask(self):
        axes = self.browser.groupOverviewFigure.overTimeAx
        for collection in tuple(axes.collections):
            if collection.get_label() == "saved-exclusion-mask":
                collection.remove()
        if self.intervals is None or not len(self.intervals):
            return
        intervals = (self.intervals - self.browser.groupOverviewFigure.startTime) / 60000.0
        vertices = np.empty((len(intervals), 4, 2), dtype=float)
        vertices[:, :, 0] = intervals[:, [0, 0, 1, 1]]
        vertices[:, :, 1] = (0, 1, 1, 0)
        shading = PolyCollection(
            vertices,
            facecolors="#e7a449",
            edgecolors="none",
            alpha=0.16,
            zorder=0,
            transform=axes.get_xaxis_transform(),
            label="saved-exclusion-mask",
        )
        axes.add_collection(shading, autolim=False)
        axes.set_title("Shaded: excluded by mask", loc="left", fontsize=9, color="#806536")

    def load_rate(self, record):
        try:
            from ..datasets import windows
            self.windows = windows(record) if record.get("portable") else recording_windows(record["datafile"])
            if not self.windows:
                self.browser.rate_status.show()
                self.browser.rate_status.setText("Rates and Fano need recording intervals.")
                return
            self.browser.rate_status.hide()
        except Exception as exc:
            self.windows = []
            self.browser.rate_status.show()
            self.browser.rate_status.setText(
                f"Firing-rate timing unavailable: {input_error(exc)} Check RUN.json and the recording interval."
            )

    def draw_rate(self):
        axes = self.browser.rate_axes
        axes.clear()
        axes.set_title("Firing rate")
        if self.windows:
            axes.set_title("5 s moving average every 0.5 s\nIncluding excluded time",
                           loc="right", fontsize=9, color=GROUP_BLUE)
        if self.intervals is not None and len(self.intervals):
            axes.set_title("Shaded: excluded by mask", loc="left", fontsize=9, color="#806536")
        axes.set_xlabel("Time (min)")
        axes.set_ylabel("Firing rate (events/s)", color=GROUP_BLUE)
        axes.tick_params(axis="y", colors=GROUP_BLUE)
        traces = []
        if self.browser.backend is not None and self.windows:
            group = self.browser.backend.sessions.groupsByName.get(
                self.browser.groupComboBox.currentText()
            )
            if group is not None:
                origin = self.browser.groupOverviewFigure.startTime
                traces = firing_rate(group.times, self.windows)
                for grid, values in display_rate(group.times, self.windows):
                    axes.plot((grid - origin) / 60000, values, color=GROUP_BLUE, linewidth=.85)
                axes.set_ylim(bottom=0)
                if self.intervals is not None and len(self.intervals):
                    intervals = (self.intervals - origin) / 60000
                    vertices = np.empty((len(intervals), 4, 2), dtype=float)
                    vertices[:, :, 0] = intervals[:, [0, 0, 1, 1]]
                    vertices[:, :, 1] = (0, 1, 1, 0)
                    axes.add_collection(
                        PolyCollection(
                            vertices,
                            facecolors="#e7a449",
                            edgecolors="none",
                            alpha=0.16,
                            zorder=0,
                            transform=axes.get_xaxis_transform(),
                        ),
                        autolim=False,
                    )
                axes.set_xlim(self.browser.groupOverviewFigure.overTimeAx.get_xlim())
        factor = fano_factor(traces)
        label = f"Fano (1 s): {factor:.2f}" if factor is not None else "Fano (1 s): unavailable"
        self.browser.groupOverviewFigure.overTimeAx.set_title(label, loc="center", fontsize=10)
        self.browser.rate_canvas.draw_idle()
