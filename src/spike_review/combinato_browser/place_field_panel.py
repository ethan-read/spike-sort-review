"""Show where the current group fired: movement, 3D rate map, projections."""

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..movement import calculate, occupancy_key
from ..place_fields import AXES, GRID, POOL_SIZE, VOXEL_SIZE, project
from .messages import input_error
from .tasks import BackgroundJob

BLUE = "#16537e"
WALL = "#e5ecf6"
RATES = colormaps["YlGnBu_r"].with_extremes(bad="black")
VOXELS_PER_METER = 1 / 0.3048
AXIS_LABELS = {"x": (180, 200, 0), "y": (380, 90, 0), "z": (375, -10, 35)}


def path_by_second(positions: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Mean position per second, broken where nothing usable was recorded."""
    second = np.arange(len(positions)) // 1000
    count = np.bincount(second, weights=usable)
    totals = [np.bincount(second, weights=axis * usable) for axis in positions.T]
    return np.where(count > 0, totals / np.maximum(1, count), np.nan)


class PlaceFieldPanel(QWidget):
    def __init__(self, browser):
        super().__init__(browser)
        self.browser = browser
        self.job = BackgroundJob("place-fields")
        self.cache = {}
        self.key = self.times = self.result = None
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.poll)
        self.session_box = QComboBox()
        self.session_box.setToolTip("This recording spans several behavior sessions.")
        self.session_box.currentIndexChanged.connect(self.ensure_current)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        controls = QHBoxLayout()
        controls.addWidget(self.session_box)
        controls.addWidget(self.status, 1)
        self.figure = Figure(figsize=(12, 8), facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)
        self.reset()

    def bind(self, record):
        self.reset()
        sessions = record.get("behavior") or []
        self.session_box.blockSignals(True)
        self.session_box.clear()
        for session in sessions:
            self.session_box.addItem(session["recording"], session)
        self.session_box.blockSignals(False)
        self.session_box.setVisible(len(sessions) > 1)

    def reset(self):
        self.job.cancel()
        self.timer.stop()
        self.key = self.times = self.result = None
        self._empty("Select a group to see where it fired.")

    def close(self):
        self.reset()
        self.job.close()
        return super().close()

    def _empty(self, message):
        self.status.setText(message)
        self.figure.clear()
        self.canvas.draw_idle()

    def ensure_current(self, *_):
        group = self.browser.current_group()
        session = self.session_box.currentData()
        if group is None or session is None or not len(group.times):
            self.reset()
            if session is None:
                self._empty("No movement data for this recording.")
            elif group is not None:
                self._empty("This group has no events.")
            return
        try:
            inputs = occupancy_key(self.browser.session.record, session)
        except OSError as exc:
            self.reset()
            self._empty(input_error(exc))
            return
        key = (self.browser.opened_sort, group.groupId, inputs)
        if key == self.key and group.times is self.times:
            return
        self.key, self.times, self.result = key, group.times, None
        self._empty("Pairing spikes with positions…")
        self.job.submit(
            calculate,
            self.browser.session.record.copy(),
            session,
            np.array(group.times, copy=True),
            self.cache,
            key=key,
            cancellable=True,
        )
        self.timer.start()

    def poll(self):
        done = self.job.poll()
        if done is None and self.job.busy:
            return
        self.timer.stop()
        if done is None or done.key != self.key:
            return
        if done.error:
            self._empty(input_error(done.error))
            return
        self.result = done.value
        self.draw(*done.value)

    def draw(self, occupancy, firing):
        self.status.setText(
            f"{len(firing.spikes):,} spikes paired with a position · "
            f"{firing.outside:,} outside usable movement time"
        )
        self.figure.clear()
        grid = self.figure.add_gridspec(
            2, 2, left=0.02, right=0.97, bottom=0.02, top=0.95, wspace=0.08, hspace=0.12,
            height_ratios=(1.2, 1),
        )
        movement = self._pool(grid[0, :], "Movement and spikes", zoom=1.8)
        rate_map = self._pool(grid[1, 0], "Firing rate map", zoom=1.45)
        movement.plot(
            *path_by_second(occupancy.positions, occupancy.usable),
            color="grey",
            linewidth=0.15,
            clip_on=False,
        )
        movement.scatter(
            *firing.spikes.T,
            s=np.clip(10_000 / max(1, len(firing.spikes)), 3, 15),
            color=BLUE,
            alpha=0.5,
            linewidths=0,
            rasterized=True,
            clip_on=False,
        )
        fired = np.argwhere(firing.smooth_rate > 0)
        rates = firing.smooth_rate[tuple(fired.T)]
        relative = rates / rates.max(initial=1e-12)
        rate_map.scatter(
            *(fired.T + 0.5) * VOXEL_SIZE,
            s=45,
            marker="s",
            c=RATES(relative, alpha=relative**2),
            linewidths=0,
            depthshade=False,
            clip_on=False,
        )
        self._colorbar(
            rate_map.inset_axes((0.62, 0.86, 0.36, 0.03)),
            Normalize(0, rates.max(initial=1e-12)),
        )
        self._projections(grid[1, 1], firing.smooth_rate, occupancy.smooth_dwell > 0)
        self.canvas.draw_idle()

    def _pool(self, position, title, zoom):
        axes = self.figure.add_subplot(position, projection="3d", computed_zorder=True)
        axes.set_title(title, fontsize=11)
        axes.view_init(elev=28, azim=68)
        axes.set_box_aspect(POOL_SIZE, zoom=zoom)
        for name, size in zip(AXES, POOL_SIZE):
            axis = getattr(axes, f"{name}axis")
            getattr(axes, f"set_{name}lim")(0, size)
            axis.set_ticks(np.arange(0, size + 1, VOXEL_SIZE), labels=[])
            axis.set_pane_color(WALL)
            axis.line.set_color(WALL)
            axis._axinfo["grid"].update(color="white", linewidth=0.5)
            axis._axinfo["tick"].update(inward_factor=0, outward_factor=0)
        for name, place in AXIS_LABELS.items():
            axes.text(*place, name, fontsize=10, ha="center", va="center")
        return axes

    def _colorbar(self, axes, norm):
        colorbar = self.figure.colorbar(
            ScalarMappable(norm, RATES), cax=axes, orientation="horizontal"
        )
        colorbar.locator = MaxNLocator(4)
        colorbar.update_ticks()
        axes.xaxis.set_ticks_position("top")
        axes.tick_params(labelsize=9)
        axes.set_ylabel("Hz", rotation=0, ha="right", va="center")

    def _projections(self, position, rates, visited):
        x, y, z = GRID
        # One shared voxel scale keeps the three views aligned at any window size.
        page = self.figure.add_subplot(position)
        page.set(xlim=(-1, z + x + 2), ylim=(-2, y + z + 6), aspect="equal")
        page.axis("off")
        views = (
            ((z + 1, y + 1, x, z), project(rates, visited, 1).T, "", ""),
            ((0, 0, z, y), project(rates, visited, 0), "z", "y"),
            ((z + 1, 0, x, y), project(rates, visited, 2).T, "x", ""),
        )
        values = np.concatenate([image.ravel() for _, image, _, _ in views])
        norm = Normalize(np.nanmin(values), np.nanmax(values))
        for bounds, image, xlabel, ylabel in views:
            axes = page.inset_axes(bounds, transform=page.transData)
            axes.imshow(
                image, cmap=RATES, norm=norm, interpolation="nearest", aspect="auto"
            )
            axes.set(xticks=[], yticks=[], xlabel=xlabel, ylabel=ylabel)
        page.plot([z - VOXELS_PER_METER, z], [y + 1.5] * 2, color="black")
        page.text(z, y + 2, "1 m", ha="right", va="bottom", fontsize=9)
        bar = page.inset_axes(
            (z + 1 + x / 2, y + z + 2, x / 2, 1), transform=page.transData
        )
        self._colorbar(bar, norm)
        bar.set_title("Projected firing rate", fontsize=11)
