"""Waveform PCA of the clusters inside the currently selected review group."""

from spike_review.combinato_browser.tasks import BackgroundJob
from spike_review.combinato_browser.messages import trace_error
import json
import hashlib
import os
import tempfile
import uuid
from pathlib import Path as FilePath

import numpy as np
from spike_review.combinato_browser.trace_windows import trace_view
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget, QInputDialog, QMessageBox
from matplotlib import colormaps
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.path import Path
from matplotlib.widgets import LassoSelector

FIT_LIMIT = 30000
PLOT_LIMIT = 20000
SEED = 20261112
MATCH_STYLES = {
    0: ("Clustered", "#0000ff"),
    1: ("Matched", "#00aaff"),
    2: ("Additional match", "#ff7700"),
}


def waveform_pca(waves, clusters, matches, mode="waveform"):
    """Fit a uniform sample and plot a group/label-stratified sample."""
    if mode not in ("wavelet", "waveform"):
        raise ValueError("Unknown PCA input")

    def features(data):
        if mode == "waveform":
            return data.astype(np.float64)
        from combinato.cluster.wave_features import WAVELET, LEVEL
        import pywt

        return (
            np.hstack(pywt.wavedec(data, WAVELET, level=LEVEL, axis=1))
            .astype(np.float32)
            .astype(np.float64)
        )

    rng = np.random.default_rng(SEED)
    if len(waves) < 2:
        raise ValueError("At least two finite waveforms are needed for PCA.")
    fit_index = rng.choice(len(waves), min(len(waves), FIT_LIMIT), replace=False)
    fit = features(waves[fit_index])
    mean = fit.mean(axis=0)
    fit -= mean
    covariance = fit.T @ fit / max(1, len(fit) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0)
    vectors = vectors[:, order]
    if vectors.shape[1] < 2 or values.sum() <= 0:
        raise ValueError("Waveforms have insufficient variation for PCA.")
    # Stable sorting preserves original row order within each group/stage,
    # so the seeded sample is unchanged without scanning all events per stratum.
    groups, stages = np.asarray(clusters), np.asarray(matches)
    rows = np.lexsort((stages, groups))
    boundaries = np.flatnonzero(
        (groups[rows[1:]] != groups[rows[:-1]]) |
        (stages[rows[1:]] != stages[rows[:-1]])
    ) + 1
    per_stratum = max(1, PLOT_LIMIT // (len(boundaries) + 1))
    selected = []
    for indexes in np.split(rows, boundaries):
        selected.append(rng.choice(indexes, min(len(indexes), per_stratum), replace=False))
    chosen = np.concatenate(selected)
    if len(chosen) > PLOT_LIMIT:
        chosen = rng.choice(chosen, PLOT_LIMIT, replace=False)
    all_scores = np.empty((len(waves), 2), dtype=np.float64)
    for start in range(0, len(waves), 8192):
        stop = min(start + 8192, len(waves))
        all_scores[start:stop] = (features(waves[start:stop]) - mean) @ vectors[:, :2]
    scores = all_scores[chosen]
    return {
        "all_scores": all_scores,
        "chosen": chosen,
        "scores": scores,
        "variance": values[:2] / values.sum(),
        "fit_count": len(fit_index),
    }


def collect_group_waveforms(backend, group):
    """Collect selected events and validate their stored category alignment."""
    manager = backend.sorting_manager
    sorting = manager.sorting
    waves, clusters, matches, times, event_ids = [], [], [], [], []
    nonfinite = 0
    for cluster in group.clusters:
        if getattr(cluster, "manual", False):
            continue
        cluster_id = int(cluster.name)
        waveforms = np.asarray(cluster.spikes)
        event_times = np.asarray(cluster.times)
        selected_class = sorting.classes == cluster_id
        event_indexes = sorting.index[selected_class]
        in_range = (event_indexes >= manager.start_idx) & (event_indexes < manager.stop_idx)
        selected_indexes = event_indexes[in_range] - manager.start_idx
        event_matches = np.asarray(sorting.matches[selected_class][in_range])
        if (
            waveforms.ndim != 2
            or len(waveforms) != len(event_times)
            or len(event_matches) != len(event_times)
        ):
            raise ValueError(
                f"Cluster {cluster_id} has inconsistent waveform, time or match arrays."
            )
        saved_times = np.asarray(manager.times[manager.sign])[selected_indexes]
        if not np.array_equal(saved_times, event_times, equal_nan=True):
            raise ValueError(f"Cluster {cluster_id} events do not match the stored event order.")
        valid = np.isfinite(waveforms).all(axis=1) & np.isfinite(event_times)
        nonfinite += int((~valid).sum())
        if valid.any():
            waves.append(waveforms[valid].astype(np.float32, copy=True))
            clusters.append(np.full(int(valid.sum()), cluster_id, dtype=np.int32))
            matches.append(event_matches[valid].astype(np.int32, copy=True))
            times.append(event_times[valid].astype(float, copy=True))
            event_ids.append(event_indexes[in_range][valid].astype(np.int64, copy=True))
    if not waves:
        raise ValueError("This group has no finite event waveforms.")
    if len({array.shape[1] for array in waves}) != 1:
        raise ValueError("Waveforms have different lengths and cannot share one PCA.")
    return {
        "waves": np.concatenate(waves),
        "clusters": np.concatenate(clusters),
        "matches": np.concatenate(matches),
        "times": np.concatenate(times),
        "event_ids": np.concatenate(event_ids),
        "group": str(group.name),
        "nonfinite": nonfinite,
    }


def collect_channel_waveforms(backend):
    """Gather every assigned group in the active polarity, including artifacts and unassigned."""
    groups = sorted(backend.sessions.groupsById.items())
    parts = []
    for gid, group in groups:
        if not any(not getattr(c, "manual", False) for c in group.clusters):
            continue
        part = collect_group_waveforms(backend, group)
        part["groups"] = np.full(len(part["waves"]), int(gid), dtype=np.int32)
        part["types"] = np.full(len(part["waves"]), int(group.group_type), dtype=np.int32)
        parts.append(part)
    if not parts:
        raise ValueError("This polarity has no finite assigned waveforms.")
    return {
        **{
            key: np.concatenate([p[key] for p in parts])
            for key in ("waves", "clusters", "matches", "times", "event_ids", "groups", "types")
        },
        "nonfinite": sum(p["nonfinite"] for p in parts),
    }


def waveform_time_axis(record, sample_count):
    """Use recorded sampling and extraction guard; never guess peak alignment."""
    try:
        if record.get("portable"):
            return np.arange(sample_count)*1000/record["rate"], "Time from waveform start (ms)"
        run = FilePath(record["datafile"]).parent.parent / "RUN.json"
        info = json.loads(run.read_text(encoding="utf-8"))
        rate = float(info["sample_rate_hz"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid sampling rate")
        guard = info.get("waveform_guard_samples")
        if (isinstance(guard, list) and len(guard) == 2
                and all(isinstance(x, int) for x in guard)
                and guard[1] - guard[0] == sample_count + 10
                and 0 <= -guard[0] - 5 < sample_count):
            origin = -guard[0] - 5
            return (np.arange(sample_count) - origin) * (1000.0 / rate), "Time from aligned peak (ms)"
        return np.arange(sample_count) * (1000.0 / rate), "Time from waveform start (ms)"
    except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        return np.arange(sample_count), "Stored waveform sample"


class PreviewWaveformExtractor:
    """Load the verified continuous input on a worker and reuse it for this sorting."""

    def __init__(self):
        self.datafile = None
        self.source = None

    def __call__(self, datafile, indices, times, matches, priority=(), *, cancel):
        from spike_review.extended_cluster_thumbnails import source_for_sort

        if self.datafile != datafile:
            self.source = datafile if hasattr(datafile,"sample_rate") else source_for_sort(datafile)
            self.datafile = datafile
        source = self.source
        rate = float(source.sample_rate)
        before, after = int(round(rate * .001)), int(round(rate * .0015))
        if before < 1 or after < 1:
            raise ValueError("Invalid waveform sampling rate")
        offsets = np.arange(-before, after + 1, 2, dtype=np.int64)
        if offsets[-1] != after:
            offsets = np.append(offsets, after)
        data = trace_view(source, cancel)
        if cancel.is_set():
            return None
        centers = np.rint(times * rate / 1000).astype(np.int64)
        if source.parts:
            valid = np.zeros(len(times), dtype=bool)
            for part in source.parts:
                relative = np.rint((times - part["time_start_ms"]) * rate / 1000).astype(np.int64)
                length = part["combined_stop"] - part["combined_start"]
                use = (relative >= before) & (relative + after < length)
                centers[use] = part["combined_start"] + relative[use]
                valid |= use
        else:
            valid = (centers >= before) & (centers + after < len(data))
        eligible = np.flatnonzero(valid)
        rng = np.random.default_rng(SEED)
        clicked = np.isin(indices[eligible], priority)
        pinned, pool = eligible[clicked], eligible[~clicked]
        count = min(len(pool), max(0, 120 - len(pinned)))
        chosen = np.concatenate((pinned, rng.choice(pool, count, replace=False)))
        # FilteredWindows requires contiguous input rows; decimate only after
        # extracting the complete window so filtered and raw sources agree.
        full_offsets = np.arange(-before, after + 1, dtype=np.int64)
        waves = data[centers[chosen, None] + full_offsets][:, offsets + before] * source.uv_per_count
        return dict(indices=indices[chosen], waves=waves, matches=matches[chosen],
                    time_ms=offsets * (1000.0 / rate), eligible=len(eligible),
                    total=len(indices), warning=source.warning)


class CompactPcaToolbar(NavigationToolbar2QT):
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems
                      if item[0] not in ("Subplots", "Customize"))


class WaveformProjectionPane(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.browser = parent
        self.setObjectName("waveformProjectionTab")
        self.job = BackgroundJob("waveform-pca")
        self.preview_job = BackgroundJob("pca-waveform-preview")
        self.preview_extract = PreviewWaveformExtractor()
        self.preview_serial = 0
        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(12)
        self.preview_timer.timeout.connect(self._poll_preview)
        self.signature = None
        self.payload = None
        self.result = None
        self.pick_map = {}
        self.displayed_group = None
        self.clicked_events = set()
        self.selected_events = np.empty(0, dtype=np.int64)
        self.lasso = None
        self._lasso_drag = False
        self._click_start = None
        self.timer = QTimer(self)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self._poll)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        refresh = QPushButton("Refresh channel")
        refresh.clicked.connect(self.refresh)
        controls.addWidget(refresh)
        self.lasso_button = QPushButton("Select region")
        self.lasso_button.setCheckable(True)
        self.lasso_button.setToolTip("Drag around events to add them to the selection; click a point to toggle it")
        self.lasso_button.toggled.connect(self._toggle_lasso)
        controls.addWidget(self.lasso_button)
        self.clear_selection = QPushButton("Clear selection")
        self.clear_selection.clicked.connect(self._clear_selection)
        controls.addWidget(self.clear_selection)
        save_selection = QPushButton("Save selection")
        save_selection.clicked.connect(self._save_selection)
        controls.addWidget(save_selection)
        load_selection = QPushButton("Load selection")
        load_selection.clicked.connect(self._load_selection)
        controls.addWidget(load_selection)
        layout.addLayout(controls)
        edits = QHBoxLayout()
        self.edit_buttons = {}
        for action, label in (("create", "Create manual cluster"), ("add", "Add to manual cluster"),
                              ("remove", "Remove from manual cluster")):
            button = QPushButton(label)
            button.setEnabled(False)
            button.clicked.connect(lambda checked=False, op=action: self._edit_events(op))
            edits.addWidget(button)
            self.edit_buttons[action] = button
        edits.addStretch()
        layout.addLayout(edits)
        self.status = QLabel("Open a sorting, select a group, then select this tab.")
        self.status.setWordWrap(False)
        self.status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout.addWidget(self.status, 0)
        self.figure = Figure(figsize=(12, 7), layout="constrained")
        self.figure.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.06)
        grid = self.figure.add_gridspec(2, 2, height_ratios=(3, 1.8))
        self.ax_clusters = self.figure.add_subplot(grid[0, 0])
        self.ax_matches = self.figure.add_subplot(grid[0, 1])
        self.ax_wave = self.figure.add_subplot(grid[1, :])
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = CompactPcaToolbar(self.canvas, self, coordinates=False)
        self.toolbar.hide()
        self.navigation_buttons = {}
        for callback, label in (("home", "Revert view"),
                                ("pan", "Pan"), ("zoom", "Zoom"), ("save_figure", "Save IMG")):
            action = self.toolbar._actions[callback]
            button = QPushButton(label)
            button.setToolTip(action.toolTip())
            button.setCheckable(action.isCheckable())
            button.setEnabled(action.isEnabled())
            button.clicked.connect(action.trigger)
            action.changed.connect(lambda action=action, button=button: button.setEnabled(action.isEnabled()))
            if action.isCheckable():
                action.toggled.connect(button.setChecked)
                action.triggered.connect(lambda checked: self.lasso_button.setChecked(False) if checked else None)
            self.navigation_buttons[callback] = button
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self._empty("Select this tab to display channel PCA.")

    def _empty(self, message, *, redraw=True):
        for axes in (self.ax_clusters, self.ax_matches, self.ax_wave):
            axes.clear()
        self.ax_clusters.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=self.ax_clusters.transAxes,
            wrap=True,
        )
        if redraw:
            self.canvas.draw_idle()

    def _in_group(self, group):
        from spike_review.combinato_browser.manual import union
        return np.isin(self.payload["event_ids"], union(group.clusters) if group is not None else [])

    def _removal_targets(self, group, ids):
        view = self.browser.listView
        rows = {i.row() for i in view.selectedIndexes()} if view.model() is group else set()
        manual = [c for c in group.clusters if c.manual]
        picked = [c for i, c in enumerate(group.clusters) if i in rows and c.manual]
        if picked:
            return [c for c in picked if np.isin(ids, c.ids).any()]
        # Without an explicit target, retain the full-subset shortcut.
        return [c for c in manual if np.isin(ids, c.ids).all()]

    def _edit_controls(self):
        group = self.browser.current_group() if self.browser.backend is not None else None
        ready = bool(group is not None and self.result is not None and len(self.selected_events))
        manual = [int(c.name) for c in group.clusters if getattr(c, "manual", False)] if group is not None else []
        selected = self.payload["event_ids"][self.selected_events] if ready else []
        for action, button in self.edit_buttons.items():
            tip = "Select events in the current group."
            allowed = ready
            if action == "remove":
                allowed = ready and bool(self._removal_targets(group, selected))
                tip = ("Remove only overlapping events from the selected manual cluster."
                       if allowed else "Select a green thumbnail and at least one of its events.")
            elif action == "add":
                allowed = ready and bool(manual)
                tip = "Include events in a green manual cluster in this group."
            button.setEnabled(allowed)
            button.setToolTip(tip)

    def _edit_events(self, action):
        if not len(self.selected_events) or self.current_signature() != self.signature:
            self.ensure_current()
            return
        ids = self.payload["event_ids"][self.selected_events].copy()
        target = None
        if action in ("add", "remove"):
            group = self.browser.current_group()
            targets = self._removal_targets(group, ids) if action == "remove" else group.clusters
            choices = [str(c.name) for c in targets if c.manual]
            if not choices:
                return
            choice = choices[0]
            if len(choices) > 1 or action == "add":
                choice, ok = QInputDialog.getItem(self, self.edit_buttons[action].text(),
                                                  "Manual cluster", choices, 0, False)
                if not ok:
                    return
            target = int(choice)
        self.browser.curation.edit_events(action, ids, target)

    def _remap_membership(self, signature):
        # Keep scores and display sampling indexed by the same detections across edits.
        backend = self.browser.backend
        sorting = backend.sorting_manager.sorting
        order = np.argsort(sorting.index)
        rows = order[np.searchsorted(sorting.index[order], self.payload["event_ids"])]
        clusters = sorting.classes[rows].astype(np.int32)
        owners = {int(c.name): g for g in backend.sessions.groupsById.values() for c in g.clusters}
        unique, inverse = np.unique(clusters, return_inverse=True)
        self.payload["clusters"] = clusters
        self.payload["groups"] = np.array([owners[c].groupId for c in unique], dtype=np.int32)[inverse]
        self.payload["types"] = np.array([owners[c].group_type for c in unique], dtype=np.int32)[inverse]
        self.signature = signature
        self._clear_selection(redraw=False)
        self.cluster_selection_changed()

    def current_signature(self):
        backend = self.browser.backend
        if backend is None or backend.sessions is None:
            return None
        return (
            id(backend),
            "wavelet",
            len(backend.sessions.manual.history),
            tuple(
                (
                    int(gid),
                    int(group.group_type),
                    tuple((int(c.name), len(c.spikes)) for c in group.clusters),
                )
                for gid, group in sorted(backend.sessions.groupsById.items())
            ),
        )

    def ensure_current(self):
        signature = self.current_signature()
        if signature is None:
            self.reset()
        elif signature != self.signature:
            if self.result is not None and self.signature and signature[0] == self.signature[0]:
                self._remap_membership(signature)
            else:
                self.refresh()
        elif self.job.busy:
            self.timer.start()
        elif self.result is not None:
            group = self.browser.current_group()
            selected = int(group.groupId) if group is not None else None
            if selected != self.displayed_group:
                self._clear_selection(redraw=False)
            self._draw()

    def cluster_selection_changed(self):
        if self.payload is None or self.result is None:
            return
        limits = [(ax.get_xlim(), ax.get_ylim()) for ax in (self.ax_clusters, self.ax_matches)]
        self._draw()
        for ax, (xlim, ylim) in zip((self.ax_clusters, self.ax_matches), limits):
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        self.canvas.draw_idle()

    def _cancel_pending(self):
        self.timer.stop()
        self.job.cancel()

    def reset(self, *, redraw=True):
        self._cancel_pending()
        self.signature = None
        self.payload = None
        self.result = None
        self.pick_map.clear()
        self.displayed_group = None
        self._clear_selection(redraw=False)
        self.lasso_button.setChecked(False)
        self.status.setText("Select this tab to compute channel PCA.")
        self._empty("Select this tab to display channel PCA.", redraw=redraw)

    def refresh(self):
        signature = self.current_signature()
        if signature is None:
            self.reset()
            return
        self._cancel_pending()
        self._clear_selection(redraw=False)
        self.lasso_button.setChecked(False)
        self.signature = signature
        self.payload = None
        self.result = None
        self.pick_map.clear()
        backend = self.browser.backend
        try:
            self.payload = collect_channel_waveforms(backend)
        except Exception as exc:
            self.status.setText(str(exc))
            self._empty("Cannot display channel PCA.")
            return
        # Allow fast jobs to finish before painting a temporary empty plot.
        QTimer.singleShot(90, lambda: self._show_pending(signature))
        self.status.setText("Computing PCA in the background…")
        self.job.submit(
            waveform_pca,
            self.payload["waves"],
            self.payload["groups"],
            self.payload["matches"],
            "wavelet",
            key=signature,
        )
        self.timer.start()

    def _show_pending(self, signature):
        if self.job.busy and self.signature == signature and self.isVisible():
            self._empty("Computing waveform PCA…")

    def _cluster_colors(self):
        ids = np.unique(self.payload["groups"])
        cmap = colormaps.get_cmap("turbo")
        return {int(cluster_id): cmap(i / max(1, len(ids) - 1)) for i, cluster_id in enumerate(ids)}

    def _poll(self):
        completion = self.job.poll()
        if completion is None:
            if not self.job.busy:
                self.timer.stop()
            return
        self.timer.stop()
        if completion.key != self.signature or completion.key != self.current_signature():
            return
        try:
            if completion.error is not None:
                raise completion.error
            self.result = completion.value
        except Exception as exc:
            self.status.setText(f"Could not compute waveform PCA: {exc}")
            self._empty("Cannot display channel PCA.")
            return
        self.status.setText(
            f"{self.browser.session.active} · PCA fit on {self.result['fit_count']:,} "
            f"of {len(self.payload['waves']):,} finite events"
        )
        self.status.setToolTip(
            f"{len(self.result['chosen']):,} dots shown; {self.payload['nonfinite']:,} "
            "nonfinite events excluded. Lasso selections include all finite events."
        )
        self._draw()

    def _draw(self, *_):
        self._edit_controls()
        if self.payload is None or self.result is None:
            return
        record = self.browser.session.record
        if record and record.get("portable"):
            from .datasets import available
            if not available(record):
                self._request_preview([],single=False)
        self.pick_map.clear()
        chosen = self.result["chosen"]
        scores = self.result["scores"]
        cluster_ids = self.payload["groups"][chosen]
        match_ids = self.payload["matches"][chosen]
        group = self.browser.current_group()
        self.displayed_group = int(group.groupId) if group is not None else None
        cluster_colors = self._cluster_colors()
        for axes in (self.ax_clusters, self.ax_matches):
            axes.clear()
        for cluster_id, color in cluster_colors.items():
            mask = cluster_ids == cluster_id
            if not mask.any():
                continue
            alpha = 0.65
            artist = self.ax_clusters.scatter(
                scores[mask, 0],
                scores[mask, 1],
                s=9,
                color=color,
                alpha=alpha,
                label=f"Group {cluster_id} · "
                + {-1: "Artifact", 0: "Unassigned", 1: "MU", 2: "SU"}.get(
                    int(self.payload["types"][chosen[mask][0]]), "Unknown"
                ),
                picker=4,
                rasterized=True,
            )
            self.pick_map[artist] = chosen[mask]
        in_group = self._in_group(group)
        selected_group = in_group[chosen]
        present = {int(value) for value in np.unique(match_ids[selected_group])}
        # Draw the numerous additional matches first so they remain underneath.
        for match_id in [2, 1, 0] + sorted(present - {0, 1, 2}):
            mask = selected_group & (match_ids == match_id)
            if not mask.any():
                continue
            label, color = MATCH_STYLES.get(match_id, (f"Other ({match_id})", "#777777"))
            artist = self.ax_matches.scatter(
                scores[mask, 0],
                scores[mask, 1],
                s=9,
                color=color,
                alpha=0.65,
                label=label,
                picker=4,
                rasterized=True,
            )
            self.pick_map[artist] = chosen[mask]
        self.highlighted = np.empty(0, dtype=np.int64)
        shown_selected = np.isin(chosen, self.selected_events)
        view = self.browser.listView
        model = view.model()
        if group is not None and model is group:
            rows = {index.row() for index in view.selectedIndexes()}
            from spike_review.combinato_browser.manual import union
            selected_clusters = [group.clusters[row] for row in rows if row < len(group.clusters)]
            matches = np.isin(self.payload["event_ids"], union(selected_clusters))
            highlighted = chosen[matches[chosen]]
            if selected_clusters and len(chosen) < len(matches):
                highlighted = np.concatenate((highlighted, np.setdiff1d(np.flatnonzero(matches), highlighted)))
            self.highlighted = highlighted
            if len(highlighted):
                for axes in (self.ax_clusters, self.ax_matches):
                    axes.scatter(*self.result["all_scores"][highlighted].T, s=65, facecolors="none", edgecolors="red",
                                 linewidths=0.9, zorder=9, label="Thumbnail")
        selected = chosen[shown_selected]
        if len(self.highlighted):
            extra = np.intersect1d(self.highlighted, self.selected_events)
            selected = np.concatenate((selected, np.setdiff1d(extra, selected)))
        for axes in (self.ax_clusters, self.ax_matches):
            if axes is self.ax_matches:
                selected = selected[in_group[selected]]
            if len(selected):
                axes.scatter(*self.result["all_scores"][selected].T, s=35, facecolors="none", edgecolors="black",
                             linewidths=0.8, zorder=10, label="Selected")
        if cluster_colors:
            self.ax_clusters.legend(fontsize=8, loc="upper right", markerscale=1.3)
        # Include labels even if the highlighted cluster has no events in a category.
        handles, labels = self.ax_matches.get_legend_handles_labels()
        if handles:
            self.ax_matches.legend(handles, labels, fontsize=8, loc="upper right", markerscale=1.3)
        variance = self.result["variance"]
        for axes, title in (
            (self.ax_clusters, "Combinato clusters by group"),
            (
                self.ax_matches,
                f"Selected group {group.name} · assignment stage" if group else "Select a group",
            ),
        ):
            axes.set(
                title=title,
                xlabel=f"PC 1 ({variance[0] * 100:.1f}%)",
                ylabel=f"PC 2 ({variance[1] * 100:.1f}%)",
            )
            axes.title.set_fontsize(10)
            axes.xaxis.label.set_size(9)
            axes.yaxis.label.set_size(9)
            axes.tick_params(labelsize=8)
            axes.grid(alpha=0.15)
        if self.lasso_button.isChecked():
            self._toggle_lasso(True)
        self.canvas.draw_idle()

    def _selection_directory(self):
        identity = str(FilePath(self.browser.opened_sort).resolve())
        digest = hashlib.sha256(identity.encode()).hexdigest()
        return self.browser.project_root / "outputs" / "combinato_pca_selections" / digest

    def _save_selection(self):
        if self.payload is None or not len(self.selected_events):
            QMessageBox.information(self, "Save selection", "Select events in a PCA plot first.")
            return
        name, ok = QInputDialog.getText(self, "Save selection", "Selection name:")
        name = name.strip()
        if not ok or not name:
            return
        ix = self.selected_events
        record = self.browser.session.record
        value = dict(version=1, name=name, sortdir=str(FilePath(self.browser.opened_sort).resolve()),
                     datafile=(record.get("run_key") if record.get("portable") else str(FilePath(record["datafile"]).resolve())),
                     event_ids=self.payload["event_ids"][ix].tolist(),
                     times_ms=self.payload["times"][ix].tolist(),
                     groups=self.payload["groups"][ix].tolist(),
                     clusters=self.payload["clusters"][ix].tolist(),
                     matches=self.payload["matches"][ix].tolist())
        temporary = None
        try:
            directory = self._selection_directory()
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as out:
                temporary = out.name
                json.dump(value, out, ensure_ascii=False, indent=2)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, directory / (uuid.uuid4().hex + ".json"))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save selection", str(exc))
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def _load_selection(self):
        if self.payload is None or self.result is None:
            QMessageBox.information(self, "Load selection", "Open the PCA view first.")
            return
        choices = []
        for path in sorted(self._selection_directory().glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("version") == 1 and isinstance(data.get("name"), str):
                    choices.append((path, data))
            except (OSError, ValueError, TypeError):
                continue
        if not choices:
            QMessageBox.information(self, "Load selection", "No saved selections for this sorting.")
            return
        labels = [f"{v['name']} · {len(v.get('event_ids', [])):,} events · {p.stem[:8]}" for p, v in choices]
        label, ok = QInputDialog.getItem(self, "Load selection", "Selection:", labels, 0, False)
        if not ok:
            return
        value = choices[labels.index(label)][1]
        try:
            record = self.browser.session.record
            if (value["sortdir"] != str(FilePath(self.browser.opened_sort).resolve()) or
                    value["datafile"] != (record.get("run_key") if record.get("portable") else str(FilePath(record["datafile"]).resolve()))):
                raise ValueError("The selection belongs to a different sorting.")
            ids = np.asarray(value["event_ids"], dtype=np.int64)
            times = np.asarray(value["times_ms"], dtype=float)
            if ids.ndim != 1 or len(ids) != len(times) or len(np.unique(ids)) != len(ids):
                raise ValueError("Invalid selection event identifiers.")
            lookup = {int(event_id): n for n, event_id in enumerate(self.payload["event_ids"])}
            indices = np.array([lookup[int(event_id)] for event_id in ids], dtype=np.int64)
            if not np.array_equal(self.payload["times"][indices], times):
                raise ValueError("Saved event times no longer match the sorting.")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            QMessageBox.warning(self, "Load selection", f"Cannot restore selection: {exc}")
            return
        self.clicked_events.clear()
        self.selected_events = indices
        self._preview_selection()
        self._draw()

    def _toggle_lasso(self, enabled):
        if self.lasso is not None:
            for selector in self.lasso:
                selector.disconnect_events()
            self.lasso = None
        if enabled:
            if self.toolbar.mode:
                for name in ("pan", "zoom"):
                    action = self.toolbar._actions[name]
                    if action.isChecked():
                        action.trigger()
            self.lasso = tuple(
                LassoSelector(ax, lambda vertices, ax=ax: self._finish_lasso(ax, vertices), button=1)
                for ax in (self.ax_clusters, self.ax_matches)
            )

    def _finish_lasso(self, axes, vertices):
        # Our release handler runs first and classifies the entire gesture.
        if self._lasso_drag:
            self._select_region(vertices, all_groups=axes is self.ax_clusters)

    def _clear_selection(self, *_args, redraw=True):
        self.preview_job.cancel()
        self.preview_timer.stop()
        self.preview_serial += 1
        self.clicked_events = set()
        self.selected_events = np.empty(0, dtype=np.int64)
        self.ax_wave.clear()
        self._edit_controls()
        if redraw:
            self._draw()

    def _select_region(self, vertices, *, all_groups=False):
        if self.payload is None or self.result is None or len(vertices) < 3:
            return
        group = self.browser.current_group()
        if not all_groups and group is None:
            return
        candidates = (np.arange(len(self.payload["groups"])) if all_groups else
                      np.flatnonzero(self._in_group(group)))
        inside = Path(vertices).contains_points(self.result["all_scores"][candidates])
        self.selected_events = np.union1d(self.selected_events, candidates[inside])
        limits = [(ax.get_xlim(), ax.get_ylim()) for ax in (self.ax_clusters, self.ax_matches)]
        self._preview_selection()
        self._draw()
        for ax, (xlim, ylim) in zip((self.ax_clusters, self.ax_matches), limits):
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        self.canvas.draw_idle()

    def _preview_selection(self):
        self._request_preview(self.selected_events, single=False)

    def _request_preview(self, selected, *, single):
        self.preview_job.cancel()
        self.preview_timer.stop()
        self.preview_serial += 1
        axes = self.ax_wave
        axes.clear()
        from .datasets import available
        current = self.browser.session.record
        if current and not available(current):
            axes.set_facecolor("#eeeeee")
            axes.text(.5,.5,"Preview requires a verified trace.\n"+current["source_ref"]["name"],
                      transform=axes.transAxes,ha="center",va="center")
            self.canvas.draw_idle()
            return
        axes.set_facecolor("white")
        if not len(selected):
            axes.text(.5, .5, "No events in selected region", transform=axes.transAxes,
                      ha="center", va="center")
            self.canvas.draw_idle()
            return
        record = self.browser.session.record
        if record is None:
            axes.text(.5, .5, "Continuous signal unavailable", transform=axes.transAxes,
                      ha="center", va="center")
            self.canvas.draw_idle()
            return
        selected = np.asarray(selected, dtype=np.int64).copy()
        groups = len(np.unique(self.payload["groups"][selected]))
        title = f"Selected: {len(selected):,} events · {groups} group(s)"
        if single:
            idx = selected[0]
            match = int(self.payload["matches"][idx])
            match_name = MATCH_STYLES.get(match, (f"Other ({match})", "#777777"))[0]
            title = (f"Group {self.payload['groups'][idx]} · cluster {self.payload['clusters'][idx]} · "
                     f"{match_name} · stored time {self.payload['times'][idx]:.3f} ms")
        axes.set_title(title + " · loading waveforms…", fontsize=10)
        self.preview_job.submit(self.preview_extract, record.get("source",record["datafile"]), selected,
                                self.payload["times"][selected].copy(),
                                self.payload["matches"][selected].copy(), tuple(self.clicked_events),
                                key=(self.preview_serial, title, single), cancellable=True)
        self.preview_timer.start()
        self.canvas.draw_idle()

    def _poll_preview(self):
        completion = self.preview_job.poll()
        if completion is None:
            if not self.preview_job.busy:
                self.preview_timer.stop()
            return
        self.preview_timer.stop()
        serial, title, single = completion.key
        if serial != self.preview_serial:
            return
        axes = self.ax_wave
        axes.clear()
        if completion.error is not None:
            axes.set_title(title, fontsize=10)
            axes.text(.5, .5, "Extended waveform preview unavailable.\n"
                      + trace_error(completion.error) + "\nYour PCA selection is still active.",
                      transform=axes.transAxes, ha="center", va="center", wrap=True, fontsize=9)
            self.canvas.draw_idle()
            return
        result = completion.value
        if result is None:
            return
        if not len(result["waves"]):
            axes.set_title(title, fontsize=10)
            axes.text(.5, .5, "No complete waveform windows.\nSelect events farther from a recording edge or gap.",
                      transform=axes.transAxes, ha="center", va="center")
            self.canvas.draw_idle()
            return
        for match_id in (2, 1, 0):
            for wave in result["waves"][result["matches"] == match_id]:
                axes.plot(result["time_ms"], wave, color=MATCH_STYLES[match_id][1],
                          alpha=.3 if not single else .9,
                          lw=(1.1 if match_id == 0 else .6) + (0 if single else .5))
        for wave in result["waves"][~np.isin(result["matches"], [0, 1, 2])]:
            axes.plot(result["time_ms"], wave, color="#777777", alpha=.3,
                      lw=.6 if single else 1.1)
        shown = len(result["waves"])
        suffix = f" · showing {shown:,} waveform(s)"
        excluded = result["total"] - result["eligible"]
        if excluded:
            suffix += f" · {excluded:,} near boundary/gap excluded"
        if result["warning"]:
            suffix += f" · {result['warning']}"
        axes.set(title=title + suffix, xlabel="Time from saved detection (ms)", ylabel="Voltage (µV)")
        axes.set_xlim(-1, 1.5)
        axes.title.set_fontsize(10)
        axes.xaxis.label.set_size(9)
        axes.yaxis.label.set_size(9)
        axes.tick_params(labelsize=8)
        axes.grid(alpha=.15)
        self.canvas.draw_idle()

    def _on_press(self, event):
        self._click_start = None
        if (event.button == 1 and not self.toolbar.mode and
                event.inaxes in (self.ax_clusters, self.ax_matches)):
            self._click_start = (event.inaxes, event.x, event.y, False)

    def _on_motion(self, event):
        if self._click_start is not None:
            axes, x, y, dragged = self._click_start
            dragged |= (event.x - x) ** 2 + (event.y - y) ** 2 > 25
            self._click_start = (axes, x, y, dragged)

    def _on_release(self, event):
        self._on_motion(event)
        start, self._click_start = self._click_start, None
        self._lasso_drag = start is not None and start[3] and event.button == 1
        if (start is None or self._lasso_drag or event.button != 1 or event.inaxes is not start[0]
                or self.payload is None or self.result is None):
            return
        chosen = self.result["chosen"]
        mask = np.ones(len(chosen), dtype=bool)
        if event.inaxes is self.ax_matches:
            group = self.browser.current_group()
            if group is None:
                return
            mask = self._in_group(group)[chosen]
        candidates = chosen[mask]
        if len(self.highlighted):
            candidates = np.concatenate((candidates, np.setdiff1d(self.highlighted, candidates)))
        if not len(candidates):
            return
        pixels = event.inaxes.transData.transform(self.result["all_scores"][candidates])
        distances = np.sum((pixels - [event.x, event.y]) ** 2, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > 36:
            return
        index = int(candidates[nearest])
        # Let the lasso finish processing the release before redrawing its axes.
        QTimer.singleShot(0, lambda: self._toggle_event(index))

    def _toggle_event(self, index):
        if self.payload is None or self.result is None or index >= len(self.payload["groups"]):
            return
        if index in self.selected_events:
            self.clicked_events.discard(index)
            self.selected_events = self.selected_events[self.selected_events != index]
        else:
            self.clicked_events.add(index)
            self.selected_events = np.union1d(self.selected_events, [index])
        self._preview_selection()
        self.cluster_selection_changed()

    def close_worker(self):
        self._cancel_pending()
        self.job.close()
        self.preview_job.cancel()
        self.preview_timer.stop()
        self.preview_job.close()
