"""Read-only, packet-timed overview of the original Neuralynx wire."""
import json
import re
from pathlib import Path

import numpy as np
from spike_review.combinato_browser.trace_windows import trace_view
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget, QHBoxLayout, QPushButton, QScrollArea, QSizePolicy

from .tasks import BackgroundJob

HEADER = 16384
PACKET = np.dtype([("time", "<u8"), ("channel", "<u4"), ("rate", "<u4"),
                   ("valid", "<u4"), ("samples", "<i2", 512)])


def header(path):
    with path.open("rb") as stream:
        lines = stream.read(HEADER).rstrip(b"\0").decode("latin1").splitlines()
    return {k: v.strip().strip('"') for k, v in
            (line[1:].partition(" ")[::2] for line in lines if line.startswith("-"))}


def reference(path, h):
    value = h.get("ReferenceChannel", "Unknown")
    match = re.fullmatch(r"AD Channel (\d+)", value)
    if match and int(match[1]) != int(h["ADChannel"]):
        names = set()
        for other in path.parent.glob("*.ncs"):
            candidate = header(other)
            if (candidate.get("SessionUUID") == h["SessionUUID"]
                    and int(candidate.get("ADChannel", -1)) == int(match[1])):
                names.add(candidate["AcqEntName"])
        if len(names) == 1:
            return f"{value} [{names.pop()}]"
    return value


def sources(root, record):
    if record.get("portable"):
        from ..datasets import stamp
        if not record.get("raw_verified") or stamp(record["raw"])!=record["raw_verified"]:
            raise ValueError("Attach a verified raw NCS recording")
        return [record["raw"]]
    channel = record["channel"]
    run = Path(record["datafile"]).parents[1] / "RUN.json"
    info = json.loads(run.read_text(encoding="utf-8")) if run.exists() else {}
    parts = info.get("concatenated_segments") or [{}]
    paths = []
    for part in parts:
        folder = root / "raw_neural" / record["subject"] / part.get("source_session", record["session"])
        tag = part.get("segment", "")
        if not tag.startswith("run_"):
            tag = record["version"][1].split(" / ")[0]
        suffix = {"run_unsuffixed": "", "run_0001": "_0001"}.get(tag, r"(?:_\d+)?")
        matches = [p for p in folder.glob("*.ncs") if re.fullmatch(re.escape(channel) + suffix, p.stem)]
        if len(matches) != 1:
            raise ValueError(f"No unique raw NCS file for {channel} in {folder.name}")
        if matches[0] not in paths:
            paths.append(matches[0])
    return paths


def overview(root, record, *, cancel):
    traces, zeros, refs, rms_traces = [], [], [], []
    bipolar = record.get("bipolar_channels")
    if bipolar:
        left_record = {**record, "channel": bipolar[0]}
        right_record = {**record, "channel": bipolar[1]}
        left_paths, right_paths = sources(root, left_record), sources(root, right_record)
        if len(left_paths) != len(right_paths):
            raise ValueError("Bipolar source recordings do not match")
        pairs = zip(left_paths, right_paths)
    else:
        pairs = ((path, None) for path in sources(root, record))
    origin = None
    for path, other in pairs:
        h = header(path)
        if (h["FileType"] != "NCS" or int(h["RecordSize"]) != PACKET.itemsize
                or h["AcqEntName"] != (bipolar[0] if bipolar else record["channel"])
                or (path.stat().st_size - HEADER) % PACKET.itemsize):
            raise ValueError(f"Invalid NCS source {path.name}")
        refs.append((bipolar[0] + ": " if bipolar else "") + (h.get("ReferenceChannel","Unknown") if record.get("portable") else reference(path, h)))
        fs = int(h["SamplingFrequency"])
        scale = float(h["ADBitVolts"]) * 1e6 * {"True": -1, "False": 1}[h["InputInverted"]]
        packets = np.memmap(path, mode="r", offset=HEADER, dtype=PACKET)
        partner = None
        if other is not None:
            h2 = header(other)
            if (h2.get("AcqEntName") != bipolar[1] or h2.get("FileType") != "NCS"
                    or int(h2["RecordSize"]) != PACKET.itemsize
                    or (other.stat().st_size - HEADER) % PACKET.itemsize):
                raise ValueError("Invalid partner raw source")
            partner = np.memmap(other, mode="r", offset=HEADER, dtype=PACKET)
            if (len(partner) != len(packets) or np.any(partner["time"] != packets["time"])
                    or np.any(partner["valid"] != packets["valid"])
                    or np.any(partner["rate"] != packets["rate"])):
                raise ValueError("Bipolar source packet timing does not match")
            scale2 = float(h2["ADBitVolts"]) * 1e6 * {"True": -1, "False": 1}[h2["InputInverted"]]
            refs.append(bipolar[1] + ": " + reference(other, h2))
        valid = packets["valid"]
        times = packets["time"].astype(np.int64)
        if (not len(times) or fs <= 0 or np.any(valid > 512) or np.any(packets["rate"] != fs)
                or int(h["ADMaxValue"]) != 32767):
            raise ValueError(f"Unexpected packet metadata in {path.name}")
        if origin is None:
            origin = int(times[0])
        gaps = np.diff(times) - valid[:-1] * (1e6 / fs)
        if np.any(gaps < -1):
            raise ValueError(f"Overlapping packets in {path.name}")
        bounds = np.r_[0, np.flatnonzero(gaps > 1) + 1, len(times)]
        # Preserve both extrema per display bin. Scan all valid samples for flags.
        width = 5 * max(1, int(np.ceil(valid.sum() / 3000)))
        for start, stop in zip(bounds[:-1], bounds[1:]):
            offset = (int(times[start]) - origin) / 1e6
            points = []
            zero_runs = []
            rms_points = []
            for i in range(start, stop, 8192):
                if cancel.is_set():
                    return
                block = packets[i:min(stop, i+8192)]
                samples = block["samples"]
                if np.all(block["valid"] == 512):
                    raw = samples.ravel()
                else:
                    raw = samples[np.arange(512) < block["valid"][:, None]]
                if not len(raw):
                    continue
                # A 10 ms dropout contains at least two consecutive probes.
                # Always inspect boundary zeros for runs continuing across blocks.
                raw_zero = raw == 0
                if partner is not None:
                    paired = partner[i:min(stop, i+8192)]["samples"]
                    paired = paired.ravel() if np.all(block["valid"] == 512) else paired[np.arange(512) < block["valid"][:, None]]
                    raw_zero |= paired == 0
                    volts = (raw.astype(np.float64) * scale - paired.astype(np.float64) * scale2) / 2
                else:
                    volts = raw.astype(np.float64) * scale
                probes = raw_zero[::max(1, int(.005 * fs))]
                if raw_zero[0] or raw_zero[-1] or np.any(probes[:-1] & probes[1:]):
                    runs = np.flatnonzero(np.diff(raw_zero, prepend=False, append=False)).reshape(-1, 2)
                else:
                    runs = np.empty((0, 2), dtype=int)
                keep = ((runs[:, 0] == 0) | (runs[:, 1] == len(raw))
                        | (runs[:, 1] - runs[:, 0] >= .010 * fs))
                for a, b in runs[keep] / fs + offset:
                    if zero_runs and abs(zero_runs[-1][1] - a) < 0.5 / fs:
                        zero_runs[-1][1] = b
                    else:
                        zero_runs.append([a, b])
                bins = np.arange(0, len(raw), width)
                low = np.minimum.reduceat(volts, bins)
                high = np.maximum.reduceat(volts, bins)
                points.append((offset + bins/fs, low, high))
                counts = np.diff(np.append(bins, len(volts)))
                rms = np.sqrt(np.add.reduceat(volts * volts, bins) / counts)
                rms_points.append((offset + (bins + counts/2)/fs, rms))
                offset += len(raw)/fs
            zeros.extend((a,b) for a,b in zero_runs if b-a >= .010 - .5/fs)
            if points:
                x, lo, hi = np.concatenate(points, axis=1)
                traces.append((np.repeat(x, 2), np.column_stack((lo, hi)).ravel()))
                rms_traces.append(np.concatenate(rms_points, axis=1))
    if not traces:
        raise ValueError("No valid raw samples")
    ref = " · ".join(dict.fromkeys(refs))
    if bipolar:
        ref += "\nBipolar: (first − second) / 2; each wire references the other. Events cannot be localized to either wire."
    return ref, traces, zeros, rms_traces


def selected_overview(root, record, *, cancel):
    from spike_review.extended_cluster_thumbnails import source_for_sort, FilteredWindows
    from spike_review.combinato_mask_regions import open_mask, masked_intervals
    source = source_for_sort(record["datafile"])
    data = trace_view(source, cancel)
    rate = float(source.sample_rate)
    parts = source.parts or ({"combined_start": 0, "combined_stop": len(data), "time_start_ms": 0.0},)
    opened = open_mask(record["datafile"])
    mask = opened[0] if opened is not None else None
    excluded = masked_intervals(record["datafile"], cancel) if opened is not None else None
    output = []
    for part in parts:
        begin, end = int(part["combined_start"]), int(part["combined_stop"])
        width = max(1, round(rate * 2), int(np.ceil((end-begin)/1200)))
        xs, ys = [], []
        for start in range(begin, end, width):
            if cancel.is_set():
                return None
            stop = min(start + width, end)
            if isinstance(data, FilteredWindows):
                block = data[np.arange(start, stop, dtype=np.int64)[None, :]][0]
            else:
                block = np.asarray(data[start:stop])
            valid = mask[start:stop] if mask is not None else np.ones(len(block), dtype=bool)
            values = block[valid].astype(np.float64) * source.uv_per_count
            xs.append((part["time_start_ms"] + (start-begin + (stop-start)/2)*1000/rate) / 60000)
            ys.append(np.sqrt(np.mean(values * values)) if len(values) else np.nan)
        output.append((np.array(xs), np.array(ys)))
    ref = "Reference unavailable"
    try:
        bipolar = record.get("bipolar_channels")
        channels = (bipolar[0], bipolar[1]) if bipolar else (record["channel"],)
        refs = []
        for channel in channels:
            for path in sources(root, {**record, "channel": channel}):
                item = (channel + ": " if bipolar else "") + reference(path, header(path))
                if item not in refs:
                    refs.append(item)
        ref = " · ".join(refs)
        if bipolar:
            ref += "\nBipolar: (first − second) / 2; each wire references the other. Events cannot be localized to either wire."
    except (OSError, ValueError, KeyError):
        pass
    return ref, output, excluded, source.warning


def moving_rms(data, mask, start, stop, rate, scale, cancel):
    """Compute 100 ms windows on each segment's own 10 ms grid."""
    hop = round(rate / 100)
    if hop < 1 or hop * 100 != rate:
        raise ValueError("Sampling rate does not support 10 ms steps")
    n = (stop - start) // hop
    if n < 10:
        raise ValueError("Segment too short for a 100 ms RMS window")
    energy, count = np.empty(n), np.empty(n)
    for offset in range(0, n, 4000):
        if cancel.is_set():
            return
        end = min(offset + 4000, n)
        region = slice(start + offset * hop, start + end * hop)
        wave = np.asarray(data[region], dtype=float).reshape(-1, hop) * scale
        valid = np.isfinite(wave)
        if mask is not None:
            valid &= mask[region].reshape(-1, hop)
        count[offset:end] = valid.sum(axis=1)
        energy[offset:end] = np.where(valid, wave * wave, 0).sum(axis=1)
    samples = np.convolve(count, np.ones(10), "valid")
    power = np.convolve(energy, np.ones(10), "valid")
    return np.sqrt(
        np.divide(
            power, samples, out=np.full_like(samples, np.nan), where=samples >= 8 * hop
        )
    )


def calculate_plot(record, *, cancel):
    from spike_review.extended_cluster_thumbnails import source_for_sort, FilteredWindows
    from spike_review.combinato_mask_regions import masked_intervals, open_mask
    from spike_review.mask_io import load_mask
    from .methods import manifest_for, mask_rows, segment_map

    if record.get("portable"):
        from ..datasets import available, mask_data, mask_intervals
        if not available(record):
            raise ValueError("Refresh to verify the cleaned trace")
        source,parts,rows=record["source"],record["parts"],[]
        mask=mask_data(record)
        excluded=mask_intervals(record,cancel=cancel)
    else:
        run, manifest, path = manifest_for(record)
        parts = segment_map(run, manifest)
        rows = mask_rows(manifest.get("targets", {}).get(record["channel"], {}))
        source = source_for_sort(record["datafile"])
    data = trace_view(source, cancel)
    notes = [source.warning] if source.warning else []
    if isinstance(data, FilteredWindows):
        data = data.data
        notes.append("Residual before the final low-pass filter.")
    if len(data) != parts[-1]["combined_stop"]:
        raise ValueError("Trace length differs from the saved segment map")
    if not record.get("portable"):
        opened = open_mask(record["datafile"])
        mask = opened[0] if opened is not None else None
        excluded = masked_intervals(record["datafile"], cancel) if opened is not None else None
    if rows:
        joint = source.path.parent.parent / "joint_valid.h5"
        if joint.is_file():
            mask = load_mask(joint)
            if len(mask) != len(data):
                raise ValueError("Regression input mask length mismatch")
            notes.append("Uses the pre-RMS validity mask.")
        elif mask is not None:
            notes.append(
                "Only the final mask is available. Excluded peaks may be absent."
            )
    if mask is None:
        notes.append("No validity mask available.")
    traces = []
    for i, part in enumerate(parts):
        rms = moving_rms(
            data,
            mask,
            part["combined_start"],
            part["combined_stop"],
            source.sample_rate,
            source.uv_per_count,
            cancel,
        )
        if cancel.is_set():
            return
        x = (part["time_start_ms"] + 50 + np.arange(len(rms)) * 10) / 60000
        limit = rows[i].get("threshold_uv") if len(rows) == len(parts) else None
        traces.append((x, rms, limit))
    if not any(np.isfinite(y).any() for _, y, _ in traces):
        raise ValueError("No complete RMS windows with at least 80% valid samples")
    return traces, excluded, " ".join(notes)


def text_label():
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return label


class RecordingInfo(QWidget):
    def __init__(self, browser):
        super().__init__(browser)
        from .methods import describe
        self.describe = getattr(browser, "describe_recording", describe)
        self.root = browser.project_root
        self.key = None
        self.job = BackgroundJob("recording-info")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 12, 18, 14)
        self.label = text_label()
        layout.addWidget(self.label)
        columns = QHBoxLayout()
        columns.setSpacing(28)
        self.sections = []
        for count in (3, 5):
            column = QVBoxLayout()
            column.setSpacing(4)
            slots = []
            for i in range(count):
                title, body = text_label(), text_label()
                font = title.font()
                font.setBold(True)
                font.setPointSizeF(font.pointSizeF() + 1)
                title.setFont(font)
                title.setContentsMargins(0, 6, 0, 0)
                column.addWidget(title)
                column.addWidget(body)
                slots.append((title, body))
            column.addStretch()
            columns.addLayout(column, 1)
            self.sections.append(slots)
        layout.addLayout(columns)
        controls = QHBoxLayout()
        self.toggle = QPushButton("Processing details")
        self.toggle.setCheckable(True)
        self.button = QPushButton("Calculate RMS over time")
        self.button.clicked.connect(self.calculate)
        controls.addWidget(self.toggle)
        controls.addStretch()
        self.raw_button = QPushButton("Original voltage")
        self.raw_button.setToolTip("Requires a matching NCS file and verified packet clock.")
        self.raw_button.clicked.connect(self.show_raw)
        controls.addWidget(self.raw_button)
        controls.addWidget(self.button)
        layout.addLayout(controls)
        self.details = text_label()
        self.details.setTextFormat(Qt.RichText)
        self.toggle.toggled.connect(self.details.setVisible)
        layout.addWidget(self.details)
        self.status = text_label()
        layout.addWidget(self.status)
        self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.canvas.setMinimumHeight(300)
        self.canvas.setMaximumHeight(550)
        layout.addWidget(self.canvas, 1)
        layout.addStretch()
        self.reset()

    def reset(self):
        self.timer.stop()
        self.job.cancel()
        self.key = None
        self.canvas.hide()
        self.canvas.figure.clear()
        self.button.setEnabled(False)
        self.raw_button.setEnabled(False)
        self.toggle.setChecked(False)
        self.toggle.setEnabled(False)
        self.details.hide()
        self.status.clear()
        self.label.setText("Open a recording.")
        for column in self.sections:
            for title, body in column:
                title.hide()
                body.hide()

    def show_record(self, record):
        if self.key == record["datafile"]:
            return
        self.reset()
        self.key = record["datafile"]
        self.record = dict(record)
        self.label.setText("Reading processing metadata…")
        self.job.submit(
            self.describe, self.root, self.record, key=(self.key, "info"), cancellable=True
        )
        self.timer.start(75)

    def show_raw(self):
        self.button.setEnabled(False)
        self.raw_button.setEnabled(False)
        self.canvas.hide()
        self.canvas.figure.clear()
        self.status.setText("Reading original voltage…")
        self.job.submit(overview,self.root,self.record,key=(self.key,"raw"),cancellable=True)
        self.timer.start(100)

    def calculate(self):
        self.canvas.hide()
        self.canvas.figure.clear()
        self.button.setEnabled(False)
        self.raw_button.setEnabled(False)
        self.status.setText("Calculating RMS in 100 ms windows…")
        self.job.submit(
            calculate_plot, self.record, key=(self.key, "plot"), cancellable=True
        )
        self.timer.start(100)

    def poll(self):
        from html import escape
        from .messages import trace_error

        done = self.job.poll()
        if done is None:
            return
        self.timer.stop()
        if done.key[0] != self.key:
            return
        from ..datasets import available
        self.button.setEnabled(available(self.record))
        self.button.setToolTip("" if available(self.record) else self.record["trace_status"])
        self.raw_button.setEnabled(bool(self.record.get("raw_verified")))
        if done.key[1]=="raw":
            if done.error:
                self.status.setText("Original recording unavailable. "+trace_error(done.error))
                return
            ref,traces,zeros,_=done.value
            ax=self.canvas.figure.subplots()
            for x,y in traces:
                ax.plot(x,y,color="#234865",lw=.6)
            for start,end in zeros:
                ax.axvspan(start,end,color="orange",alpha=.25)
            ax.set(xlabel="Seconds from first raw packet",ylabel="Original voltage (µV)")
            self.status.setText(ref+" · Orange indicates zero runs of at least 10 ms.")
            self.canvas.show()
            self.canvas.draw_idle()
            return
        if done.key[1] == "info":
            if done.error:
                self.label.setText(
                    "Recording information unavailable. " + trace_error(done.error)
                )
                return
            left, right, details = done.value
            self.label.setText(
                "  ·  ".join(
                    self.record[k] for k in ("subject", "session", "channel", "run")
                )
            )
            for slots, items in zip(self.sections, (left, right)):
                for (title, body), (name, text) in zip(slots, items):
                    title.setText(name)
                    body.setText(text)
                    title.show()
                    body.show()
                    if "regression" in name:
                        body.setToolTip(
                            "\n".join(v for v in details if "Predictors" in v)
                        )
            self.details.setText(
                "<br>".join(escape(v).replace("/", "/&#8203;") for v in details)
            )
            self.toggle.setEnabled(True)
            return
        if done.error:
            self.status.setText("RMS unavailable. " + trace_error(done.error))
            return
        traces, excluded, notes = done.value
        self.status.setText("100 ms RMS · 10 ms step · ≥80% valid. " + notes)
        ax = self.canvas.figure.subplots()
        handles = []
        for x, y, limit in traces:
            ax.plot(x, y, color="#234865", lw=0.65)
            if limit is not None:
                ax.hlines(limit, x[0], x[-1], color="#bd491b", ls="--", lw=1.3)
        if any(t is not None for _, _, t in traces):
            handles.append(
                Line2D([], [], color="#bd491b", ls="--", label="RMS threshold")
            )
        if excluded is not None and len(excluded):
            ax.broken_barh(
                [(a / 60000, (b - a) / 60000) for a, b in excluded],
                (0, 1),
                transform=ax.get_xaxis_transform(),
                facecolors="#7e57c2",
                edgecolors="none",
                alpha=0.35,
            )
            handles.append(Patch(color="#7e57c2", alpha=0.35, label="Saved exclusions"))
        if handles:
            ax.legend(handles=handles, loc="upper right")
        ax.set(xlabel="Time from sorting start (min)", ylabel="RMS (µV)")
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
        self.canvas.show()
        self.canvas.draw_idle()
