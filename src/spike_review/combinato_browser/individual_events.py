"""Read-only, packet-clock checked single-event trace browser."""
import re
from concurrent.futures import CancelledError
from zipfile import BadZipFile
import numpy as np
from PyQt5.QtCore import QEvent, QTimer
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox, QSpinBox
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from .tasks import BackgroundJob
from .wire_means import _clock_key, _peer_path
from .trace_windows import ArchiveWindows, _source_length
from spike_review.extended_cluster_thumbnails import source_for_sort


def extract_event(record, records, channels, time, cancel, cache=None):
    """Read one complete 8 ms window from verified matching sort inputs."""
    # Owned by one serial worker, replaced when the sorting or wires change.
    if cache is None:
        cache = {}
    def clock(item):
        key = ('clock', item['datafile'])
        if key not in cache:
            cache[key] = _clock_key(item)
        return cache[key]
    target_clock = clock(record)
    # Show the actual selected processing and, when unique, a spectral comparison.
    candidates = {}
    from ..datasets import wires
    portable = record.get("portable")
    peers = wires(record, records) if portable else {}
    for r in ([] if portable else records):
        if ((r['subject'], r['session'], r['segment'], r['channel']) ==
            (record['subject'], record['session'], record['segment'], record['channel'])
            and 'spectral' in r['version'][1].lower()
            and not any(s in r['version'][1].lower() for s in ('blocked', 'regression', 'lrr'))):
            candidates[r['run_key']] = r
    methods = [('Current: ' + (record['run'] if portable else record['version'][1]), record)]
    matches = []
    for r in candidates.values():
        if r['run_key'] == record['run_key']:
            continue
        try:
            if clock(r) == target_clock:
                matches.append(r)
        except (ValueError, OSError, KeyError, TypeError):
            pass
    current_is_spectral = ('spectral' in record['version'][1].lower() and not any(
        s in record['version'][1].lower() for s in ('blocked', 'regression', 'lrr')))
    if len(matches) == 1 and not current_is_spectral:
        methods.insert(0, ('Spectral interpolation', matches[0]))
    warnings = []
    if len(matches) > 1 and not current_is_spectral:
        warnings.append('Spectral comparison unavailable: multiple matching runs.')
    rate = float(target_clock[2])
    half = round(rate * .004)
    offsets = np.arange(-half, half + 1)
    result = {}
    for label, base in methods:
        for channel in channels:
            if cancel.is_set():
                raise CancelledError()
            try:
                path = peers[channel]['datafile'] if portable else _peer_path(base, channel)
                if not path:
                    raise ValueError('trace input missing')
                peer = peers[channel] if portable else dict(base, channel=channel, datafile=path)
                if clock(peer) != target_clock:
                    raise ValueError('packet clock or retained interval differs')
                if path not in cache:
                    source = peer['source'] if portable else source_for_sort(path)
                    cache[path] = source, _source_length(source)
                source, length = cache[path]
                parts = source.parts or ({'combined_start': 0, 'combined_stop': length, 'time_start_ms': 0.0},)
                sample = None
                for part_index, p in enumerate(parts):
                    start, stop = int(p['combined_start']), int(p['combined_stop'])
                    relative = round((time - float(p['time_start_ms'])) * rate / 1000)
                    if 0 <= relative < stop - start:
                        sample = start + relative
                        if sample - half < start or sample + half >= stop:
                            raise ValueError('8 ms window crosses a segment boundary')
                        break
                if sample is None:
                    raise ValueError('event falls outside retained segments')
                # FilteredWindows expects a row of indices, not a slice.
                if source.source_files:
                    # Avoid inflating and concatenating unrelated segments.
                    slot = ('segment', path)
                    if slot not in cache or cache[slot][0] != part_index:
                        cache.pop(slot, None)
                        file = source.source_files[part_index]['resolved_path']
                        if source.source_format == 'npy':
                            data = np.load(file, mmap_mode='r', allow_pickle=False)
                        else:
                            data = ArchiveWindows(file, source.array_key, stop - start)
                        cache[slot] = part_index, data
                    data = cache[slot][1]
                    if isinstance(data, ArchiveWindows):
                        values = data.window(relative - half, relative + half + 1, cancel)
                    else:
                        values = data[relative + offsets]
                elif source.sample_count is None:
                    slot = ('archive', path)
                    if slot not in cache:
                        key = 'clean_counts' if source.expected_archive_count is not None else 'clean_uv'
                        cache[slot] = ArchiveWindows(source.path, key, length)
                    values = cache[slot].window(sample - half, sample + half + 1, cancel)
                else:
                    values = source.data[(sample + offsets)[None, :]]
                wave = np.asarray(values, dtype=float).reshape(-1)
                if not np.all(np.isfinite(wave)):
                    raise ValueError('trace contains nonfinite samples')
                wave = wave * source.uv_per_count
                wave -= np.median(wave[:max(1, round(rate * .001))])
                result[(label, channel)] = wave
                if source.warning:
                    warnings.append(f'{label} {channel}: {source.warning}')
            except (ValueError, OSError, KeyError, TypeError, IndexError, BadZipFile, EOFError) as exc:
                warnings.append(f'{label} {channel}: {exc}')
    return offsets * 1000 / rate, methods, result, warnings


class IndividualEvents(QWidget):
    def __init__(self, browser):
        super().__init__(browser)
        self.browser = browser
        self.job = BackgroundJob('individual-events')
        self.cache_key = None
        self.cache = {}
        self.key = None
        self.times = np.array([])
        self.timer = QTimer(self)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self.poll)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.scope = QComboBox()
        self.remove_event = QPushButton("Remove event from cluster")
        self.remove_event.setEnabled(False)
        self.remove_event.setToolTip("Select a manual cluster to remove the displayed event.")
        self.remove_event.clicked.connect(self._remove)
        self.scope.currentIndexChanged.connect(self._choose_scope)
        self.prev = QPushButton('Previous event')
        self.next = QPushButton('Next event')
        self.number = QSpinBox()
        self.number.setMinimum(1)
        self.number.setKeyboardTracking(False)
        self.wires = [QComboBox(), QComboBox()]
        for widget in (self.prev, self.number, self.next, QLabel('Additional wires:'), *self.wires):
            controls.addWidget(widget)
        controls.addStretch()
        layout.addLayout(controls)
        edits = QHBoxLayout()
        edits.addWidget(self.scope)
        edits.addWidget(self.remove_event)
        edits.addStretch()
        layout.addLayout(edits)
        self.status = QLabel('Select a populated group.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.figure = Figure(figsize=(10, 5), layout=None)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("resize_event", self._fit_wire_labels)
        layout.addWidget(self.canvas, 1)
        for control in (self.number, self.scope, *self.wires):
            control.installEventFilter(self)
        self.prev.clicked.connect(lambda: self.number.setValue(self.number.value() - 1))
        self.next.clicked.connect(lambda: self.number.setValue(self.number.value() + 1))
        self.number.valueChanged.connect(self.request)
        for wire in self.wires:
            wire.currentIndexChanged.connect(self.request)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def _choose_scope(self, *_):
        self._set_events(1)
        self.request()

    def _set_events(self, position):
        self.remove_event.setEnabled(False)
        cid = self.scope.currentData()
        self.times, self.ids = self.events.get(cid, (np.array([]), None))
        self.number.blockSignals(True)
        self.number.setMaximum(max(1, len(self.times)))
        self.number.setValue(min(position, self.number.maximum()))
        self.number.blockSignals(False)

    def _remove(self):
        cid = self.scope.currentData()
        if cid is None or not self.remove_event.isEnabled():
            return
        group = self.browser.current_group()
        i = self.number.value() - 1
        if group is None or (self.browser.opened_sort, group.groupId) != self.key[:2]:
            return
        cluster = next((c for c in group.clusters if c.manual and int(c.name) == cid), None)
        if cluster is None or not np.array_equal(cluster.ids, self.ids):
            self.refresh_context()
            return
        self.browser.curation.edit_events("remove", [int(self.ids[i])], cid)

    def refresh_context(self):
        from .manual import event_digest
        target = self.browser.overlap.target()
        clusters = self.browser.current_group().clusters if target else []
        manual = [c for c in clusters if c.manual]
        automatic = [c for c in clusters if not c.manual]
        key = None if target is None else (
            target[0]['sortdir'], target[1]['id'], target[3],
            tuple((int(c.name), event_digest(c.ids)) for c in manual + automatic))
        if key == self.key:
            return
        same = bool(key and self.key and key[:2] == self.key[:2])
        previous = self.scope.currentData() if same else None
        position = self.number.value() if same else 1
        self.job.cancel()
        self.timer.stop()
        self.key = key
        self.figure.clear()
        self.canvas.draw_idle()
        self.events = {None: (np.sort(target[2]), None)} if target else {}
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem("Whole group")
        for c in manual:
            cid = int(c.name)
            # Manual clusters are stored in stable time order, including ties.
            self.events[cid] = (np.asarray(c.times).copy(), c.ids.copy())
            self.scope.addItem(f"Manual cluster {cid} ({len(c.ids)})", cid)
        for c in automatic:
            cid = int(c.name)
            # Native clusters are read-only. Only editable scopes carry detection IDs.
            self.events[cid] = (np.sort(c.times), None)
            self.scope.addItem(f"Automatic cluster {cid} ({len(c.times)})", cid)
        if previous in self.events and previous is not None:
            self.scope.setCurrentIndex(self.scope.findData(previous))
        elif manual and len(self.browser.current_group().clusters) == 1:
            self.scope.setCurrentIndex(1)
        self.scope.blockSignals(False)
        self.scope.setEnabled(bool(clusters))
        self._set_events(position if previous == self.scope.currentData() else 1)
        if same:
            return
        for widget in self.wires:
            widget.blockSignals(True)
        for wire in self.wires:
            wire.clear()
        if target is not None:
            record = target[0]
            match = re.fullmatch(r'(.+?)(\d+)', record['channel'])
            channels = set()
            if match:
                for r in self.browser.navigation.records:
                    if (r['subject'], r['session'], r['segment'], r['run'], r['category']) == (record['subject'], record['session'], record['segment'], record['run'], record['category']):
                        if re.fullmatch(re.escape(match.group(1)) + r'\d+', r['channel'], re.I) and r['channel'] != record['channel']:
                            channels.add(r['channel'])
            channels = sorted(channels, key=lambda c: int(re.search(r'\d+$', c).group()))
            if record.get("portable"):
                from ..datasets import wires
                channels=sorted(set(wires(record,self.browser.navigation.records))-{record["channel"]})
                for i,wire in enumerate(self.wires):
                    wire.setEnabled(i<len(channels))
                    wire.setToolTip("" if i<len(channels) else "Requires another verified trace with a shared clock")
            for i, wire in enumerate(self.wires):
                wire.addItem('None')
                wire.addItems(channels)
                if len(channels) > i:
                    wire.setCurrentIndex(i + 1)
        for widget in [self.number, *self.wires]:
            widget.blockSignals(False)
        self.status.setText('Select a populated group.' if target is None else 'Open this tab to load the first event.')
        if self.browser.tabWidget.currentWidget() is self:
            self.request()

    def request(self, *_):
        self.remove_event.setEnabled(False)
        if self.key is None or not len(self.times) or self.browser.tabWidget.currentWidget() is not self:
            return
        target = self.browser.overlap.target()
        if target is None:
            return
        i = self.number.value() - 1
        self.prev.setEnabled(i > 0)
        self.next.setEnabled(i + 1 < len(self.times))
        channels = list(dict.fromkeys([target[0]['channel']] + [w.currentText() for w in self.wires if w.currentText() != 'None']))
        key = (target[0]['run_key'], tuple(channels))
        if key != self.cache_key:
            self.cache_key = key
            self.cache = {}
            self.record = target[0].copy()
            self.records = [r.copy() for r in self.browser.navigation.records
                            if self.record.get('portable') or (r['session'] == self.record['session'] and r['channel'] == self.record['channel'])]
        self.status.setText(f'Loading event {i + 1:,} of {len(self.times):,}…')
        from functools import partial
        self.job.submit(partial(extract_event, cache=self.cache), self.record, self.records, channels, float(self.times[i]), key=(self.key, i, tuple(channels)), cancellable=True)
        self.timer.start()

    def _fit_wire_labels(self, event=None):
        if not self.figure.axes or self.figure.bbox.width <= 0:
            return
        axis = self.figure.axes[0].yaxis
        renderer = self.canvas.get_renderer()
        width = max((t.get_window_extent(renderer).width for t in axis.get_ticklabels()), default=0)
        padding = renderer.points_to_pixels(axis.get_tick_padding() + 8)
        left = min(.75, (width + padding) / self.figure.bbox.width)
        self.figure.subplots_adjust(left=left, right=.99, bottom=.14, top=.89, wspace=.06)

    def poll(self):
        done = self.job.poll()
        if done is None:
            return
        self.timer.stop()
        if done.error:
            self.figure.clear()
            self.canvas.draw_idle()
            self.status.setText(f'Event unavailable: {done.error}')
            return
        time, methods, traces, warnings = done.value
        channels = done.key[2]
        signature = (tuple(label for label, _ in methods), channels)
        new_plot = not self.figure.axes or signature != self.plot_key
        if new_plot:
            self.figure.clear()
            self.plot_key = signature
            axes = self.figure.subplots(1, len(methods), squeeze=False, sharey=True)[0]
            self.lines = {}
            for ax, (label, _) in zip(axes, methods):
                for j, channel in enumerate(channels):
                    self.lines[label, channel], = ax.plot([], [], color='#0051c7' if j == 0 else '#404a55', lw=1)
                ax.axvline(0, color='gray', ls=':', lw=.8)
                ax.set_title(label)
                ax.set_xlabel('Time from detection (ms)')
                ax.set_xlim(-4, 4)
                ax.grid(axis='x', alpha=.15)
        offset = max(1., 1.25 * max((np.ptp(v) for v in traces.values()), default=1.))
        levels = np.arange(len(channels)-1, -1, -1) * offset
        low, high = -.5 * offset, levels[0] + .5 * offset
        for key, line in self.lines.items():
            if key in traces:
                y = traces[key] + levels[channels.index(key[1])]
                line.set_data(time, y)
                low, high = min(low, y.min()), max(high, y.max())
            else:
                line.set_data([], [])
        ax = self.figure.axes[0]
        ax.set_yticks(levels, channels)
        ax.set_ylim(low - .05 * offset, high + .05 * offset)
        if new_plot:
            self._fit_wire_labels()
        self.canvas.draw_idle()
        self.remove_event.setEnabled(self.ids is not None and
                                     (methods[-1][0], channels[0]) in traces)
        self.status.setText(f'Event {done.key[1]+1:,} of {len(self.times):,} · detection {self.times[done.key[1]]/1000:.3f} s · baseline: first 1 ms · raw view not yet available.' + ('  ' + ' | '.join(warnings) if warnings else ''))

    def bind(self, record):
        self.reset()

    def reset(self):
        self.remove_event.setEnabled(False)
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.blockSignals(False)
        self.events = {}
        self.ids = None
        self.job.cancel()
        self.timer.stop()
        self.cache_key = None
        self.cache = {}
        self.key = None
        self.times = np.array([])
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.setText('Select a populated group.')

    def close(self):
        self.reset()
        self.job.close()
