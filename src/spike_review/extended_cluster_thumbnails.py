"""Extract −1.5 to +1.5 ms cluster waveforms from the matching sorted input."""
from functools import cached_property
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PyQt5.QtCore import Qt, QPointF, QLineF
from PyQt5.QtGui import QImage, QPainter, QPen, QColor, QFont

MAX_TRACES=80
PRE_SAMPLES=48
POST_SAMPLES=49
SEED=20261112
from spike_review.combinato_browser.runtime import PROJECT_ROOT


def source_for_sort(datafile):
    """Return validated run metadata; reject ambiguous time origins and missing inputs."""
    comb_dir=Path(datafile).parent.parent;run=comb_dir/'RUN.json'
    if not run.is_file():raise ValueError('No run metadata for this sorting')
    info=json.loads(run.read_text(encoding='utf-8'))
    if 'trace' in info and 'uv_per_count' in info:
        return int16_source(comb_dir.parent.parent, info)
    source=Path(info.get('input',''))
    if info.get('status') not in ('complete', 'complete_with_unclustered_events'):
        raise ValueError('The sorting run is not marked complete')
    if not source.is_absolute():source=comb_dir/source
    if not source.is_file():raise ValueError(f'Missing cleaned trace {source.name}')
    transform_path = source.parent / 'PACKAGE_TRANSFORM.json'
    warning = ''
    scale = 1.0
    expected_count = None
    if transform_path.is_file():
        transform = json.loads(transform_path.read_text(encoding='utf-8'))
        if transform.get('transform') != 'clip then quantize to int16':
            raise ValueError('The restored trace has an unknown post-sorting transform')
        scale = float(transform['uv_per_count'])
        expected_count = int(transform['sample_count'])
        if not np.isfinite(scale) or scale <= 0 or expected_count <= 0:
            raise ValueError('Invalid restored trace scale or sample count')
        clipped = int(transform['clipped_samples'])
        warning = ('Restored, quantized trace; post-sorting clipping occurred.' if clipped
                   else 'Restored, quantized trace; no clipping reported.')
    if info.get('software_filter') is not False or info.get('denoise') is not False:
        raise ValueError('This sorting used filtering or denoising not represented by the saved trace')
    if 'milliseconds from sorting start' not in info.get('time_origin',''):
        raise ValueError('The saved event time origin is not documented in the expected format')
    fs=float(info['sample_rate_hz'])
    if fs!=32000:raise ValueError('This 3 ms view currently supports 32 kHz recordings')
    if 'source_sample_interval' in info:start=int(info['source_sample_interval'][0])
    elif 'source_interval_s' in info:start=round(float(info['source_interval_s'][0])*fs)
    else:raise ValueError('The sorting start sample is not documented')
    verified_length = None
    if info.get('preprocessing') and 'source_interval_s' in info:
        try:
            cleaning = json.loads(Path(info['preprocessing']).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            cleaning = {}
        stop = round(float(info['source_interval_s'][1]) * fs)
        expected_origin = f'milliseconds from sorting start at source {start / fs:g} s'
        if (cleaning.get('source_sample_interval') == [start, stop]
                and expected_origin in info.get('time_origin', '')
                and all(cleaning.get(key, info.get(key)) == info.get(key)
                        for key in ('subject', 'session', 'channel'))):
            verified_length = stop - start
    return ThumbnailSource(source, fs, start, uv_per_count=scale, warning=warning,
                           expected_archive_count=expected_count,
                           verified_legacy_length=verified_length)


def int16_source(segment_dir, info):
    spec = info.get('software_filter')
    filtered = isinstance(spec, dict) and {k:v for k,v in spec.items() if k!='scipy'} == {
        'method':'centered FIR Hamming','lowpass_hz':4000,'taps':129,
        'mask_margin_samples':64,'lower_cutoff_hz_inherited':600}
    if (spec is not False and (not filtered or not isinstance(info.get('trace'), str))) or info.get('denoise') is not False:
        raise ValueError('This sorting used filtering or denoising not represented by the saved trace')
    if 'HDF5 event times are ms since first retained sample' not in info.get('timestamp_units', ''):
        raise ValueError('The saved event time origin is not documented in the expected format')
    manifest = json.loads((segment_dir / 'MANIFEST.json').read_text(encoding='utf-8'))
    fs = float(info['sample_rate_hz'])
    start, stop = info['source_sample_interval']
    scale = float(info['uv_per_count'])
    if fs != 32000:
        raise ValueError('This 3 ms view currently supports 32 kHz recordings')
    if (fs != manifest['sample_rate_hz'] or start != manifest['source_sample_start']
            or stop != manifest['source_sample_stop_exclusive']
            or scale != manifest['uv_per_count'] or not np.isfinite(scale) or scale <= 0):
        raise ValueError('Sorting metadata does not match the saved regression residual')
    parts = tuple(manifest.get('concatenated_segments', ()))
    if parts and info.get('concatenated_segments') and tuple(info['concatenated_segments']) != parts:
        raise ValueError('Sorting segment timing does not match the saved trace manifest')
    sample_count = sum(p['combined_stop'] - p['combined_start'] for p in parts) if parts else stop-start
    trace = info['trace']
    if isinstance(trace, dict):
        source_format = trace.get('format')
        if source_format not in ('npz', 'npy'):
            raise ValueError('Unsupported cleaned input source format')
        sources = tuple(trace.get('sources', ()))
        if not sources:
            raise ValueError('No cleaned input sources are recorded for this sorting')
        if source_format == 'npy' and trace.get('assembly') != 'concatenate_in_list_order':
            raise ValueError('The cleaned NPY source assembly order is not documented')
        recorded = manifest.get('targets', {}).get(info.get('channel'), {}).get('trace_sources')
        if recorded is not None and tuple(recorded) != sources:
            raise ValueError('Cleaned input sources do not match the channel manifest')
        if len(sources) != len(parts):
            raise ValueError('Cleaned input sources do not match the saved recording segments')
        resolved = []
        previous_stop = 0
        previous_time_stop = 0.0
        for item, part in zip(sources, parts):
            begin, end = int(part['combined_start']), int(part['combined_stop'])
            time_start = float(part['time_start_ms'])
            if (item.get('format', source_format) != source_format
                    or begin != previous_stop or end <= begin
                    or int(item['sample_count']) != end - begin
                    or not np.isfinite(time_start) or time_start < previous_time_stop
                    or (begin == 0 and time_start != 0)):
                raise ValueError('Cleaned input source lengths or segment timing are invalid')
            source = Path(item['path'])
            if not source.is_absolute():
                source = PROJECT_ROOT/source
            if not source.is_file():
                raise ValueError(f'Missing cleaned trace {source.name}')
            resolved.append({**item, 'resolved_path': source})
            previous_stop = end
            previous_time_stop = time_start + (end - begin) * 1000 / fs
        expected = sum(int(item['sample_count']) for item in sources)
        if expected != sample_count:
            raise ValueError('Cleaned input source lengths do not match the saved sort time map')
        return ThumbnailSource(Path(resolved[0]['resolved_path']), fs, start,
                               uv_per_count=scale, sample_count=sample_count,
                               parts=parts, source_files=tuple(resolved),
                               source_format=source_format,
                               array_key=trace.get('array_key', 'clean_counts'))
    source = segment_dir / trace
    if not source.is_file():
        raise ValueError(f'Missing linear regression trace {source.name}')
    return ThumbnailSource(source, fs, start, uv_per_count=scale, sample_count=sample_count, parts=parts,
                           lowpass_4000=filtered)


class FilteredWindows:
    """Reproduce the 4 kHz sort on requested contiguous waveform rows only."""
    def __init__(self, data, parts):
        from scipy.signal import firwin
        self.data = data
        self.ends = np.array([p['combined_stop'] for p in parts] or [len(data)])
        self.kernel = firwin(129,4000,fs=32000).astype(np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, indices):
        ix = np.asarray(indices)
        if ix.ndim != 2 or not np.all(np.diff(ix,axis=1)==1):
            raise ValueError('Expected contiguous waveform rows')
        context = ix[:, :1] + np.arange(-64, ix.shape[1]+64)
        segment = np.searchsorted(self.ends, ix[:, :1], side='right')
        values = self.data[context.clip(0,len(self.data)-1)].astype(np.float32)
        values[(context < 0) | (np.searchsorted(self.ends, context, side='right') != segment)] = 0
        return np.array([np.convolve(row,self.kernel,'valid') for row in values],dtype=np.float32).reshape(ix.shape)


@dataclass
class ThumbnailSource:
    path: Path
    sample_rate: float
    start: int
    uv_per_count: float = 1.0
    sample_count: int | None = None
    parts: tuple = ()
    warning: str = ''
    expected_archive_count: int | None = None
    verified_legacy_length: int | None = None
    source_files: tuple = ()
    source_format: str = 'npz'
    array_key: str = 'clean_counts'
    lowpass_4000: bool = False
    verified_stamp: tuple | None = None

    @cached_property
    def data(self):
        from .chunked_voltage import FORMAT, ChunkedVoltage

        if self.source_format == FORMAT:
            return ChunkedVoltage(self.path, self.sample_count, self.sample_rate, self.verified_stamp)
        # This cache belongs to the open sorting and its thumbnail worker.
        if self.source_files:
            chunks=[]
            for item in self.source_files:
                source=Path(item['resolved_path'])
                if self.source_format == 'npy':
                    data = np.load(source, mmap_mode='r', allow_pickle=False)
                else:
                    with np.load(source, allow_pickle=False) as saved:
                        data=saved[self.array_key]
                        if (int(saved['source_sample_start']) != int(item['source_sample_start'])
                            or float(saved['sampling_rate_hz']) != self.sample_rate
                            or float(saved['uv_per_count']) != self.uv_per_count):
                            raise ValueError(f'Canonical cleaned input metadata does not match {source}')
                if (data.dtype != np.dtype('int16')
                        or data.shape != (int(item['sample_count']),)):
                    raise ValueError(f'Canonical cleaned input samples do not match {source}')
                chunks.append(data)
            data=chunks[0] if len(chunks)==1 else np.concatenate(chunks)
            if data.shape != (self.sample_count,):
                raise ValueError('Concatenated cleaned input does not match the saved sort length')
            return data
        if self.sample_count is not None:
            data = np.load(self.path, mmap_mode='r', allow_pickle=False)
            if data.dtype != np.dtype('<i2') or data.shape != (self.sample_count,):
                raise ValueError('Saved regression residual does not match the expected int16 sample count')
            return FilteredWindows(data, self.parts) if self.lowpass_4000 else data
        with np.load(self.path) as saved:
            if self.expected_archive_count is not None:
                data = saved['clean_counts']
                archive_scale = float(saved['uv_per_count'])
                if (data.dtype != np.dtype('int16') or data.shape != (self.expected_archive_count,)
                        or archive_scale != self.uv_per_count):
                    raise ValueError('Restored trace does not match its scale or sample count metadata')
            else:
                data = saved['clean_uv']
            if 'source_sample_start' in saved and 'sampling_rate_hz' in saved:
                start = int(saved['source_sample_start'])
                sample_rate = float(saved['sampling_rate_hz'])
            elif self.verified_legacy_length is not None and data.shape == (self.verified_legacy_length,):
                # Legacy archives contain only clean_uv; the run and cleaning
                # metadata jointly document the exact interval and rate.
                start = self.start
                sample_rate = self.sample_rate
            else:
                raise ValueError('Saved trace timing is not verified by its archive or run metadata')
        if data.ndim != 1:
            raise ValueError('Saved trace is not one-dimensional')
        if sample_rate != self.sample_rate or start != self.start:
            raise ValueError('Sorted input start or sample rate does not match the saved cleaned trace')
        return data


def render_group(source, items, ylim, cancel, *, return_data=False, data=None):
    """Extract and paint thumbnails off the GUI thread."""
    if cancel.is_set():
        return []
    if data is None:
        data = source.data
    fs = source.sample_rate
    offsets=np.arange(-PRE_SAMPLES,POST_SAMPLES,dtype=np.int64);result=[]
    for item in items:
        if cancel.is_set():
            return []
        times=item['times'];matches=item['matches']
        if len(times)!=len(matches):raise ValueError('Cluster match types and event times do not align')
        centers=np.rint(times*fs/1000).astype(np.int64)
        if source.parts:
            valid = np.zeros(len(times), dtype=bool)
            for part in source.parts:
                relative = np.rint((times - part['time_start_ms']) * fs / 1000).astype(np.int64)
                length = part['combined_stop'] - part['combined_start']
                use = (relative >= PRE_SAMPLES) & (relative + POST_SAMPLES <= length)
                centers[use] = part['combined_start'] + relative[use]
                valid |= use
        else:
            valid = (centers >= PRE_SAMPLES) & (centers + POST_SAMPLES <= len(data))
        centers=centers[valid];types=matches[valid]
        if not len(centers):
            result.append((item['id'], None))
            continue
        rng=np.random.default_rng(SEED+int(item['id']));selected=rng.choice(len(centers),min(MAX_TRACES,len(centers)),replace=False)
        # Collect the display sample during the same pass as the mean. A second
        # random read would restart decompression of long archived recordings.
        shown = None
        total=np.zeros(len(offsets),dtype=np.float64)
        for i in range(0, len(centers), 4096):
            if cancel.is_set():
                return []
            block = data[centers[i:i+4096, None] + offsets]
            if shown is None:
                shown = np.empty((len(selected), len(offsets)), dtype=block.dtype)
            take = (selected >= i) & (selected < i + len(block))
            shown[take] = block[selected[take] - i]
            total += block.sum(axis=0, dtype=np.float64)
        shown = shown * source.uv_per_count
        thumbnail = dict(shown=shown, shown_types=types[selected], mean=total * (source.uv_per_count/len(centers)),
                         counts=[int(np.sum(types == k)) for k in (2, 1, 0)])
        result.append((item['id'], thumbnail if return_data else render_thumbnail(thumbnail, ylim)))
    return result


def render_thumbnail(item,ylim, *, time_labels=True, manual=False):
    """Paint on a QImage, which Qt supports outside the GUI thread."""
    image = QImage(720, 360, QImage.Format_RGB32)
    image.fill(QColor("#E4F5E7") if manual else Qt.white)
    p = QPainter(image)
    try:
        p.scale(1.5, 1.5)
        p.setRenderHint(QPainter.Antialiasing,False)
        left, right, top, bottom = (4., 475., 5., 235.) if time_labels else (0., 479., 0., 239.)
        pen=QPen(QColor('#cccccc'));pen.setWidthF(.6);p.setPen(pen)
        # Half-millisecond divisions for 3 ms previews and 2 ms fallbacks.
        divisions = 6 if time_labels else 4
        for k in range(divisions + 1):
            xx = left + (right - left) * k / divisions
            p.drawLine(QPointF(xx, top), QPointF(xx, bottom))
        for k in range(5):
            yy = top + (bottom - top) * k / 4
            p.drawLine(QPointF(left, yy), QPointF(right, yy))
        low, high = (-ylim, ylim) if np.isscalar(ylim) else ylim
        low, high = int(np.floor(low)), int(np.ceil(high))
        n=item['shown'].shape[1];x=np.linspace(left,right,n);scale=(bottom-top)/(high-low)
        zero_y = bottom + low * scale
        colors={0:'#0000ff',1:'#00aaff',2:'#ff7700'}
        p.save();p.setClipRect(int(left),int(top),int(right-left),int(bottom-top))
        for row,typ in zip(item['shown'],item['shown_types']):
            p.setRenderHint(QPainter.Antialiasing, int(typ) == 0)
            color=QColor(colors.get(int(typ),'#777777'));color.setAlpha(100 if time_labels else 255);pen=QPen(color);pen.setWidthF(1.1 if int(typ) == 0 else .6);p.setPen(pen)
            # Stroking one self-overlapping antialiased path is very slow
            # for high-amplitude noise. Batch the same sample-to-sample lines.
            y = zero_y - np.asarray(row, dtype=float) * scale
            p.drawLines([QLineF(x[i], y[i], x[i+1], y[i+1]) for i in range(n-1)])
        p.restore()
        p.setFont(QFont('Arial', 10))
        p.setPen(Qt.black)
        if not manual:
            p.fillRect(5, 5, 96, 19, Qt.white)
            p.fillRect(5, int(bottom)-19, 96, 19, Qt.white)
        p.drawText(7, 19, f'{high:+d} µV')
        p.drawText(7, int(bottom)-4, f'{low:+d} µV')
        for line, (count, color) in enumerate(zip(item['counts'], ('#ff7700','#00aaff','#0000ff'))):
            if count:
                p.setPen(QColor(color))
                p.drawText(475 - p.fontMetrics().horizontalAdvance(str(count)), 19 + 17*line, str(count))
    finally:p.end()
    return image


def render_stored_group(items, ylim, cancel):
    """Render missing thumbnails from the sort's stored 2 ms waveforms."""
    result = []
    for item in items:
        if cancel.is_set():
            return []
        waves, types = item['waves'], item['matches']
        if len(waves) != len(types):
            raise ValueError('Class waveforms do not match saved sorting indices')
        if not len(waves):
            result.append((item['id'], None))
            continue
        selected = np.argsort(-types, kind='stable')
        thumbnail = dict(shown=waves[selected], shown_types=types[selected],
                         mean=np.mean(waves, axis=0),
                         counts=[int(np.sum(types == k)) for k in (2, 1, 0)])
        result.append((item['id'], render_thumbnail(thumbnail, ylim, time_labels=False)))
    return result
