"""Firing-rate bins and RMS traces on the sorter's event-time axis."""
import json
from pathlib import Path

import numpy as np

from spike_review.combinato_cross_channel_overlap import time_windows
from spike_review.extended_cluster_thumbnails import source_for_sort


def recording_windows(datafile):
    """Return verified event-time windows, preserving recording pauses."""
    run_path = Path(datafile).parent.parent / 'RUN.json'
    info = json.loads(run_path.read_text(encoding='utf-8'))
    rate = float(info['sample_rate_hz'])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid sample rate')
    if 'source_sample_interval' in info:
        interval = info['source_sample_interval']
    else:
        samples = [float(seconds) * rate for seconds in info['source_interval_s']]
        if any(abs(value - round(value)) > 1e-6 for value in samples):
            raise ValueError('Source interval is not aligned to the sample grid')
        interval = [round(value) for value in samples]
    if len(interval) != 2 or interval[1] <= interval[0]:
        raise ValueError('Invalid source interval')
    units = info.get('timestamp_units', '')
    if 'HDF5 event times are ms since first retained sample' in units:
        manifest = json.loads(Path(info['input_manifest']).read_text(encoding='utf-8'))
        if (manifest['sample_rate_hz'] != rate or interval !=
                [manifest['source_sample_start'], manifest['source_sample_stop_exclusive']]):
            raise ValueError('Sorting timing does not match the shared manifest')
    else:
        origin = info.get('time_origin', '')
        sample_origin = f'milliseconds from sorting start at source sample {interval[0]}'
        seconds_origin = f'milliseconds from sorting start at source {interval[0] / rate:g} s'
        if sample_origin not in origin and seconds_origin not in origin:
            raise ValueError('The event-time origin is not documented in a supported format')
    return time_windows({'datafile': str(datafile)}, interval, rate)


def display_rate(times, windows):
    """Five-second centered event rate sampled every 500 ms, clipped to each segment."""
    times = np.sort(np.asarray(times, dtype=float))
    for start, stop in windows:
        if stop <= start:
            continue
        grid = np.append(np.arange(start, stop, 500.), stop)
        left = np.maximum(grid - 2500., start)
        right = np.minimum(grid + 2500., stop)
        counts = np.searchsorted(times, right) - np.searchsorted(times, left)
        yield grid, counts * 1000. / (right - left)


def firing_rate(times, windows):
    """Count group events in one-second bins, independently per segment."""
    times = np.asarray(times, dtype=float)
    traces = []
    for start, stop in windows:
        edges = np.arange(start, stop, 1000.0)
        edges = np.append(edges, stop)
        counts, _ = np.histogram(times[(times >= start) & (times < stop)], bins=edges)
        rates = counts / (np.diff(edges) / 1000.0)
        traces.append((edges, rates))
    return traces


def rms_trace(datafile, cancel):
    """Compute non-overlapping 100 ms RMS windows from the sorted signal."""
    source = source_for_sort(datafile)
    data = source.data
    rate = float(source.sample_rate)
    samples = round(rate * 0.1)
    if samples <= 0 or abs(samples - rate * 0.1) > 1e-6:
        raise ValueError('The sample rate does not support an exact 100 ms window')
    parts = source.parts or ({'combined_start': 0, 'combined_stop': len(data), 'time_start_ms': 0.0},)
    output = []
    for part in parts:
        start, stop = int(part['combined_start']), int(part['combined_stop'])
        count = (stop - start) // samples
        time = float(part['time_start_ms']) + (np.arange(count) + 0.5) * 100.0
        rms = np.empty(count, dtype=float)
        for first in range(0, count, 512):
            if cancel.is_set():
                return None
            last = min(first + 512, count)
            block = np.asarray(data[start + first * samples:start + last * samples], dtype=np.float64)
            block = block.reshape(-1, samples) * source.uv_per_count
            rms[first:last] = np.sqrt(np.mean(block * block, axis=1))
        output.append((time, rms))
    return output
