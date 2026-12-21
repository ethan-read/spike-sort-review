"""Map saved extraction-exclusion masks to the sorter's event-time axis."""
import json
from pathlib import Path

import numpy as np

from spike_review.mask_io import load_mask


def open_mask(datafile):
    """Open a validated boolean mask and its event-time segment mapping."""
    run_path = Path(datafile).parent.parent / 'RUN.json'
    if not run_path.is_file():
        return None
    info = json.loads(run_path.read_text(encoding='utf-8'))
    if not info.get('mask'):
        return None
    if ('HDF5 event times are ms since first retained sample' not in info.get('timestamp_units', '')
            or not info.get('input_manifest')):
        raise ValueError('The mask timing is not documented in a supported format.')
    manifest_path = Path(info['input_manifest'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    rate = float(info['sample_rate_hz'])
    start, stop = info['source_sample_interval']
    if (not np.isfinite(rate) or rate <= 0 or rate != float(manifest['sample_rate_hz'])
            or [start, stop] != [manifest['source_sample_start'], manifest['source_sample_stop_exclusive']]):
        raise ValueError('Mask timing does not match the sorting manifest.')
    parts = info.get('concatenated_segments') or manifest.get('concatenated_segments')
    if info.get('concatenated_segments') and manifest.get('concatenated_segments'):
        if info['concatenated_segments'] != manifest['concatenated_segments']:
            raise ValueError('Mask segment timing does not match the sorting manifest.')
    if not parts:
        parts = [{'combined_start': 0, 'combined_stop': stop - start, 'time_start_ms': 0.0}]
    if len(parts) == 1 and manifest.get('concatenated_segments') is None:
        part = parts[0]
        if (part.get('combined_start') != 0 or part.get('combined_stop') != stop - start
                or part.get('time_start_ms') != 0 or part.get('source_sample_start', start) != start):
            raise ValueError('Mask segment does not match the sorting interval.')
    mask = load_mask(manifest_path.parent / info['mask'])
    if mask.dtype != np.bool_ or mask.ndim != 1:
        raise ValueError('Saved mask is not a one-dimensional boolean array.')
    expected_start = 0
    previous_stop_ms = 0.0
    for part in parts:
        begin = int(part['combined_start'])
        end = int(part['combined_stop'])
        time_start = float(part['time_start_ms'])
        if begin != expected_start or end <= begin or not np.isfinite(time_start) or time_start < previous_stop_ms:
            raise ValueError('Mask segment boundaries are invalid.')
        if end > len(mask):
            raise ValueError('Mask length does not match the sorting segments.')
        expected_start = end
        previous_stop_ms = time_start + (end - begin) * 1000 / rate
    if mask.shape != (expected_start,):
        raise ValueError('Saved mask is not a boolean array matching the sorting.')
    return mask, parts, rate


def masked_intervals(datafile, cancel):
    """Return excluded intervals in event-time milliseconds, or None if no mask is saved."""
    opened = open_mask(datafile)
    if opened is None:
        return None
    mask, parts, rate = opened
    expected_start = 0
    previous_stop_ms = 0.0
    result = []
    for part in parts:
        begin = int(part['combined_start'])
        end = int(part['combined_stop'])
        time_start = float(part['time_start_ms'])
        if begin != expected_start or end <= begin or not np.isfinite(time_start) or time_start < previous_stop_ms:
            raise ValueError('Mask segment boundaries are invalid.')
        if end > len(mask):
            raise ValueError('Mask length does not match the sorting segments.')
        spans = []
        for offset in range(begin, end, 2_000_000):
            if cancel.is_set():
                return None
            chunk = np.logical_not(mask[offset:min(offset + 2_000_000, end)])
            changes = np.flatnonzero(chunk[1:] != chunk[:-1]) + offset + 1
            boundaries = np.concatenate(([offset] if chunk[0] else [], changes,
                                         [offset + len(chunk)] if chunk[-1] else []))
            for left, right in boundaries.reshape(-1, 2):
                left, right = int(left), int(right)
                if spans and spans[-1][1] == left:
                    spans[-1] = (spans[-1][0], right)
                else:
                    spans.append((left, right))
        for left, right in spans:
            result.append((time_start + (left - begin) * 1000 / rate,
                           time_start + (right - begin) * 1000 / rate))
        expected_start = end
        previous_stop_ms = time_start + (end - begin) * 1000 / rate
    if mask.shape != (expected_start,):
        raise ValueError('Saved mask is not a boolean array matching the sorting.')
    return np.asarray(result, dtype=float).reshape(-1, 2)
