"""On-demand, clock-aligned cross-channel group coincidence screening."""
from pathlib import Path
from concurrent.futures import CancelledError
import hashlib
import json
import os
import re
import tempfile

import h5py
import numpy as np

WINDOW_MS = 1.0
SHIFTS_MS = (-2000, -1000, -500, -100, 100, 500, 1000, 2000)
REVIEW_FRACTION = 0.5
REVIEW_MIN_MATCHES = 10


def matches(a, b, tolerance=WINDOW_MS):
    """Maximum one-to-one matches for sorted time trains within tolerance."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if delta < -tolerance:
            j += 1
        elif delta > tolerance:
            i += 1
        else:
            total += 1
            i += 1
            j += 1
    return total


from spike_review.combinato_browser.runtime import PROJECT_ROOT


def cleaning_source(cleaning):
    source = Path(cleaning['source'])
    return source if source.is_absolute() else PROJECT_ROOT / source


def metadata(record):
    if record.get("portable"):
        if not record["clock"]:
            raise ValueError("No verified packet clock")
        return record["clock"], [0, record["parts"][-1]["combined_stop"]], record["rate"], [record["manifest"]]
    run_path = Path(record['datafile']).parent.parent / 'RUN.json'
    info = json.loads(run_path.read_text(encoding='utf-8'))
    rate = info['sample_rate_hz']
    if 'source_sample_interval' in info:
        interval = info['source_sample_interval']
    else:
        seconds = info['source_interval_s']
        samples = [float(value) * rate for value in seconds]
        if any(abs(value - round(value)) > 1e-6 for value in samples):
            raise ValueError('Sorting interval is not aligned to the source sample grid.')
        interval = [int(round(value)) for value in samples]
    timing_files = [run_path]
    manifest = info.get('input_manifest')
    if manifest and 'HDF5 event times are ms since first retained sample' in info.get('timestamp_units', ''):
        manifest_path = Path(manifest)
        if not manifest_path.is_file():
            raise ValueError('The shared packet-clock manifest is unavailable.')
        shared = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (interval != [shared['source_sample_start'], shared['source_sample_stop_exclusive']]
                or rate != shared['sample_rate_hz']):
            raise ValueError('Sorting timing does not match the shared manifest.')
        timing_files.append(manifest_path)
        if shared.get('source_clock'):
            clock_path = manifest_path.parent / shared['source_clock']
            if not clock_path.is_file():
                raise ValueError('The packet-clock file referenced by the manifest is unavailable.')
            timing_files.append(clock_path)
        return str(manifest_path.resolve()), interval, rate, timing_files

    origin = info.get('time_origin', '')
    origin_samples = f'milliseconds from sorting start at source sample {interval[0]}'
    origin_seconds = f'milliseconds from sorting start at source {interval[0] / rate:g} s'
    if origin_samples not in origin and origin_seconds not in origin:
        raise ValueError('The sorting event-time origin is not documented in a supported format.')
    cleaning_path = Path(info['preprocessing'])
    cleaning = json.loads(cleaning_path.read_text(encoding='utf-8'))
    if 'retained_source_samples' in cleaning:
        clean_interval = cleaning['retained_source_samples']
    elif 'source_sample_interval' in cleaning:
        clean_interval = cleaning['source_sample_interval']
    else:
        clean_interval = [int(round(float(value) * rate)) for value in cleaning['sorting_interval_s']]
    if (clean_interval != interval or cleaning.get('sampling_rate_hz', rate) != rate
            or any(key in cleaning and cleaning[key] != record[key] for key in ('subject', 'session', 'channel'))):
        raise ValueError('Cleaning metadata does not match this sorting and time interval.')
    source = cleaning_source(cleaning)
    if not all(key in cleaning for key in ('subject', 'session', 'channel')):
        if (source.parent.name != record['session'] or source.parent.parent.name != record['subject']
                or not re.fullmatch(re.escape(record['channel']) + r'(?:_\d+)?\.ncs', source.name, re.IGNORECASE)):
            raise ValueError('Cleaning source identity does not match the selected channel.')
    if not source.is_file():
        raise ValueError('The Neuralynx source needed to verify channel timing is unavailable.')

    # Compare packet timestamps and valid-sample counts, rather than assuming
    # that identical sample indices refer to the same time across channels.
    from neo.rawio import NeuralynxRawIO
    from spike_review.neo_multisegment_valid_samples import MultiSegmentPacketReader
    reader = NeuralynxRawIO(dirname=str(source.parent), include_filenames=[source.name],
                           keep_original_times=True, use_cache=False, strict_gap_mode=False)
    reader.parse_header()
    packets = MultiSegmentPacketReader(reader)
    if (len(reader.header['signal_channels']) != 1 or packets.n_samples != cleaning.get('source_total_samples', cleaning.get('samples', packets.n_samples))
            or float(reader.header['signal_channels'][0]['sampling_rate']) != rate
            or int(packets.timestamps_us[0]) != int(cleaning['source_first_timestamp_us'])):
        raise ValueError('Neuralynx packet metadata does not match the cleaning metadata.')
    if not 0 <= interval[0] < interval[1] <= packets.n_samples:
        raise ValueError('The sorting interval falls outside the Neuralynx source.')
    # A gap within the retained interval would require mapping every event to
    # packet time before matching and before calculating circular controls.
    gap_samples = packets.sample_starts[(packets.clock_gap_seconds != 0)]
    if np.any((gap_samples > interval[0]) & (gap_samples < interval[1])):
        raise ValueError('The sorting interval crosses a packet-clock discontinuity.')
    digest = hashlib.sha256()
    digest.update(np.asarray(packets.timestamps_us, dtype='<i8').tobytes())
    digest.update(np.asarray(packets.valid_counts, dtype='<i8').tobytes())
    timing_files.extend((cleaning_path, source))
    return 'neuralynx-packet-clock-sha256:' + digest.hexdigest(), interval, rate, timing_files


def time_windows(record, interval, rate):
    if record.get("portable"):
        from .datasets import windows
        return windows(record)
    """Return half-open event-time windows, preserving pauses between segments."""
    run = Path(record['datafile']).parent.parent / 'RUN.json'
    info = json.loads(run.read_text(encoding='utf-8'))
    parts = info.get('concatenated_segments')
    if not parts:
        return [(0.0, (interval[1] - interval[0]) * 1000.0 / rate)]
    manifest = json.loads(Path(info['input_manifest']).read_text(encoding='utf-8'))
    manifest_parts = manifest.get('concatenated_segments')
    if manifest_parts is None:
        # Some single-segment sortings describe their sole segment in RUN.json
        # while the shared manifest records the equivalent interval directly.
        if (len(parts) != 1 or parts[0].get('segment') != manifest.get('segment')
                or parts[0].get('combined_start') != 0
                or parts[0].get('combined_stop') != interval[1] - interval[0]
                or parts[0].get('source_sample_start') != interval[0]
                or parts[0].get('time_start_ms') != 0):
            raise ValueError('Sorting segment timing does not match the shared manifest interval.')
    elif parts != manifest_parts:
        raise ValueError('Sorting segment times do not match the shared manifest.')
    windows = []
    last_combined_stop = 0
    for part in parts:
        start = float(part['time_start_ms'])
        first = int(part['combined_start'])
        stop = int(part['combined_stop'])
        if first != last_combined_stop or stop <= first or not np.isfinite(start):
            raise ValueError('Sorting segment boundaries are invalid.')
        end = start + (stop - first) * 1000.0 / rate
        if (not windows and abs(start) > 1e-6) or (windows and start < windows[-1][1]):
            raise ValueError('Sorting segment clock intervals overlap or have an invalid origin.')
        windows.append((start, end))
        last_combined_stop = stop
    return windows


def split_times(times, windows):
    """Validate event times and split the sorted train by recorded segment."""
    if not np.all(np.isfinite(times)):
        raise ValueError('Event times include nonfinite values.')
    segments = [times[(times >= start) & (times < stop)] for start, stop in windows]
    if sum(len(segment) for segment in segments) != len(times):
        raise ValueError('Event times fall outside the documented recorded segments.')
    return segments


def signature(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def inventory_snapshot(target, peers):
    if target.get("portable"):
        return dict(expected_channels=sorted({r["channel"] for r in peers}),
                    files={str(p):signature(p) for r in [target,*peers]
                           for p in (r["manifest"],r["datafile"],Path(r["sortdir"])/"sort_cat.h5")})
    """Return expected channels and fingerprints, including currently absent inputs."""
    expected = {record['channel'] for record in peers if record['channel'] != target['channel']}
    paths = set()
    target_run = Path(target['datafile']).parent.parent / 'RUN.json'
    paths.add(str(target_run))
    run = json.loads(target_run.read_text(encoding='utf-8'))
    manifest_path = Path(run['input_manifest']) if run.get('input_manifest') else None
    if manifest_path is not None:
        paths.add(str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected.update(manifest.get('channel_order', []))
        expected.update(manifest.get('source_files', {}))
        if manifest.get('source_clock'):
            paths.add(str(manifest_path.parent / manifest['source_clock']))
    elif run.get('preprocessing'):
        cleaning_path = Path(run['preprocessing'])
        paths.add(str(cleaning_path))
        cleaning = json.loads(cleaning_path.read_text(encoding='utf-8'))
        source = cleaning_source(cleaning)
        paths.add(str(source.parent))
        name = source.name
        prefix = target['channel']
        if name.lower().endswith('.ncs') and name.startswith(prefix):
            suffix = name[len(prefix):-4]
            for entry in source.parent.iterdir():
                if entry.is_file() and entry.name.lower().endswith('.ncs') and entry.name[:-4].endswith(suffix):
                    expected.add(entry.name[:-4 - len(suffix)] if suffix else entry.name[:-4])
    expected.discard(target['channel'])
    for record in [target, *peers]:
        paths.add(str(Path(record['sortdir']) / 'sort_cat.h5'))
        paths.add(record['datafile'])
        run_path = Path(record['datafile']).parent.parent / 'RUN.json'
        paths.add(str(run_path))
        try:
            info = json.loads(run_path.read_text(encoding='utf-8'))
            if info.get('preprocessing'):
                cleaning_path = Path(info['preprocessing'])
                paths.add(str(cleaning_path))
                cleaning = json.loads(cleaning_path.read_text(encoding='utf-8'))
                if cleaning.get('source'):
                    paths.add(str(cleaning_source(cleaning)))
        except (OSError, ValueError, KeyError):
            pass
    for channel in expected:
        target_dir = Path(target['run_key'])
        channel_dir = Path(*(channel if part == target['channel'] else part for part in target_dir.parts))
        paths.update((str(channel_dir), str(channel_dir.parent), str(channel_dir.parent / 'RUN.json'),
                      str(channel_dir / f'data_{channel}.h5'),
                      str(channel_dir / 'sort_pos_review' / 'sort_cat.h5'),
                      str(channel_dir / 'sort_neg_review' / 'sort_cat.h5')))
        if channel_dir.is_dir():
            paths.update(str(path) for path in channel_dir.glob('data_*.h5'))
        try:
            peer_run = json.loads((channel_dir.parent / 'RUN.json').read_text(encoding='utf-8'))
            if peer_run.get('preprocessing'):
                cleaning_path = Path(peer_run['preprocessing'])
                paths.add(str(cleaning_path))
                cleaning = json.loads(cleaning_path.read_text(encoding='utf-8'))
                if cleaning.get('source'):
                    paths.add(str(cleaning_source(cleaning)))
        except (OSError, ValueError, KeyError):
            pass
    fingerprints = {}
    for path in sorted(paths):
        try:
            fingerprints[path] = signature(path)
        except OSError:
            fingerprints[path] = None
    return {'expected_channels': sorted(expected), 'files': fingerprints}


def payload_is_current(payload, target, peers, identity, digest):
    """Verify group identity and all inputs used by a saved or pending result."""
    try:
        if (payload.get('version') != 3 or payload['target_sort'] != target['sortdir']
                or payload['target_group'] != identity or payload['target_times_sha256'] != digest):
            return False
        if inventory_snapshot(target, peers) != payload['inventory']:
            return False
        for path, fingerprint in payload.get('timing_inputs', {}).items():
            if signature(path) != fingerprint:
                return False
        for item in payload['inputs']:
            sorting = signature(item['sorting']) if item['sorting'] is not None else None
            if [sorting, signature(item['data'])] != item['signatures']:
                return False
        return True
    except (OSError, KeyError, ValueError, TypeError):
        return False


def compare_segments(target_segments, peer_segments, windows):
    """One-to-one matches and circular-shift controls within each segment."""
    count = sum(matches(a, b) for a, b in zip(target_segments, peer_segments))
    controls = []
    for shift in SHIFTS_MS:
        shifted_matches = 0
        for (start, stop), a, b in zip(windows, target_segments, peer_segments):
            shifted = np.sort((b - start + shift) % (stop - start) + start)
            shifted_matches += matches(a, shifted)
        controls.append(shifted_matches)
    return count, controls


def calculate(target, peers, target_times, target_groups, output_dir, cancel=None):
    """Screen same-manifest groups and save the result and input provenance."""
    def check_cancelled():
        if cancel is not None and cancel.is_set():
            raise CancelledError()

    check_cancelled()
    inventory = inventory_snapshot(target, peers)
    clock, interval, rate, target_timing = metadata(target)
    target_times = np.sort(np.asarray(target_times, dtype=float))
    if not len(target_times):
        raise ValueError('The selected group contains no events.')
    windows = time_windows(target, interval, rate)
    target_segments = split_times(target_times, windows)
    timing_inputs = {str(path): signature(path) for path in target_timing}
    inputs = []
    results = []
    channels = {}
    expected_channels = inventory['expected_channels']
    skipped = []
    for record in peers:
        check_cancelled()
        if record['channel'] == target['channel']:
            continue
        try:
            peer_clock, peer_interval, peer_rate, peer_timing = metadata(record)
            if ((peer_clock, peer_interval, peer_rate) != (clock, interval, rate)
                    or time_windows(record, peer_interval, peer_rate) != windows):
                skipped.append(f"{record['channel']} {record['polarity']}: packet timing does not match")
                continue
            sort_path = str(Path(record['sortdir']) / 'sort_cat.h5')
            data_path = record['datafile']
            before = [signature(sort_path), signature(data_path)]
            with h5py.File(sort_path, 'r') as sorting:
                classes = sorting['classes'][:]
                index = sorting['index'][:].astype(np.int64)
                assignments = sorting['groups'][:]
                types = dict(sorting['types'][:])
                from spike_review.combinato_browser.manual import group_members, read_overlays
                extra = {}
                if 'curation/members' in sorting:
                    extra = read_overlays(sorting['curation/members'][:])
                    types = {**dict(sorting['curation/group_types'][:]), **types}
            sign = 'pos' if record['polarity'] == 'Positive' else 'neg'
            with h5py.File(data_path, 'r') as data:
                all_times = data[sign]['times'][:]
                channel_summary = None
                if record['channel'] not in channels:
                    detected = [np.asarray(data[polarity]['times'][:], dtype=float)
                                for polarity in ('pos', 'neg')
                                if polarity in data and 'times' in data[polarity]]
                    if not detected:
                        raise ValueError('No extracted event-time arrays found')
                    # Identical timestamps across polarities represent one time
                    # for the purpose of the channel-wide screen.
                    channel_times = np.unique(np.concatenate(detected))
                    channel_segments = split_times(channel_times, windows)
                    channel_count, channel_controls = compare_segments(target_segments, channel_segments, windows)
                    channel_summary = {
                        'channel': record['channel'], 'data': data_path,
                        'matched': channel_count, 'target_events': len(target_times),
                        'channel_events': len(channel_times),
                        'target_fraction': channel_count / len(target_times),
                        'channel_fraction': channel_count / len(channel_times) if len(channel_times) else 0.0,
                        'shift_mean': float(np.mean(channel_controls)),
                        'shift_max': max(channel_controls),
                        'above_shift_max': channel_count > max(channel_controls),
                        'review': (channel_count >= REVIEW_MIN_MATCHES
                                   and channel_count / len(target_times) >= REVIEW_FRACTION),
                    }
                elif channels[record['channel']]['data'] != data_path:
                    raise ValueError('Multiple data files found for the same channel')
            if len(classes) != len(index) or np.any(index < 0) or np.any(index >= len(all_times)) or len(np.unique(index)) != len(index):
                raise ValueError('Invalid event index mapping')
            if before != [signature(sort_path), signature(data_path)]:
                raise ValueError('Sorting changed while being read')
            peer_results = []
            for gid, _, ids in group_members(index, classes, assignments, extra):
                times = np.sort(np.asarray(all_times[ids], dtype=float))
                if not len(times):
                    continue
                peer_segments = split_times(times, windows)
                count = sum(matches(a, b) for a, b in zip(target_segments, peer_segments))
                if count < 5 or count / min(len(target_times), len(times)) < 0.2:
                    continue
                count, controls = compare_segments(target_segments, peer_segments, windows)
                peer_results.append({'channel': record['channel'], 'polarity': record['polarity'], 'group': int(gid),
                                'group_type': int(types[gid]), 'matched': count, 'target_events': len(target_times),
                                'peer_events': len(times), 'target_fraction': count / len(target_times),
                                'peer_fraction': count / len(times), 'shift_mean': float(np.mean(controls)),
                                'shift_max': max(controls)})
            if channel_summary is not None:
                channels[record['channel']] = channel_summary
            timing_inputs.update({str(path): signature(path) for path in peer_timing})
            inputs.append({'sorting': sort_path, 'data': data_path, 'signatures': before})
            results.extend(peer_results)
        except Exception as exc:
            skipped.append(f"{record['channel']} {record['polarity']}: {exc}")
    results.sort(key=lambda row: (row['matched'] / min(row['target_events'], row['peer_events']), row['matched']), reverse=True)
    if not target.get("portable") and Path(clock).is_file():
        manifest_info = json.loads(Path(clock).read_text(encoding='utf-8'))
        recorded_channels = manifest_info.get('channel_order', list(manifest_info.get('source_files', {})))
        expected_channels = sorted(set(expected_channels) | (set(recorded_channels) - {target['channel']}))
    # The manifest may include channels without review folders. Read their
    # extracted detections directly when the corresponding run still exists.
    for channel in expected_channels:
        check_cancelled()
        if target.get("portable") or channel in channels:
            continue
        target_dir = Path(target['run_key'])
        channel_dir = Path(*(channel if part == target['channel'] else part for part in target_dir.parts))
        candidates = list(channel_dir.glob('data_*.h5')) if channel_dir.is_dir() else []
        preferred = channel_dir / f'data_{channel}.h5'
        if preferred.is_file():
            data_path = preferred
        elif len(candidates) == 1:
            data_path = candidates[0]
        else:
            skipped.append(f'{channel}: extracted event data unavailable')
            continue
        record = dict(target, channel=channel, datafile=str(data_path))
        try:
            peer_clock, peer_interval, peer_rate, peer_timing = metadata(record)
            if ((peer_clock, peer_interval, peer_rate) != (clock, interval, rate)
                    or time_windows(record, peer_interval, peer_rate) != windows):
                raise ValueError('packet timing does not match')
            before = signature(data_path)
            with h5py.File(data_path, 'r') as data:
                detected = [np.asarray(data[sign]['times'][:], dtype=float)
                            for sign in ('pos', 'neg') if sign in data and 'times' in data[sign]]
            if not detected:
                raise ValueError('No extracted event-time arrays found')
            channel_times = np.unique(np.concatenate(detected))
            peer_segments = split_times(channel_times, windows)
            count, controls = compare_segments(target_segments, peer_segments, windows)
            if before != signature(data_path):
                raise ValueError('Extracted data changed while being read')
            channels[channel] = {'channel': channel, 'data': str(data_path), 'matched': count,
                'target_events': len(target_times), 'channel_events': len(channel_times),
                'target_fraction': count / len(target_times),
                'channel_fraction': count / len(channel_times) if len(channel_times) else 0.0,
                'shift_mean': float(np.mean(controls)), 'shift_max': max(controls),
                'above_shift_max': count > max(controls),
                'review': count >= REVIEW_MIN_MATCHES and count / len(target_times) >= REVIEW_FRACTION}
            timing_inputs.update({str(path): signature(path) for path in peer_timing})
            inputs.append({'sorting': None, 'data': str(data_path), 'signatures': [None, before]})
        except Exception as exc:
            skipped.append(f'{channel}: {exc}')
    if not channels:
        raise ValueError('No other channel with verified compatible packet timing could be read. ' + '; '.join(skipped[:3]))
    check_cancelled()
    channel_results = sorted(channels.values(), key=lambda row: (row['target_fraction'], row['matched']), reverse=True)
    if inventory_snapshot(target, peers) != inventory:
        raise RuntimeError('Recording inputs changed during calculation. Calculate again.')
    payload = {'version': 3, 'inventory': inventory, 'target_sort': target['sortdir'], 'target_group': target_groups,
               'target_times_sha256': hashlib.sha256(target_times.tobytes()).hexdigest(),
               'manifest': clock, 'timing_inputs': timing_inputs, 'interval': interval, 'time_windows_ms': windows, 'sample_rate_hz': rate, 'window_ms': WINDOW_MS,
               'shifts_ms': list(SHIFTS_MS), 'inputs': inputs, 'skipped': skipped, 'results': results,
               'channels': channel_results,
               'expected_channels': expected_channels,
               'review_rule': {'target_fraction_min': REVIEW_FRACTION, 'matched_min': REVIEW_MIN_MATCHES,
                               'require_above_shift_max': False}}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((target['sortdir'] + ':' + str(target_groups['id'])).encode()).hexdigest()[:24]
    dest = output_dir / (key + '.json')
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output_dir, delete=False) as out:
            temp = out.name
            json.dump(payload, out, indent=2)
        check_cancelled()
        os.replace(temp, dest)
        temp = None
    finally:
        if temp is not None:
            try:
                os.unlink(temp)
            except OSError:
                pass
    return payload
