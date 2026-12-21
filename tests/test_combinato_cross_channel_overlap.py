"""Regression tests for temporal overlap and recording-wide coverage."""
import itertools
import hashlib
import json
import tempfile
import unittest
from concurrent.futures import CancelledError
from threading import Event
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import spike_review.combinato_cross_channel_overlap as overlap


class MatchingTests(unittest.TestCase):
    def test_one_to_one_matches_against_exhaustive_reference(self):
        @lru_cache(None)
        def exact(a, b, tolerance):
            if not a or not b:
                return 0
            result = max(exact(a[1:], b, tolerance), exact(a, b[1:], tolerance))
            if abs(a[0] - b[0]) <= tolerance:
                result = max(result, 1 + exact(a[1:], b[1:], tolerance))
            return result

        trains = [x for length in range(4) for x in itertools.combinations_with_replacement(range(4), length)]
        for a in trains:
            for b in trains:
                for tolerance in (0, 1, 2):
                    self.assertEqual(overlap.matches(a, b, tolerance), exact(a, b, tolerance))

    def test_segments_and_gaps(self):
        windows = [(0.0, 20.0), (100.0, 120.0)]
        segments = overlap.split_times(np.array([0., 19.9, 100., 119.9]), windows)
        self.assertEqual([len(x) for x in segments], [2, 2])
        with self.assertRaises(ValueError):
            overlap.split_times(np.array([20., 50.]), windows)
        count, _ = overlap.compare_segments([np.array([19.9]), np.array([])],
                                            [np.array([]), np.array([100.])], windows)
        self.assertEqual(count, 0)


class TimingMetadataTests(unittest.TestCase):
    def test_relative_subject_cleaning_metadata(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'raw_neural/subject_91/2001-01-03/A_0001.ncs'
            source.parent.mkdir(parents=True)
            source.touch()
            clean = root / 'CLEANING.json'
            clean.write_text(json.dumps({'source': str(source.relative_to(root)), 'samples': 4000,
                                         'source_sample_interval': [100, 2100],
                                         'source_first_timestamp_us': 123}))
            channel = root / 'combinato/A'
            channel.mkdir(parents=True)
            (channel.parent / 'RUN.json').write_text(json.dumps({
                'sample_rate_hz': 1000, 'source_sample_interval': [100, 2100],
                'time_origin': 'milliseconds from sorting start at source sample 100',
                'preprocessing': str(clean)}))
            record = {'datafile': str(channel / 'data_A.h5'), 'subject': 'subject_91',
                      'session': '2001-01-03', 'channel': 'A'}
            reader = SimpleNamespace(header={'signal_channels': np.array([(1000,)],
                                     dtype=[('sampling_rate', 'f8')])}, parse_header=lambda: None)
            packets = SimpleNamespace(n_samples=4000, timestamps_us=np.array([123]),
                                      valid_counts=np.array([4000]), sample_starts=np.array([0]),
                                      clock_gap_seconds=np.array([0]))
            with patch.object(overlap, 'PROJECT_ROOT', root), \
                 patch('neo.rawio.NeuralynxRawIO', return_value=reader), \
                 patch('spike_review.neo_multisegment_valid_samples.MultiSegmentPacketReader', return_value=packets):
                clock, interval, rate, files = overlap.metadata(record)
                self.assertTrue(clock.startswith('neuralynx-packet-clock-sha256:'))
                self.assertEqual(interval, [100, 2100])
                self.assertIn(source, files)
                with self.assertRaisesRegex(ValueError, 'identity'):
                    overlap.metadata(dict(record, channel='B'))

    def test_single_segment_and_combined_manifest_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = root / 'combinato' / 'A'
            channel.mkdir(parents=True)
            manifest = root / 'manifest.json'
            run = channel.parent / 'RUN.json'
            data = channel / 'data_A.h5'
            part = {'segment': 'segment_000', 'combined_start': 0, 'combined_stop': 2000,
                    'source_sample_start': 100, 'time_start_ms': 0.0}
            info = {'input_manifest': str(manifest), 'concatenated_segments': [part]}
            manifest.write_text(json.dumps({'segment': 'segment_000'}))
            run.write_text(json.dumps(info))
            record = {'datafile': str(data)}
            self.assertEqual(overlap.time_windows(record, [100, 2100], 1000), [(0., 2000.)])
            part['source_sample_start'] = 99
            run.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                overlap.time_windows(record, [100, 2100], 1000)
            part['source_sample_start'] = 100
            second = {'segment': 'segment_001', 'combined_start': 2000, 'combined_stop': 3000,
                      'source_sample_start': 2500, 'time_start_ms': 2500.0}
            info['concatenated_segments'].append(second)
            run.write_text(json.dumps(info))
            manifest.write_text(json.dumps({'concatenated_segments': info['concatenated_segments']}))
            self.assertEqual(overlap.time_windows(record, [100, 3500], 1000),
                             [(0., 2000.), (2500., 3500.)])
            manifest.write_text(json.dumps({'concatenated_segments': [part]}))
            with self.assertRaises(ValueError):
                overlap.time_windows(record, [100, 3500], 1000)


class InventoryAndCalculationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'MANIFEST.json'
        self.manifest.write_text(json.dumps({'channel_order': ['A', 'B', 'C', 'D']}))
        self.times = np.arange(20, dtype=float) * 53 + 10
        self.target = self.make_record('A', self.times, review=True)
        self.peer = self.make_record('B', self.times, review=True)
        self.make_record('C', np.arange(100000, dtype=float), review=False)
        self.metadata_patch = patch.object(overlap, 'metadata', side_effect=lambda record:
                                          (str(self.manifest), [0, 100000], 1000, [self.manifest]))
        self.windows_patch = patch.object(overlap, 'time_windows', return_value=[(0., 100000.)])
        self.metadata_patch.start()
        self.windows_patch.start()

    def tearDown(self):
        self.windows_patch.stop()
        self.metadata_patch.stop()
        self.temp.cleanup()

    def make_record(self, channel, times, review):
        run = self.root / channel / 'combinato'
        directory = run / channel
        directory.mkdir(parents=True, exist_ok=True)
        (run / 'RUN.json').write_text(json.dumps({'input_manifest': str(self.manifest)}))
        data = directory / f'data_{channel}.h5'
        with h5py.File(data, 'w') as out:
            out['pos/times'] = times
            out['neg/times'] = times
        sorting = directory / 'sort_pos_review'
        if review:
            sorting.mkdir()
            with h5py.File(sorting / 'sort_cat.h5', 'w') as out:
                out['classes'] = np.ones(len(times), dtype=int)
                out['index'] = np.arange(len(times))
                out['groups'] = np.array([[1, 1]])
                out['types'] = np.array([[1, 1]])
        return {'subject': 's', 'session': 'day', 'channel': channel, 'polarity': 'Positive',
                'run_key': str(directory), 'datafile': str(data), 'sortdir': str(sorting)}

    def calculate(self):
        return overlap.calculate(self.target, [self.peer], self.times, {'id': 1, 'classes': [1]}, self.root / 'out')

    def test_coverage_controls_and_flags(self):
        result = self.calculate()
        channels = {item['channel']: item for item in result['channels']}
        self.assertEqual(result['expected_channels'], ['B', 'C', 'D'])
        self.assertEqual(set(channels), {'B', 'C'})
        self.assertTrue(any('D:' in reason for reason in result['skipped']))
        self.assertEqual(channels['B']['channel_events'], len(self.times))
        self.assertTrue(channels['B']['review'])
        self.assertTrue(channels['B']['above_shift_max'])
        self.assertTrue(channels['C']['review'])
        self.assertFalse(channels['C']['above_shift_max'])
        self.assertEqual(result['version'], 3)
        self.assertTrue(any(item['sorting'] is None for item in result['inputs']))

    def test_saved_result_invalidated_by_peer_change_or_old_version(self):
        result = self.calculate()
        digest = hashlib.sha256(np.sort(self.times).tobytes()).hexdigest()
        identity = {'id': 1, 'classes': [1]}
        self.assertTrue(overlap.payload_is_current(result, self.target, [self.peer], identity, digest))
        old = dict(result, version=2)
        self.assertFalse(overlap.payload_is_current(old, self.target, [self.peer], identity, digest))
        (Path(self.peer['sortdir']) / 'sort_cat.h5').touch()
        self.assertFalse(overlap.payload_is_current(result, self.target, [self.peer], identity, digest))

    def test_inventory_changes_for_new_peer_sorting(self):
        before = overlap.inventory_snapshot(self.target, [self.peer])
        absent = self.root / 'D' / 'combinato' / 'D'
        absent.mkdir(parents=True)
        (absent / 'data_D.h5').write_bytes(b'new')
        self.assertNotEqual(before, overlap.inventory_snapshot(self.target, [self.peer]))

    def test_incompatible_peer_is_reported(self):
        def different_clock(record):
            clock = 'different' if record['channel'] == 'B' else str(self.manifest)
            return (clock, [0, 100000], 1000, [self.manifest])
        with patch.object(overlap, 'metadata', side_effect=different_clock):
            result = self.calculate()
        self.assertNotIn('B', [row['channel'] for row in result['channels']])
        self.assertTrue(any('B' in reason and 'timing' in reason for reason in result['skipped']))

    def test_spectral_inventory_includes_raw_channels_without_reviews(self):
        raw = self.root / 'raw'
        raw.mkdir()
        for channel in ('A', 'B', 'C', 'D'):
            (raw / f'{channel}_0001.ncs').touch()
        cleaning = self.root / 'cleaning.json'
        cleaning.write_text(json.dumps({'source': str(raw / 'A_0001.ncs')}))
        run = Path(self.target['datafile']).parent.parent / 'RUN.json'
        run.write_text(json.dumps({'preprocessing': str(cleaning)}))
        snapshot = overlap.inventory_snapshot(self.target, [self.peer])
        self.assertEqual(snapshot['expected_channels'], ['B', 'C', 'D'])

    def test_input_change_during_calculation_rejected(self):
        real_compare = overlap.compare_segments
        changed = False
        def changing(*args):
            nonlocal changed
            result = real_compare(*args)
            if not changed:
                (Path(self.peer['sortdir']) / 'sort_cat.h5').touch()
                changed = True
            return result
        with patch.object(overlap, 'compare_segments', side_effect=changing):
            with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
                self.calculate()

    def test_cancelled_calculation_does_not_read_inputs_or_write_report(self):
        cancel = Event()
        cancel.set()
        output = self.root / 'out'
        with patch.object(overlap, 'inventory_snapshot') as inventory:
            with self.assertRaises(CancelledError):
                overlap.calculate(self.target, [self.peer], self.times,
                                  {'id': 1, 'classes': [1]}, output, cancel=cancel)
            inventory.assert_not_called()
        self.assertFalse(output.exists())

    def test_cancellation_between_comparisons_does_not_publish_partial_report(self):
        cancel = Event()
        compare = overlap.compare_segments

        def cancel_after_comparison(*args):
            result = compare(*args)
            cancel.set()
            return result

        with patch.object(overlap, 'compare_segments', side_effect=cancel_after_comparison):
            with self.assertRaises(CancelledError):
                overlap.calculate(self.target, [self.peer], self.times,
                                  {'id': 1, 'classes': [1]}, self.root / 'out', cancel=cancel)
        self.assertFalse((self.root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
