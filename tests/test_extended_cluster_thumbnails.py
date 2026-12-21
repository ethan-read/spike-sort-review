"""Stored-source assembly and gap-safe waveform extraction regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from spike_review.extended_cluster_thumbnails import render_group, source_for_sort


class TraceSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        channel = self.root / 'segment/A/combinato/A'
        channel.mkdir(parents=True)
        self.datafile = channel / 'data_A.h5'
        self.run_path = channel.parent / 'RUN.json'
        self.parts = [dict(combined_start=0, combined_stop=320, source_sample_start=0,
                           time_start_ms=0.),
                      dict(combined_start=320, combined_stop=960, source_sample_start=960,
                           time_start_ms=30.)]
        self.sources = []
        for i, count in enumerate((320, 640)):
            path = self.root / f'part{i}.npy'
            np.save(path, np.full(count, 2 if i == 0 else 8, dtype=np.int16))
            self.sources.append(dict(path=str(path), format='npy', sample_count=count))
        self.manifest = dict(sample_rate_hz=32000, source_sample_start=0,
                             source_sample_stop_exclusive=1600, uv_per_count=.5,
                             concatenated_segments=self.parts,
                             targets={'A': {'trace_sources': self.sources}})
        self.info = dict(channel='A', software_filter=False, denoise=False,
                         timestamp_units='HDF5 event times are ms since first retained sample',
                         sample_rate_hz=32000, source_sample_interval=[0, 1600],
                         uv_per_count=.5, concatenated_segments=self.parts,
                         trace=dict(format='npy', sources=self.sources,
                                    assembly='concatenate_in_list_order'))
        self.write_metadata()

    def write_metadata(self):
        (self.root / 'segment/MANIFEST.json').write_text(json.dumps(self.manifest))
        self.run_path.write_text(json.dumps(self.info))

    def test_npy_list_preserves_order_scale_and_gap_windows(self):
        from spike_review.combinato_browser.wire_means import _source_length
        source = source_for_sort(self.datafile)
        self.assertEqual(source.source_format, 'npy')
        self.assertEqual(_source_length(source), 960)
        self.assertNotIn('data', source.__dict__)
        np.testing.assert_array_equal(source.data, np.r_[np.full(320, 2), np.full(640, 8)])
        item = dict(id=1, times=np.array([4., 9., 20., 30., 35., 49.]), matches=np.zeros(6))
        with patch('spike_review.extended_cluster_thumbnails.render_thumbnail', side_effect=lambda data, ylim: data):
            result = render_group(source, [item], 100, Event())[0][1]
        # Only 4 ms and 35 ms have complete windows within their own segment.
        self.assertEqual(result['counts'], [0, 0, 2])
        np.testing.assert_array_equal(np.sort(result['shown'][:, 0]), [1., 4.])
        np.testing.assert_array_equal(result['mean'], np.full(97, 2.5))

    def test_waveform_includes_exact_minus_one_point_five_to_plus_one_point_five_milliseconds(self):
        from types import SimpleNamespace
        data = np.arange(500, dtype=float)
        source = SimpleNamespace(data=data, sample_rate=32000, uv_per_count=1., parts=())
        item = {'id': 1, 'times': np.array([200 / 32]), 'matches': np.array([0])}
        with patch('spike_review.extended_cluster_thumbnails.render_thumbnail', side_effect=lambda payload, ylim: payload):
            thumbnail = render_group(source, [item], 1000, Event())[0][1]
        np.testing.assert_array_equal(thumbnail['mean'], np.arange(152, 249))
        self.assertEqual(len(thumbnail['mean']), 97)

    def test_per_source_lengths_are_checked_even_when_total_matches(self):
        self.sources[0]['sample_count'] -= 1
        self.sources[1]['sample_count'] += 1
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'lengths or segment timing'):
            source_for_sort(self.datafile)

    def test_array_dtype_and_length_must_match_metadata(self):
        path = self.sources[0]['path']
        for array in (np.ones(320, dtype=float), np.ones(319, dtype=np.int16)):
            with self.subTest(shape=array.shape, dtype=array.dtype):
                np.save(path, array)
                with self.assertRaisesRegex(ValueError, 'samples do not match'):
                    _ = source_for_sort(self.datafile).data

    def test_unknown_format_and_undocumented_assembly_are_rejected(self):
        self.info['trace']['format'] = 'unknown'
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            source_for_sort(self.datafile)
        self.info['trace']['format'] = 'npy'
        self.info['trace'].pop('assembly')
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'assembly order'):
            source_for_sort(self.datafile)

    def test_run_and_manifest_segment_maps_must_agree(self):
        self.info['concatenated_segments'] = [dict(part) for part in self.parts]
        self.info['concatenated_segments'][1]['time_start_ms'] = 40.
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'segment timing'):
            source_for_sort(self.datafile)

    def test_existing_single_segment_manifest_without_parts_still_loads(self):
        # RUN.json can describe its sole segment while MANIFEST.json records
        # the same interval directly, as in the saved Subject 2/3 runs.
        self.manifest.pop('concatenated_segments')
        self.manifest['source_sample_stop_exclusive'] = 320
        self.info['source_sample_interval'] = [0, 320]
        self.info['concatenated_segments'] = [self.parts[0]]
        self.info['trace'] = self.sources[0]['path']
        self.write_metadata()
        np.testing.assert_array_equal(source_for_sort(self.datafile).data,
                                      np.full(320, 2, dtype=np.int16))

    def test_legacy_waveform_archive_requires_verified_interval(self):
        from spike_review.combinato_browser.wire_means import _source_length
        data = np.arange(320, dtype=np.float32)
        source = self.root / 'legacy.npz'
        np.savez(source, clean_uv=data)
        cleaning = self.root / 'CLEANING.json'
        cleaning.write_text(json.dumps({'source_sample_interval': [32000, 32320]}))
        run = {'status': 'complete', 'input': str(source), 'sample_rate_hz': 32000,
               'source_interval_s': [1, 1.01], 'time_origin': 'H5 event times in milliseconds from sorting start at source 1 s.',
               'software_filter': False, 'denoise': False, 'preprocessing': str(cleaning)}
        self.run_path.write_text(json.dumps(run))
        validated = source_for_sort(self.datafile)
        self.assertEqual(_source_length(validated), len(data))
        self.assertNotIn('data', validated.__dict__)
        np.testing.assert_array_equal(validated.data, data)
        cleaning.write_text(json.dumps({'source_sample_interval': [31999, 32320]}))
        with self.assertRaisesRegex(ValueError, 'timing is not verified'):
            _ = source_for_sort(self.datafile).data

    def test_streaming_past_buffer_and_cancellation(self):
        from concurrent.futures import CancelledError
        from spike_review.combinato_browser.trace_windows import trace_view
        from spike_review.extended_cluster_thumbnails import ThumbnailSource
        path = self.root / "long.npz"
        data = np.arange(2500000, dtype=np.float32)
        np.savez_compressed(path, clean_uv=data, source_sample_start=0, sampling_rate_hz=32000)
        source = ThumbnailSource(path, 32000, 0)
        cancel = Event()
        view = trace_view(source, cancel)
        rows = np.array([2400000, 65535, 120, 65535])[:, None] + np.arange(-40, 41)
        np.testing.assert_array_equal(view[rows], data[rows])
        np.testing.assert_array_equal(view[100:2300000], data[100:2300000])
        self.assertNotIn("data", source.__dict__)
        self.assertLessEqual(sum(a.nbytes for _, a in view.reader.blocks), 8 * 1024**2)
        cancel.set()
        with self.assertRaises(CancelledError):
            view[rows]

    def test_segmented_view_preserves_order_and_rejects_crossing(self):
        from spike_review.combinato_browser.trace_windows import trace_view
        source = source_for_sort(self.datafile)
        view = trace_view(source, Event())
        rows = np.array([[321, 322], [0, 1], [958, 959]])
        np.testing.assert_array_equal(view[rows], [[8, 8], [2, 2], [8, 8]])
        with self.assertRaises(ValueError):
            view[319:321]
        self.assertNotIn("data", source.__dict__)

    def test_existing_npz_sources_still_validate_and_load(self):
        from spike_review.combinato_browser.wire_means import _source_length
        for i, item in enumerate(self.sources):
            array = np.load(item['path'])
            item['path'] = str(self.root / f'part{i}.npz')
            item['format'] = 'npz'
            item['source_sample_start'] = self.parts[i]['source_sample_start']
            np.savez(item['path'], clean_counts=array, uv_per_count=.5,
                     sampling_rate_hz=32000, source_sample_start=item['source_sample_start'])
        self.info['trace']['format'] = 'npz'
        self.write_metadata()
        source = source_for_sort(self.datafile)
        self.assertEqual(_source_length(source), 960)
        self.assertNotIn('data', source.__dict__)
        np.testing.assert_array_equal(source.data, np.r_[np.full(320, 2), np.full(640, 8)])
        # Archive metadata remains mandatory for NPZ sources.
        np.savez(self.sources[0]['path'], clean_counts=np.full(320, 2, dtype=np.int16),
                 uv_per_count=1., sampling_rate_hz=32000, source_sample_start=0)
        with self.assertRaisesRegex(ValueError, 'metadata does not match'):
            _ = source_for_sort(self.datafile).data


if __name__ == '__main__':
    unittest.main()
