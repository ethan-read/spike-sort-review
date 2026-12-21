import unittest
import json
import tempfile
from threading import Event
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from spike_review.waveform_projection_pane import (collect_group_waveforms, waveform_pca, waveform_time_axis, PreviewWaveformExtractor)


class GroupPcaTests(unittest.TestCase):
    def setUp(self):
        sorting = NS(classes=np.array([4, 8, 4, 4, 8, 4]),
                     index=np.array([0, 1, 2, 3, 4, 5]),
                     matches=np.array([0, 1, 2, 1, 0, 0]))
        manager = NS(sorting=sorting, start_idx=1, stop_idx=5, sign='neg',
                     times={'neg': np.array([10., 20., 30., 40.])})
        self.backend = NS(sorting_manager=manager)
        self.group = NS(name='2', clusters=[
            NS(name='4', times=np.array([20., 30.]), spikes=np.array([[1., 2.], [3., 4.]])),
            NS(name='8', times=np.array([10., 40.]), spikes=np.array([[5., 6.], [7., 8.]])),
        ])

    def test_categories_follow_selected_cluster_event_order(self):
        data = collect_group_waveforms(self.backend, self.group)
        np.testing.assert_array_equal(data['clusters'], [4, 4, 8, 8])
        np.testing.assert_array_equal(data['matches'], [2, 1, 1, 0])
        np.testing.assert_array_equal(data['times'], [20, 30, 10, 40])
        self.group.clusters[0].times = np.array([30., 20.])
        with self.assertRaisesRegex(ValueError, 'stored event order'):
            collect_group_waveforms(self.backend, self.group)

    def test_nonfinite_events_are_excluded(self):
        self.group.clusters[0].spikes[0, 0] = np.nan
        data = collect_group_waveforms(self.backend, self.group)
        self.assertEqual(data['nonfinite'], 1)
        np.testing.assert_array_equal(data['matches'], [1, 1, 0])

    def test_pca_is_deterministic_and_preserves_rare_category(self):
        rng = np.random.default_rng(123)
        waves = rng.normal(size=(25000, 8))
        clusters = np.ones(len(waves), dtype=int)
        matches = np.zeros(len(waves), dtype=int)
        matches[-3:] = 2
        first = waveform_pca(waves, clusters, matches)
        second = waveform_pca(waves, clusters, matches)
        np.testing.assert_array_equal(first['chosen'], second['chosen'])
        np.testing.assert_allclose(first['scores'], second['scores'])
        self.assertLessEqual(len(first['chosen']), 20000)
        self.assertEqual(np.count_nonzero(matches[first['chosen']] == 2), 3)
        self.assertEqual(first['scores'].shape[1], 2)
        self.assertEqual(first['all_scores'].shape, (len(waves), 2))
        np.testing.assert_allclose(first['scores'], first['all_scores'][first['chosen']])

    def test_wavelet_pca_uses_combinato_transform(self):
        from combinato.cluster.wave_features import wavelet_features
        rng = np.random.default_rng(42)
        waves = rng.normal(size=(80, 64)).astype(np.float32)
        groups = np.repeat([1, 2], 40)
        labels = np.repeat([1, -1], 40)
        actual = waveform_pca(waves, groups, labels, mode="wavelet")
        expected = waveform_pca(wavelet_features(waves), groups, labels)
        np.testing.assert_array_equal(actual['chosen'], expected['chosen'])
        np.testing.assert_allclose(actual['variance'], expected['variance'], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(np.abs(actual['scores']), np.abs(expected['scores']), rtol=1e-4, atol=1e-5)

    def test_waveform_time_uses_recorded_rate_and_verified_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "channel").mkdir()
            run = root / "RUN.json"
            record = {"datafile": str(root / "channel/data_A.h5")}
            run.write_text(json.dumps({"sample_rate_hz": 32000, "waveform_guard_samples": [-24, 50]}))
            t, label = waveform_time_axis(record, 64)
            self.assertEqual(label, "Time from aligned peak (ms)")
            self.assertEqual(t[19], 0)
            self.assertAlmostEqual(t[0], -19 / 32)
            self.assertAlmostEqual(t[-1], 44 / 32)
            run.write_text(json.dumps({"sample_rate_hz": 32000}))
            t, label = waveform_time_axis(record, 64)
            self.assertEqual(label, "Time from waveform start (ms)")
            self.assertEqual(t[0], 0)
            run.unlink()
            _, label = waveform_time_axis(record, 64)
            self.assertEqual(label, "Stored waveform sample")

    def test_long_preview_decimates_and_excludes_boundaries(self):
        source = NS(sample_rate=32000, uv_per_count=.5, data=np.arange(960), warning="",
                    parts=[dict(combined_start=0, combined_stop=320, time_start_ms=0.),
                           dict(combined_start=320, combined_stop=960, time_start_ms=30.)])
        times = np.array([4., 9., 20., 30., 35., 49.])
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
            result = PreviewWaveformExtractor()("data", np.arange(6), times, np.arange(6), cancel=Event())
        np.testing.assert_array_equal(np.sort(result["indices"]), [0, 4])
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["total"], 6)
        self.assertEqual(result["waves"].shape, (2, 41))
        np.testing.assert_allclose(result["time_ms"], np.linspace(-1, 1.5, 41))
        pos = np.flatnonzero(result["indices"] == 0)[0]
        np.testing.assert_array_equal(result["waves"][pos], np.arange(96, 177, 2) * .5)

    def test_long_preview_limits_shown_waveforms(self):
        source = NS(sample_rate=32000, uv_per_count=1., data=np.zeros(20000), warning="", parts=())
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
            result = PreviewWaveformExtractor()("data", np.arange(200), np.full(200, 100.), np.zeros(200), cancel=Event())
        self.assertEqual(len(result["waves"]), 120)
        self.assertEqual(result["eligible"], 200)
        missing = np.setdiff1d(np.arange(200), result["indices"])
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
            pinned = PreviewWaveformExtractor()("data", np.arange(200), np.full(200, 100.),
                                                np.zeros(200), missing, cancel=Event())
        self.assertTrue(np.isin(missing, pinned["indices"]).all())
        self.assertEqual(len(np.unique(pinned["indices"])), 120)

    def test_long_preview_filters_contiguous_windows_before_decimation(self):
        from spike_review.extended_cluster_thumbnails import FilteredWindows

        raw = np.arange(1000, dtype=np.int16)
        filtered = FilteredWindows(raw, ())
        source = NS(sample_rate=32000, uv_per_count=.5, data=filtered, warning="", parts=())
        with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
            result = PreviewWaveformExtractor()("data", np.array([7]), np.array([10.]),
                                                np.array([1]), cancel=Event())
        expected = filtered[320 + np.arange(-32, 49)[None, :]][:, ::2] * .5
        np.testing.assert_allclose(result["waves"], expected)
        np.testing.assert_array_equal(result["indices"], [7])

    def test_pca_requires_variation(self):
        with self.assertRaisesRegex(ValueError, 'variation'):
            waveform_pca(np.ones((3, 4)), np.ones(3), np.zeros(3))


if __name__ == '__main__':
    unittest.main()
