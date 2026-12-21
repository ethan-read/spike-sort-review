"""Regression checks for recording-relative rate and RMS plots."""
import unittest
import json
import tempfile
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from spike_review.combinato_rate_trace import firing_rate, recording_windows, rms_trace


class RateTraceTests(unittest.TestCase):
    def test_display_rate_is_centered_and_respects_short_segments(self):
        from spike_review.combinato_rate_trace import display_rate
        first, second = display_rate([100, 1100, 1900, 2050, 2200], [(0, 2000), (2100, 2350)])
        np.testing.assert_array_equal(first[0], [0, 500, 1000, 1500, 2000])
        np.testing.assert_allclose(first[1], [1.5] * 5)
        np.testing.assert_allclose(second[1], [4, 4])

    def test_display_rate_five_second_window(self):
        from spike_review.combinato_rate_trace import display_rate
        grid, rate = next(display_rate([5000], [(0, 10000)]))
        np.testing.assert_allclose(rate, np.where((grid > 2500) & (grid <= 7500), 0.2, 0.))

    def test_rates_and_partial_bin_respect_segment_gaps(self):
        result = firing_rate([0, 200, 999, 1000, 1300, 5000, 5100], [(0, 1500), (5000, 5250)])
        np.testing.assert_allclose(result[0][0], [0, 1000, 1500])
        np.testing.assert_allclose(result[0][1], [3, 4])
        np.testing.assert_allclose(result[1][0], [5000, 5250])
        np.testing.assert_allclose(result[1][1], [8])

    def test_recording_windows_require_verified_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = root / 'combinato' / 'A'
            channel.mkdir(parents=True)
            run = {'sample_rate_hz': 1000, 'source_sample_interval': [100, 2100],
                   'time_origin': 'H5 event times in milliseconds from sorting start at source sample 100.'}
            (channel.parent / 'RUN.json').write_text(json.dumps(run))
            self.assertEqual(recording_windows(channel / 'data_A.h5'), [(0.0, 2000.0)])
            run['time_origin'] = 'unknown origin'
            (channel.parent / 'RUN.json').write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                recording_windows(channel / 'data_A.h5')

    def test_rms_converts_units_and_preserves_gap(self):
        class Source:
            sample_rate = 1000
            uv_per_count = 0.5
            data = np.r_[np.ones(100)*2, np.ones(100)*4, np.ones(100)*6]
            parts = ({'combined_start': 0, 'combined_stop': 200, 'time_start_ms': 0},
                     {'combined_start': 200, 'combined_stop': 300, 'time_start_ms': 3000})
        with patch('spike_review.combinato_rate_trace.source_for_sort', return_value=Source()):
            traces = rms_trace('unused', Event())
            np.testing.assert_allclose(traces[0][0], [50, 150])
            np.testing.assert_allclose(traces[0][1], [1, 2])
            np.testing.assert_allclose(traces[1][0], [3050])
            np.testing.assert_allclose(traces[1][1], [3])
            cancelled = Event(); cancelled.set()
            self.assertIsNone(rms_trace('unused', cancelled))


if __name__ == '__main__':
    unittest.main()
