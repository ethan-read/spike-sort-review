"""Regression checks for saved mask timing and recording gaps."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event

import numpy as np

from spike_review.combinato_mask_regions import masked_intervals
from spike_review.mask_io import save_mask


class MaskRegionTests(unittest.TestCase):
    def test_combined_segments_preserve_gap_and_sample_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = root / 'combinato' / 'A'
            channel.mkdir(parents=True)
            save_mask(root / 'mask.h5', np.array([1, 0, 0, 1, 0, 0, 1, 1], dtype=bool))
            parts = [{'combined_start': 0, 'combined_stop': 4, 'time_start_ms': 0},
                     {'combined_start': 4, 'combined_stop': 8, 'time_start_ms': 10000}]
            manifest = {'sample_rate_hz': 1000, 'source_sample_start': 100,
                        'source_sample_stop_exclusive': 112, 'concatenated_segments': parts}
            (root / 'MANIFEST.json').write_text(json.dumps(manifest))
            run = {'input_manifest': str(root / 'MANIFEST.json'), 'mask': 'mask.h5',
                   'source_sample_interval': [100, 112], 'sample_rate_hz': 1000,
                   'timestamp_units': 'HDF5 event times are ms since first retained sample',
                   'concatenated_segments': parts}
            (channel.parent / 'RUN.json').write_text(json.dumps(run))
            result = masked_intervals(channel / 'data_A.h5', Event())
            np.testing.assert_allclose(result, [[1, 3], [10000, 10002]])
            cancelled = Event(); cancelled.set()
            self.assertIsNone(masked_intervals(channel / 'data_A.h5', cancelled))
            run['mask'] = 'missing.h5'
            (channel.parent / 'RUN.json').write_text(json.dumps(run))
            with self.assertRaises(FileNotFoundError):
                masked_intervals(channel / 'data_A.h5', Event())

    def test_exclusion_crossing_processing_chunk_is_one_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = root / 'combinato' / 'A'
            channel.mkdir(parents=True)
            mask = np.ones(2_000_004, dtype=bool)
            mask[1_999_999:2_000_003] = False
            save_mask(root / 'mask.h5', mask)
            manifest = {'sample_rate_hz': 1000, 'source_sample_start': 0,
                        'source_sample_stop_exclusive': len(mask)}
            (root / 'MANIFEST.json').write_text(json.dumps(manifest))
            run = {'input_manifest': str(root / 'MANIFEST.json'), 'mask': 'mask.h5',
                   'source_sample_interval': [0, len(mask)], 'sample_rate_hz': 1000,
                   'timestamp_units': 'HDF5 event times are ms since first retained sample'}
            (channel.parent / 'RUN.json').write_text(json.dumps(run))
            np.testing.assert_allclose(masked_intervals(channel / 'data_A.h5', Event()),
                                       [[1_999_999, 2_000_003]])

    def test_no_saved_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = Path(tmp) / 'combinato' / 'A'
            channel.mkdir(parents=True)
            (channel.parent / 'RUN.json').write_text('{}')
            self.assertIsNone(masked_intervals(channel / 'data_A.h5', Event()))


if __name__ == '__main__':
    unittest.main()
