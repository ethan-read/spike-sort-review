import tempfile
import unittest
from pathlib import Path
import numpy as np
from spike_review.combinato_browser.wire_store import save_result, load_result, input_snapshot


class WireStoreTests(unittest.TestCase):
    def test_round_trip_and_input_or_group_changes_invalidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'segment/A/combinato/A'
            directory.mkdir(parents=True)
            record = dict(subject='s', session='day', segment='full', channel='A',
                          version=('x', 'blocked LR'), run_key=str(directory),
                          datafile=str(directory / 'data_A.h5'))
            run = directory.parent / 'RUN.json'
            run.write_text('{}')
            (directory / 'data_A.h5').write_bytes(b'data')
            key = ('sort', 1, (1, 2), 'digest')
            snap = input_snapshot(record, [record])
            result = dict(time_ms=np.array([-1., 0., 1.]), means_uv={('Linear regression', 'A'): np.array([1., 2., 3.])},
                          channels=['A'], events_included=3, events_eligible=3, events_total=3,
                          mask_count=1, source_count=1, unavailable=[])
            save_result(root, key, snap, result)
            loaded = load_result(root, key, snap)
            np.testing.assert_array_equal(loaded['means_uv'][('Linear regression', 'A')], [1., 2., 3.])
            self.assertIsNone(load_result(root, ('sort', 1, (1, 2), 'new-events'), snap))
            run.write_text('{"changed": true}')
            self.assertIsNone(load_result(root, key, input_snapshot(record, [record])))
