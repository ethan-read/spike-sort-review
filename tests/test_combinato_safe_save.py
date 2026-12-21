"""Failure recovery for the locally patched Combinato curation writer."""
import tempfile
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tables

from combinato.manager.manager_cat import SortingFile, SortingManagerGrouped


class SafeSaveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'sort_cat.h5'
        self.groups = np.array([[1, 1], [2, 2]])
        self.types = np.array([[1, 1], [2, 2]])
        with tables.open_file(str(self.path), 'w') as saved:
            for name, array in dict(groups=self.groups, types=self.types,
                                    index=np.arange(4), classes=np.array([1, 1, 2, 2]),
                                    matches=np.zeros(4, dtype=int)).items():
                saved.create_array('/', name, array)
            saved.root._v_attrs.sign = 'pos'
            saved.root._v_attrs.provenance = 'retain me'
        self.sorting = SortingFile(str(self.path))
        self.addCleanup(lambda: self.sorting.h5fid.close() if self.sorting.h5fid.isopen else None)
        self.new_groups = np.array([[1, 3], [2, 3]])
        self.new_types = np.array([[3, 1]])

    def test_single_event_at_start_of_window_is_loaded(self):
        data_path = self.path.parent / 'data_test.h5'
        with tables.open_file(str(data_path), 'w') as data:
            data.create_group('/', 'pos')
            data.create_array('/pos', 'times', np.arange(4) * 10.)
            data.create_array('/pos', 'spikes', np.arange(8).reshape(4, 2))
        manager = SortingManagerGrouped(str(data_path))
        self.addCleanup(manager.h5datafile.close)
        manager.sorting = self.sorting
        for start, cluster in [(0, 1), (2, 2)]:
            with self.subTest(start=start):
                manager.set_sign_times_spikes('pos', start, start + 1)
                groups = manager.get_groups()
                self.assertEqual(set(groups), {cluster})
                event = groups[cluster][cluster]
                np.testing.assert_array_equal(event['times'], [10. * start])
                np.testing.assert_array_equal(event['spikes'], [[2 * start, 2 * start + 1]])

    def assert_saved(self, groups, types):
        if self.sorting.h5fid.isopen:
            self.sorting.h5fid.flush()
        snapshot = self.path.parent / 'verify.h5'
        if self.sorting.h5fid.isopen:
            self.sorting.snapshot(snapshot)
        else:
            shutil.copyfile(self.path, snapshot)
        with tables.open_file(str(snapshot), 'r') as saved:
            np.testing.assert_array_equal(saved.root.groups[:], groups)
            np.testing.assert_array_equal(saved.root.types[:], types)
            np.testing.assert_array_equal(saved.root.classes[:], [1, 1, 2, 2])
            self.assertEqual(saved.root._v_attrs.provenance, 'retain me')
        self.assertEqual(list(self.path.parent.glob('.sort-save-*')), [])

    def test_write_failure_preserves_both_tables_and_allows_retry(self):
        with patch.object(tables.File, 'create_array', side_effect=OSError('disk write failed')):
            with self.assertRaisesRegex(OSError, 'disk write failed'):
                self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.groups, self.types)
        self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.new_groups, self.new_types)

    def test_replace_failure_reopens_original_and_allows_retry(self):
        with patch('combinato.manager.manager_cat.os.replace', side_effect=OSError('replace failed')):
            with self.assertRaisesRegex(OSError, 'replace failed'):
                self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assertTrue(self.sorting.h5fid.isopen)
        self.assert_saved(self.groups, self.types)
        self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.new_groups, self.new_types)

    def test_reopen_failure_after_commit_can_be_retried(self):
        open_file = tables.open_file

        def fail_reopen(path, *args, **kwargs):
            if Path(path).resolve() == self.path.resolve():
                raise OSError('reopen failed')
            return open_file(path, *args, **kwargs)

        with patch('combinato.manager.manager_cat.tables.open_file', side_effect=fail_reopen):
            with self.assertRaisesRegex(OSError, 'reopen failed'):
                self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.new_groups, self.new_types)
        self.sorting.save_groups_and_types(self.groups, self.types)
        self.assert_saved(self.groups, self.types)

    def test_repeated_saves_update_the_replacement_file(self):
        self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.sorting.save_groups_and_types(self.groups, self.types)
        self.assert_saved(self.groups, self.types)

    def test_flush_to_disk_failure_preserves_the_saved_file(self):
        with patch('combinato.manager.manager_cat.os.fsync', side_effect=OSError('flush failed')):
            with self.assertRaisesRegex(OSError, 'flush failed'):
                self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.groups, self.types)
        self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.new_groups, self.new_types)

    def test_read_only_handle_cannot_replace_the_sorting(self):
        self.sorting.h5fid.close()
        self.sorting.h5fid = tables.open_file(str(self.path), 'r')
        with self.assertRaises(tables.FileModeError):
            self.sorting.save_groups_and_types(self.new_groups, self.new_types)
        self.assert_saved(self.groups, self.types)


if __name__ == '__main__':
    unittest.main()
