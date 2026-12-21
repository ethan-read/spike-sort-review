"""Round-trip and indexing checks for the compressed mask store."""

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from spike_review.mask_io import CHUNK_SAMPLES, create_mask, open_mask, save_mask


class MaskIOTests(unittest.TestCase):
    def test_writer_and_reader_preserve_values_with_gzip_chunks(self):
        source = np.zeros(23, dtype=bool)
        source[[0, 5, 6, 7, 16, 22]] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.h5"
            with create_mask(path, shape=source.shape, chunk_samples=7) as writer:
                writer[:9] = source[:9]
                writer[9:] = source[9:]
            with h5py.File(path, "r") as h5:
                self.assertEqual(h5.attrs["schema_version"], 1)
                self.assertEqual(h5["mask"].compression, "gzip")
                self.assertEqual(h5["mask"].compression_opts, 6)
                self.assertEqual(h5["mask"].chunks, (7,))
                self.assertTrue(h5["mask"].fletcher32)
            mask = open_mask(path)
            self.assertEqual(mask.shape, source.shape)
            self.assertEqual(mask.dtype, np.dtype(bool))
            np.testing.assert_array_equal(np.asarray(mask), source)
            np.testing.assert_array_equal(np.concatenate(list(mask.iter_chunks())), source)

    def test_numpy_indexing_order_duplicates_and_chunk_boundaries(self):
        source = np.arange(31) % 4 == 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.h5"
            save_mask(path, source, chunk_samples=8)
            mask = open_mask(path)
            np.testing.assert_array_equal(mask[6:19], source[6:19])
            np.testing.assert_array_equal(mask[18:3:-2], source[18:3:-2])
            indices = np.array([19, 2, 19, -1, 8, 2])
            np.testing.assert_array_equal(mask[indices], source[indices])
            np.testing.assert_array_equal(mask[...], source[...])
            np.testing.assert_array_equal(mask[None, :], source[None, :])
            with self.assertRaises(IndexError):
                mask[np.array([np.iinfo(np.uint64).max], dtype=np.uint64)]
            np.testing.assert_array_equal(mask[source], source[source])
            self.assertEqual(mask[-1], source[-1])
            self.assertEqual(mask.sum(), source.sum())
            self.assertEqual(mask.mean(), source.mean())
            self.assertEqual(np.count_nonzero(mask), np.count_nonzero(source))
            self.assertIs(type(np.count_nonzero(mask)), int)
            self.assertEqual(np.sum(mask), np.sum(source))
            where = np.arange(len(source)) % 2 == 0
            self.assertEqual(mask.sum(where=where), source.sum(where=where))
            self.assertEqual(np.sum(mask, where=where), np.sum(source, where=where))
            out = np.zeros((), dtype=np.int64)
            self.assertEqual(mask.sum(out=out), source.sum(out=np.zeros((), dtype=np.int64)))
            self.assertEqual(out, source.sum())
            actual = np.zeros(source.shape, dtype=np.int64)
            expected = np.zeros(source.shape, dtype=np.int64)
            np.add(mask, 1, out=actual, where=mask)
            np.add(source, 1, out=expected, where=source)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(~mask, ~source)
            np.testing.assert_array_equal(mask & source, source)
            np.testing.assert_array_equal(mask.astype(np.uint8), source.astype(np.uint8))
            np.testing.assert_array_equal(np.concatenate([mask, mask]), np.r_[source, source])
            self.assertEqual(CHUNK_SAMPLES, 2_000_000)

    def test_reader_rejects_legacy_or_uncompressed_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "mask.npy"
            np.save(legacy, np.ones(5, dtype=bool))
            with self.assertRaises(ValueError):
                open_mask(legacy)
            path = root / "bad.h5"
            with h5py.File(path, "w") as h5:
                h5.attrs["format_id"] = "place-cell-boolean-mask"
                h5.attrs["schema_version"] = 1
                h5.create_dataset("mask", data=np.ones(5, dtype=bool))
            with self.assertRaises(ValueError):
                open_mask(path)

    def test_failed_array_write_does_not_replace_existing_mask(self):
        source = np.array([True, False, True], dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.h5"
            save_mask(path, source)
            with self.assertRaises(TypeError):
                save_mask(path, np.array([0, 1, 0], dtype=np.uint8))
            np.testing.assert_array_equal(np.asarray(open_mask(path)), source)
            self.assertEqual(list(Path(directory).glob("*.partial.h5")), [])

    def test_aborted_writer_never_publishes_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.h5"
            with self.assertRaises(RuntimeError):
                with create_mask(path, shape=(9,), chunk_samples=4) as writer:
                    writer[:4] = np.ones(4, dtype=bool)
                    raise RuntimeError("simulated interrupted mask build")
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(directory).glob("*.partial.h5")), [])

    def test_atomic_replace_through_alias_preserves_alias(self):
        source = np.array([True, False, True, False], dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "canonical.h5"
            alias = root / "alias.h5"
            save_mask(target, np.zeros_like(source))
            try:
                alias.symlink_to(target.name)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            save_mask(alias, source)
            self.assertTrue(alias.is_symlink())
            np.testing.assert_array_equal(np.asarray(open_mask(alias)), source)


if __name__ == "__main__":
    unittest.main()
