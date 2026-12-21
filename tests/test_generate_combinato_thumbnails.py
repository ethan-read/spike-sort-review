"""Backfill preserves sorting files and displays only complete 3 ms windows."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import h5py
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QImage
from spike_review.generate_combinato_thumbnails import generate


class ThumbnailBackfillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_writes_wide_images_without_changing_curation_or_existing_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data_A.h5"
            sorting = root / "sort_pos_review"
            sorting.mkdir()
            catalog = sorting / "sort_cat.h5"
            with h5py.File(data, "w") as f:
                f["pos/times"] = [1.0, 4.0, 7.0]
                f["pos/spikes"] = np.tile(np.linspace(-10, 10, 64), (3, 1))
            with h5py.File(catalog, "w") as f:
                f["index"] = [0, 1, 2]
                f["classes"] = [1, 1, 1]
                f["matches"] = [0, 1, 2]
                f["groups"] = [[1, 2]]
                f["types"] = [[2, 1]]
                f.attrs["sign"] = "pos"
            original = sorting / "class_001.png"
            original.write_bytes(b"old image")
            digest = hashlib.sha256(catalog.read_bytes()).digest()
            source = SimpleNamespace(
                data=np.arange(1000, dtype=np.int16), sample_rate=32000, uv_per_count=0.1, parts=()
            )
            with patch("spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source):
                result = generate(data, [sorting])
                self.assertEqual(len(result), 1)
                image = QImage(str(sorting / "class_001_minus1_5_plus1_5ms.png"))
                self.assertEqual((image.width(), image.height()), (720, 360))
                self.assertEqual(generate(data, [sorting]), [])
            self.assertEqual(hashlib.sha256(catalog.read_bytes()).digest(), digest)
            self.assertEqual(original.read_bytes(), b"old image")
            self.assertEqual(list(sorting.glob(".thumbnail-*")), [])
