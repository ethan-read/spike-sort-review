import hashlib
import json
import shutil
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import patch

from spike_review import datasets
from portable_fixture import make_run


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.workspace = self.root / "workspace"
        self.data.mkdir()

    def scan(self):
        return datasets.scan(self.data, workspace=self.workspace)

    def open(self, records, uid="one"):
        return datasets.open_run(records, uid, {}, cancel=Event())

    def test_moved_folder_and_independent_review_copy(self):
        run = make_run(self.data)
        moved = self.root / "moved"
        shutil.move(str(self.data), moved)
        self.data = moved
        records, errors = self.scan()
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 2)
        opened = self.open(records)
        self.assertTrue(all(datasets.available(r) for r in opened))
        self.assertTrue(all(Path(r["datafile"]).is_relative_to(moved.resolve()) for r in opened))
        self.assertFalse(run.exists())
        for r in opened:
            self.assertTrue((Path(r["sortdir"]) / "sort_cat.h5").is_file())
            self.assertTrue(Path(r["sortdir"]).resolve().is_relative_to(self.workspace.resolve()))
        copy = Path(opened[0]["sortdir"]) / "sort_cat.h5"
        copy.write_bytes(b"review")
        self.open(records)
        self.assertEqual(copy.read_bytes(), b"review")

    def test_bad_trace_checksum_disables_trace_only(self):
        run = make_run(self.data)
        voltage = run / "voltage.npy"
        with voltage.open("ab") as stream:
            stream.write(b"changed")
        records, errors = self.scan()
        self.assertEqual(errors, [])
        opened = self.open(records)
        self.assertTrue(all(not datasets.available(r) for r in opened))
        self.assertTrue(all("checksum" in r["trace_status"].lower() for r in opened))
        self.assertEqual(len(opened), 2)

    def test_missing_trace_preserves_sort(self):
        run = make_run(self.data, trace=False)
        records, errors = self.scan()
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 2)
        self.assertTrue(all(not datasets.available(r) for r in self.open(records)))
        self.assertFalse((run / "trace.json").exists())

    def test_duplicate_sort_ids_are_rejected(self):
        run = make_run(self.data)
        shutil.copytree(run, self.data / "duplicate")
        records, errors = self.scan()
        self.assertEqual(records, [])
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("Conflicting sort ID" in e for e in errors))

    def test_duplicate_trace_ids_are_ambiguous(self):
        run = make_run(self.data)
        other = self.data / "duplicate"
        other.mkdir()
        shutil.copy(run / "trace.json", other / "trace.json")
        records, errors = self.scan()
        self.assertEqual(errors, [])
        self.assertTrue(all("Ambiguous" in r["trace_status"] for r in records))
        self.assertTrue(all(not datasets.available(r) for r in self.open(records)))

    def test_sources_are_unchanged_by_open_and_review(self):
        run = make_run(self.data)

        def snapshot():
            return {p.relative_to(run): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in run.rglob("*") if p.is_file()}

        before = snapshot()
        records, errors = self.scan()
        self.assertEqual(errors, [])
        self.open(records)
        self.assertEqual(snapshot(), before)

    def test_scan_does_not_hash_voltage(self):
        run = make_run(self.data)
        with patch.object(datasets, "digest", wraps=datasets.digest) as digest:
            records, errors = self.scan()
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 2)
        self.assertNotIn(run / "voltage.npy", [call.args[0] for call in digest.call_args_list])

    def test_cancelled_scan_and_open(self):
        make_run(self.data)
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            datasets.scan(self.data, workspace=self.workspace, cancel=cancel)
        records, errors = self.scan()
        self.assertEqual(errors, [])
        with self.assertRaises(CancelledError):
            datasets.open_run(records, "one", {}, cancel=cancel)
        self.assertFalse(self.workspace.exists())

    def test_trace_identity_mismatch(self):
        run = make_run(self.data)
        path = run / "trace.json"
        meta = json.loads(path.read_text())
        meta["channel"] = "B1"
        path.write_text(json.dumps(meta))
        records, errors = self.scan()
        self.assertEqual(errors, [])
        self.assertTrue(all("identity mismatch" in r["trace_status"] for r in self.open(records)))

    def test_compatible_channels_require_verified_clock(self):
        make_run(self.data)
        make_run(self.data, uid="two", channel="A2")
        records, errors = self.scan()
        self.assertEqual(errors, [])
        opened = self.open(records)
        self.assertEqual(set(datasets.wires(opened[0], opened)), {"A1", "A2"})
