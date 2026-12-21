"""Tests for lightweight Git-friendly results exports (metadata, event times, plots)."""

import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

import h5py
import numpy as np

from portable_fixture import make_run
from spike_review import cli, datasets, results_export
from spike_review.combinato_browser.manual import event_digest
from spike_review.combinato_browser.note_store import NoteStore


class ResultsExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dataset = self.root / "dataset"
        self.workspace = self.root / "workspace"
        self.dest = self.root / "results-repo"
        make_run(self.dataset, uid="one", channel="A1", trace=False)
        # Include an artifact group (-1) in addition to MU (1) and SU (2).
        for path in (self.dataset / "one").glob("sort_*.h5"):
            with h5py.File(path, "r+") as h:
                del h["groups"]
                del h["types"]
                h["groups"] = np.array([[1, -1], [2, 1], [3, 2]], dtype=np.int64)
                h["types"] = np.array([[-1, -1], [1, 1], [2, 2]], dtype=np.int64)

    def test_default_export_contains_only_lightweight_outputs_and_excludes_notes(self):
        # Create a private review with an edited type and a note.
        records, errors = datasets.scan(self.dataset, self.workspace)
        self.assertFalse(errors)
        opened = datasets.open_run(records, "one", {}, voltage=False, cancel=Event())
        pos = next(r for r in opened if r["sign"] == "pos")
        with h5py.File(Path(pos["sortdir"]) / "sort_cat.h5", "r+") as h:
            types = h["types"][:]
            types[types[:, 0] == 1, 1] = 2  # Promote group 1 from MU to SU
            h["types"][:] = types
        store = NoteStore(self.workspace / "outputs/combinato_group_notes")
        store.stage(
            (pos["sortdir"], 1),
            [2],
            "Clear burst",
            confidence="high",
            event_digest=event_digest(np.arange(8, 16)),
        )
        self.assertFalse(store.flush())

        summary = results_export.export_results(
            self.dataset, self.dest, workspace=self.workspace
        )
        self.assertEqual(summary["sorts"], 2)
        self.assertEqual(summary["groups"], 6)
        self.assertEqual(summary["plots"], 4)  # SU/MU only by default
        self.assertEqual(summary["notes"], 0)
        self.assertFalse((self.dest / "shared-notes.json").exists())

        for p in self.dest.rglob("*"):
            if p.is_file():
                self.assertIn(p.suffix.lower(), {".json", ".txt", ".md", ".png"})
                self.assertNotIn("class_", p.name)

        manifest = json.loads((self.dest / "manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(manifest["thumbnails_included"])
        self.assertFalse(manifest["notes_included"])
        self.assertNotIn(str(self.root), (self.dest / "manifest.json").read_text(encoding="utf-8"))

        pos_entry = next(s for s in manifest["sorts"] if s["sign"] == "pos")
        self.assertEqual(pos_entry["catalog_source"], "review")
        meta_path = self.dest / pos_entry["metadata_file"]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        g1 = next(g for g in meta["groups"] if g["group_id"] == 1)
        self.assertEqual(g1["group_type_name"], "su")
        self.assertNotIn("confidence", g1)
        self.assertIsNotNone(g1["mean_rate_hz"])
        self.assertIsNotNone(g1["plot_file"])
        self.assertTrue((meta_path.parent / g1["plot_file"]).is_file())
        self.assertGreater((meta_path.parent / g1["plot_file"]).stat().st_size, 1000)

        g_art = next(g for g in meta["groups"] if g["group_id"] == -1)
        self.assertEqual(g_art["group_type_name"], "artifact")
        self.assertIsNone(g_art["plot_file"])

        loaded = np.loadtxt(meta_path.parent / g1["event_times_file"], comments="#")
        np.testing.assert_allclose(loaded, np.arange(8, 16) * 50.0 + 10.0)

    def test_include_notes_author_and_baseline_flag(self):
        records, _ = datasets.scan(self.dataset, self.workspace)
        opened = datasets.open_run(records, "one", {}, voltage=False, cancel=Event())
        pos = next(r for r in opened if r["sign"] == "pos")
        store = NoteStore(self.workspace / "outputs/combinato_group_notes")
        store.stage(
            (pos["sortdir"], 2),
            [3],
            "Nice unit",
            confidence="high",
            event_digest=event_digest(np.arange(16, 24)),
        )
        # Stale note with mismatched event_digest should be omitted.
        store.stage(
            (pos["sortdir"], 1),
            [2],
            "Stale note",
            confidence="low",
            event_digest=event_digest([0]),
        )
        self.assertFalse(store.flush())

        summary = results_export.export_results(
            self.dataset,
            self.dest,
            workspace=self.workspace,
            channels=["A1"],
            candidates_only=True,
            plots=False,
            include_notes=True,
            author="Ethan",
        )
        self.assertEqual(summary["groups"], 4)
        self.assertEqual(summary["plots"], 0)
        self.assertEqual(summary["notes"], 1)
        shared = datasets.shared_notes(self.dest / "shared-notes.json")
        self.assertEqual(shared[("one", "pos")][2][1], "Nice unit\n- Ethan")

        # --use-baseline ignores workspace notes and edits.
        base_out = self.root / "baseline-out"
        base_summary = results_export.export_results(
            self.dataset,
            base_out,
            workspace=self.workspace,
            use_baseline=True,
            include_notes=True,
            all_plots=True,
        )
        self.assertEqual(base_summary["notes"], 0)
        self.assertEqual(base_summary["plots"], 6)

    def test_replace_preserves_git_dir_and_cli_works(self):
        self.dest.mkdir()
        git_marker = self.dest / ".git" / "HEAD"
        git_marker.parent.mkdir()
        git_marker.write_text("ref: refs/heads/main\n", encoding="utf-8")
        other = self.dest / "KEEP.md"
        other.write_text("keep\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "not empty"):
            results_export.export_results(
                self.dataset, self.dest, workspace=self.workspace, plots=False
            )
        results_export.export_results(
            self.dataset, self.dest, workspace=self.workspace, plots=False, replace=True
        )
        self.assertEqual(git_marker.read_text(encoding="utf-8"), "ref: refs/heads/main\n")
        self.assertEqual(other.read_text(encoding="utf-8"), "keep\n")
        with self.assertRaisesRegex(ValueError, "not empty"):
            results_export.export_results(
                self.dataset, self.dest, workspace=self.workspace, plots=False
            )
        rc = cli.main(
            [
                "export-results",
                str(self.dataset),
                str(self.dest),
                "--no-plots",
                "--replace",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(git_marker.read_text(encoding="utf-8"), "ref: refs/heads/main\n")
        self.assertEqual(other.read_text(encoding="utf-8"), "keep\n")

    def test_missing_segments_exports_without_crash(self):
        path = self.dataset / "one" / "sort.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        del meta["segments"]
        path.write_text(json.dumps(meta), encoding="utf-8")
        results_export.export_results(
            self.dataset, self.dest, workspace=self.workspace, candidates_only=True
        )
        manifest = json.loads((self.dest / "manifest.json").read_text(encoding="utf-8"))
        sort_meta = json.loads(
            (self.dest / manifest["sorts"][0]["metadata_file"]).read_text(encoding="utf-8")
        )
        self.assertIsNone(sort_meta["groups"][0]["mean_rate_hz"])


if __name__ == "__main__":
    unittest.main()
