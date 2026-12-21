"""Lifecycle and persistence contracts, tested without constructing a GUI."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from spike_review.combinato_browser.note_store import NoteStore
from spike_review.combinato_browser.catalog import SortingCatalog, discover_sortings
from spike_review.combinato_browser.session import LoadedRun
from spike_review.combinato_browser.tasks import BackgroundJob


def wait_for_completion(job):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        completion = job.poll()
        if completion is not None:
            return completion
        time.sleep(0.001)
    raise AssertionError("Background work did not finish")


class RuntimeTests(unittest.TestCase):
    def test_browser_factory_keeps_sibling_modules_importable_after_log_relocation(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                'import spike_review.combinato_session_browser as b; assert b.create_browser_class().__name__ == "SessionBrowser"',
            ],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class BackgroundJobTests(unittest.TestCase):
    def setUp(self):
        self.job = BackgroundJob("browser-test")
        self.addCleanup(self.job.close)

    def test_completion_carries_its_context_key_and_is_delivered_once(self):
        self.job.submit(lambda: 42, key=("sorting", 3))
        result = wait_for_completion(self.job)
        self.assertEqual((result.key, result.value, result.error), (("sorting", 3), 42, None))
        self.assertFalse(self.job.busy)
        self.assertIsNone(self.job.poll())

    def test_worker_errors_are_returned_to_the_gui_thread(self):
        def fail():
            raise ValueError("bad input")

        self.job.submit(fail, key="a")
        result = wait_for_completion(self.job)
        self.assertIsInstance(result.error, ValueError)
        self.assertEqual(str(result.error), "bad input")

    def test_replacing_running_work_cancels_and_discards_the_old_result(self):
        started, release, saw_cancel = Event(), Event(), Event()
        self.addCleanup(release.set)

        def old_worker(cancel):
            started.set()
            if not release.wait(2):
                raise TimeoutError("test did not release worker")
            if cancel.is_set():
                saw_cancel.set()
            return "old result"

        self.job.submit(old_worker, key="old", cancellable=True)
        self.assertTrue(started.wait(2))
        self.job.submit(lambda: "new result", key="new")
        release.set()
        result = wait_for_completion(self.job)
        self.assertEqual((result.key, result.value), ("new", "new result"))
        self.assertTrue(saw_cancel.is_set())
        self.assertIsNone(self.job.poll())

    def test_close_cancels_work_and_rejects_new_submissions(self):
        started, stopped = Event(), Event()

        def worker(cancel):
            started.set()
            if cancel.wait(2):
                stopped.set()
            return "ignored"

        self.job.submit(worker, cancellable=True)
        self.assertTrue(started.wait(2))
        self.job.close()
        self.assertTrue(stopped.wait(2))
        self.assertFalse(self.job.busy)
        self.assertIsNone(self.job.poll())
        self.job.close()
        with self.assertRaises(RuntimeError):
            self.job.submit(lambda: None)


class NoteStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = NoteStore(Path(self.temp.name))
        self.key = ("/example/sort_pos_review", 3)

    def test_roundtrip_preserves_format_identity_and_membership(self):
        self.assertIsNone(self.store.load(self.key))
        classes = [2, 4]
        self.store.stage(self.key, classes, "A note with µV")
        classes.append(6)
        self.assertEqual(self.store.flush(), {})
        loaded = NoteStore(self.store.directory).load(self.key)
        self.assertEqual(
            loaded,
            dict(
                version=1,
                sortdir=self.key[0],
                group_id=3,
                classes_at_note_creation=[2, 4],
                text="A note with µV",
            ),
        )
        self.assertEqual(list(self.store.directory.iterdir()), [self.store.path(self.key)])

    def test_failed_replace_preserves_previous_note_and_pending_text(self):
        self.store.stage(self.key, [2], "saved text")
        self.store.flush()
        self.store.stage(self.key, [2], "unsaved text")
        with patch("spike_review.combinato_browser.note_store.os.replace", side_effect=OSError("disk error")):
            self.assertIn(self.key, self.store.flush())
        self.assertEqual(self.store.load(self.key)["text"], "unsaved text")
        self.assertEqual(NoteStore(self.store.directory).load(self.key)["text"], "saved text")
        self.assertEqual(list(self.store.directory.iterdir()), [self.store.path(self.key)])
        self.assertEqual(self.store.flush(), {})
        self.assertEqual(NoteStore(self.store.directory).load(self.key)["text"], "unsaved text")

    def test_one_failed_note_does_not_drop_other_pending_notes(self):
        other = ("/other/sort_neg_review", 1)
        self.store.stage(self.key, [2], "first")
        self.store.stage(other, [4], "second")
        replace = os.replace

        def selective_replace(source, dest):
            if dest == self.store.path(self.key):
                raise OSError("first note failed")
            return replace(source, dest)

        with patch("spike_review.combinato_browser.note_store.os.replace", side_effect=selective_replace):
            errors = self.store.flush()
        self.assertEqual(set(errors), {self.key})
        self.assertEqual(set(self.store.pending), {self.key})
        self.assertEqual(NoteStore(self.store.directory).load(other)["text"], "second")

    def test_invalid_or_mismatched_note_is_rejected_without_overwriting(self):
        for payload in ([], {"version": 1, "text": "wrong identity"}):
            encoded = json.dumps(payload)
            self.store.path(self.key).write_text(encoded)
            with self.assertRaises(ValueError):
                self.store.load(self.key)
            self.assertEqual(self.store.path(self.key).read_text(), encoded)


class Handle:
    def __init__(self):
        self.isopen = True
        self.closes = 0

    def close(self):
        self.isopen = False
        self.closes += 1


def backend():
    return SimpleNamespace(
        sorting_manager=SimpleNamespace(
            h5datafile=Handle(), sorting=SimpleNamespace(h5fid=Handle())
        )
    )


class LoadedRunTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            dict(polarity=polarity, run_key="run", datafile="data.h5", sortdir="sort_" + polarity)
            for polarity in ("Positive", "Negative")
        ]

    def test_active_identity_is_derived_and_close_releases_both_polarities(self):
        run = LoadedRun.open(self.records, lambda *args: backend())
        opened = [b for b, _ in run.entries.values()]
        self.assertIsNone(run.backend)
        self.assertEqual(run.key, "run")
        run.activate("Negative")
        self.assertIs(run.backend, opened[1])
        self.assertEqual(run.sortdir, "sort_Negative")
        self.assertEqual(run.record["polarity"], "Negative")
        run.close()
        run.close()
        self.assertIsNone(run.backend)
        self.assertIsNone(run.key)
        for b in opened:
            self.assertEqual(b.sorting_manager.h5datafile.closes, 1)
            self.assertEqual(b.sorting_manager.sorting.h5fid.closes, 1)

    def test_failed_second_open_releases_already_prepared_backend(self):
        first = backend()
        with self.assertRaisesRegex(OSError, "second open failed"):
            LoadedRun.open(self.records, Mock(side_effect=[first, OSError("second open failed")]))
        self.assertFalse(first.sorting_manager.h5datafile.isopen)
        self.assertFalse(first.sorting_manager.sorting.h5fid.isopen)

    def test_duplicate_or_mixed_run_selections_do_not_open_files(self):
        factory = Mock()
        for records in (
            [],
            [self.records[0], self.records[0]],
            [self.records[0], dict(self.records[1], run_key="other")],
        ):
            with self.assertRaises(ValueError):
                LoadedRun.open(records, factory)
        factory.assert_not_called()


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.channel = (
            self.root
            / "outputs/sorting_comparison/subject_91/2001-01-02"
            / "blocked/segment_000/A/combinato/A"
        )
        self.channel.mkdir(parents=True)
        (self.channel / "data_A.h5").touch()

    def test_discovery_preserves_channel_run_and_polarity_identity(self):
        for sign in ("pos", "neg"):
            sorting = self.channel / f"sort_{sign}_review"
            sorting.mkdir()
            (sorting / "sort_cat.h5").touch()
        records = discover_sortings(self.root)
        self.assertEqual(len(records), 2)
        self.assertEqual({r["polarity"] for r in records}, {"Positive", "Negative"})
        self.assertEqual({r["channel"] for r in records}, {"A"})
        self.assertEqual({r["segment"] for r in records}, {"Segment 000"})
        self.assertEqual({r["run_key"] for r in records}, {str(self.channel)})
        self.assertEqual(
            {r["version"] for r in records}, {("sorting_comparison", "Blocked LR")}
        )

    def test_summary_cache_detects_atomic_replacement_and_preserves_event_counts(self):
        import numpy as np
        import tables

        sorting = self.channel / "sort_pos_review"
        sorting.mkdir()
        path = sorting / "sort_cat.h5"
        with tables.open_file(str(path), "w") as saved:
            for name, array in dict(
                groups=[[1, 1], [2, 2]], types=[[1, 1], [2, 2]], classes=[1, 1, 1, 2]
            ).items():
                saved.create_array("/", name, np.asarray(array))
        catalog = SortingCatalog(self.root)
        record = catalog.records[0]
        self.assertEqual(catalog.groups_for(record), ((1, 1, 1, 3), (2, 2, 1, 1)))
        with patch.object(tables, "open_file", side_effect=AssertionError("unexpected cache miss")):
            self.assertEqual(catalog.groups_for(record)[0], (1, 1, 1, 3))
        replacement = sorting / "replacement.h5"
        shutil.copy2(path, replacement)
        with tables.open_file(str(replacement), "r+") as saved:
            saved.root.types[0, 1] = -1
        # Preserve the old size/mtime, as a restored file could; inode/ctime
        # must still invalidate the cache after an atomic save/replacement.
        shutil.copystat(path, replacement)
        os.replace(replacement, path)
        self.assertEqual(catalog.groups_for(record), ((1, -1, 1, 3), (2, 2, 1, 1)))


class AutocorrelationTests(unittest.TestCase):
    def test_visible_lags_match_direct_pairs(self):
        import numpy as np
        from spike_review.combinato_browser.calculations import autocorrelogram

        rng = np.random.default_rng(52)
        for span, lag, width in [(800, 200, 1), (24000, 15000, 1), (800, 2000, 200)]:
            times = rng.integers(0, span, 600)
            times[:3] = [0, 0, span - 1]
            bins = times // width
            distances = bins[:, None] - bins
            expected = np.bincount(distances[distances >= 0], minlength=lag // width + 1)
            expected[0] -= len(times)
            np.testing.assert_array_equal(
                autocorrelogram(times, lag, width), expected[:lag // width + 1]
            )


if __name__ == "__main__":
    unittest.main()
