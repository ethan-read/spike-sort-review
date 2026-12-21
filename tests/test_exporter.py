"""Legacy inputs are built locally. No research files are needed."""

import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

import h5py
import numpy as np

from portable_fixture import make_run
from spike_review import datasets, exporter, mask_io


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "source files"
        self.folder = self.src / "method"
        self.folder.mkdir(parents=True)
        self.out = self.root / "review snapshot"
        self.runs = [("Version A", self.folder)]
        self.manifest = dict(
            subject="subject_91",
            session="day",
            segment="full",
            sample_rate_hz=32000,
            source_sample_start=0,
            source_sample_stop_exclusive=64000,
            uv_per_count=0.5,
            targets={},
            source_clock="clock.npz",
            method="test method",
        )
        self.clock()
        self.add_channel("A1")

    def clock(self, gap=False):
        timestamps = np.arange(125) * 16000
        if gap:
            timestamps[30:] += 1000
        np.savez(
            self.folder / "clock.npz",
            packet_timestamps_us=timestamps,
            source_sample_starts=np.arange(125) * 512,
            valid_sample_counts=np.full(125, 512),
            sample_rate_hz=32000,
        )

    def add_channel(self, ch):
        base = make_run(self.folder, uid=ch, channel=ch)
        dest = base / "combinato" / ch
        dest.mkdir(parents=True)
        (base / "events.h5").rename(dest / f"data_{ch}.h5")
        for sign in ("pos", "neg"):
            catalog = dest / f"sort_{sign}_review" / "sort_cat.h5"
            catalog.parent.mkdir()
            (base / f"sort_{sign}.h5").rename(catalog)
            with h5py.File(catalog, "a") as f:
                f["groups_orig"] = f["groups"][:]
                f["types_orig"] = f["types"][:]
                f["types"][0, 1] = -1
                f.attrs["comment"] = "private"
                f["curation/original_classes"] = f["classes"][:]
                f["curation/edit_history"] = [42]
                f["classes"][0] = 44
        mask = np.ones(64000, bool)
        mask[100:300] = False
        mask_io.save_mask(base / "valid.h5", mask)
        m = self.manifest
        target = m["targets"][ch] = dict(
            trace=ch + "/voltage.npy", valid_mask=ch + "/valid.h5"
        )
        exporter.write_json(self.folder / "MANIFEST.json", m)
        run = {
            k: m[k]
            for k in ("subject", "session", "segment", "sample_rate_hz", "uv_per_count")
        }
        run.update(
            input_manifest="MANIFEST.json",
            channel=ch,
            source_sample_interval=[0, 64000],
            trace=target["trace"],
            mask=target["valid_mask"],
            extracted_counts=dict(pos=24, neg=24),
            software_filter=False,
            denoise=False,
            timestamp_units="HDF5 event times are ms since first retained sample",
            clustering_status=dict(pos="clustered", neg="clustered"),
            seed=42,
        )
        exporter.write_json(dest.parent / "RUN.json", run)

    def test_separate_trace_downloads(self):
        for name in ("blocked", "spectral"):
            import shutil

            shutil.copytree(self.folder, self.src / name / "segment")
        runs = [(name, self.src / name / "segment") for name in ("blocked", "spectral")]
        # Give the two otherwise identical synthetic inputs distinct identities.
        manifest = runs[0][1] / "MANIFEST.json"
        exporter.write_json(manifest, dict(self.manifest, method="regression"))
        exporter.export(self.src, self.out, runs)
        traces = self.out / "traces"
        for file in self.out.glob("core/*/sort.json"):
            meta = datasets.read(file)
            folder = self.out / ("traces-" + meta["method_id"])
            folder.mkdir()
            uid = meta["source"]["id"][:24]
            (traces / uid).rename(folder / uid)
            exporter.write_json(folder / "checksums.json", exporter.hashes(folder))
        traces.rename(self.root / "old")
        self.assertEqual(exporter.validate(self.out)["sorts"], 2)
        (self.out / "traces-si").rename(self.root / "optional")
        self.assertEqual(exporter.validate(self.out)["sorts"], 2)
        (self.out / "traces-lrr").rename(self.out / "traces-subject-91-lrr")
        self.assertEqual(exporter.validate(self.out)["sorts"], 2)
        next(self.out.rglob("voltage.srv")).unlink()
        with self.assertRaisesRegex(ValueError, "checksums"):
            exporter.validate(self.out)

    def test_recording_and_channel_exports(self):
        self.add_channel("A2")
        before = exporter.hashes(self.src)
        result = exporter.export(self.src, self.out, self.runs)
        self.assertEqual(result["polarities"], 4)
        self.assertEqual(before, exporter.hashes(self.src))
        records, errors = datasets.scan(self.out, self.root / "review")
        self.assertFalse(errors)
        r = next(r for r in records if r["channel"] == "A2")
        key = r["run_key"]
        viewed = datasets.open_run(records, key, {}, cancel=Event())
        self.assertTrue(datasets.capabilities(viewed[0], viewed)["stack"])
        self.assertFalse(datasets.mask_data(viewed[0])[100])
        with h5py.File(viewed[0]["mask"], "r") as f:
            np.testing.assert_array_equal(
                f["excluded_sample_ranges_v1"][:], [[100, 300]]
            )
        with h5py.File(r["baseline"]) as f:
            self.assertEqual(f["types"][0, 1], -1)
            self.assertEqual(f["types_orig"][0, 1], 1)
            self.assertEqual(f["classes"][0], 1)
            self.assertNotIn("comment", f.attrs)
            self.assertNotIn("curation", f)
        minimal = self.root / "moved"
        result = exporter.export(self.src, minimal, self.runs, ["A2"], core_only=True)
        self.assertEqual(result["sorts"], 1)
        self.assertFalse((minimal / "traces").exists())
        same, _ = datasets.scan(minimal, self.root / "review")
        self.assertEqual(same[0]["run_key"], key)
        self.assertFalse(datasets.available(same[0]))
        with self.assertRaises(ValueError):
            exporter.export(self.src, self.out, self.runs)
        with r["baseline"].open("ab") as f:
            f.write(b"unexpected")
        with self.assertRaisesRegex(ValueError, "checksums"):
            exporter.validate(self.out)

    def test_reviewed_groups_and_automatic_fallback(self):
        source = self.folder / "A1/combinato/A1/sort_pos_review/sort_cat.h5"
        with h5py.File(source, "a") as f:
            f["groups"][1, 1] = 2
        for automatic in (False, True):
            folder = self.root / str(automatic)
            exporter.export(
                self.src, folder, self.runs, core_only=True, automatic=automatic
            )
            records, errors = datasets.scan(folder, self.root / "review")
            self.assertFalse(errors)
            opened = datasets.open_run(
                records, records[0]["run_key"], {}, cancel=Event()
            )
            record = next(r for r in opened if r["sign"] == "pos")
            meta = datasets.read(record["manifest"])
            self.assertEqual(
                meta["provenance"]["baseline"],
                "automatic" if automatic else "saved_groups",
            )
            with h5py.File(Path(record["sortdir"]) / "sort_cat.h5") as f:
                self.assertEqual(f["groups"][1, 1], 1 if automatic else 2)
                self.assertEqual(f["types"][0, 1], 1 if automatic else -1)
                self.assertEqual(f["types"][1, 1], 2)
                self.assertEqual(f["groups_orig"][1, 1], 1)
                self.assertNotIn("curation", f)
                self.assertNotIn("comment", f.attrs)

    def test_shared_source_and_duplicate_label_protection(self):
        exporter.export(self.src, self.out, self.runs + [("Version B", self.folder)])
        self.assertEqual(len(list(self.out.rglob("trace.json"))), 1)
        self.assertEqual(exporter.validate(self.out)["sorts"], 2)
        with self.assertRaises(FileExistsError):
            exporter.export(self.src, self.root / "collision", self.runs * 2)
        self.assertFalse((self.root / "collision").exists())

    def test_gap_filter_and_root_escape_fail_closed(self):
        self.clock(True)
        with self.assertRaisesRegex(ValueError, "gap"):
            exporter.export(self.src, self.out, self.runs)
        self.clock()
        path = self.folder / "A1/combinato/RUN.json"
        run = json.loads(path.read_text())
        run["software_filter"] = True
        exporter.write_json(path, run)
        with self.assertRaisesRegex(ValueError, "filtering"):
            exporter.export(self.src, self.out, self.runs)
        run["software_filter"] = False
        run["input_manifest"] = str(self.root / "other.json")
        exporter.write_json(self.root / "other.json", {})
        exporter.write_json(path, run)
        with self.assertRaisesRegex(ValueError, "outside"):
            exporter.export(self.src, self.out, self.runs)
        self.assertFalse(self.out.exists())

    def test_single_source_archive(self):
        path = self.folder / "A1/combinato/RUN.json"
        run = json.loads(path.read_text())
        data = np.load(self.folder / "A1/voltage.npy")
        np.savez_compressed(
            self.src / "single.npz",
            clean_counts=data,
            sampling_rate_hz=32000,
            uv_per_count=0.5,
            source_sample_start=0,
        )
        sources = [dict(path="single.npz", sample_count=len(data))]
        run["trace"] = dict(sources=sources, format="npz", assembly="single")
        self.manifest["targets"]["A1"]["trace_sources"] = sources
        exporter.write_json(self.folder / "MANIFEST.json", self.manifest)
        exporter.write_json(path, run)
        exporter.export(self.src, self.out, self.runs, npy=True)
        np.testing.assert_array_equal(
            np.load(next(self.out.rglob("voltage.npy"))), data
        )

    def test_segmented_archives_keep_exact_samples(self):
        path = self.folder / "A1/combinato/RUN.json"
        run = json.loads(path.read_text())
        data = np.load(self.folder / "A1/voltage.npy")
        parts = []
        sources = []
        for i in range(2):
            start = i * 32000
            parts.append(
                dict(
                    combined_start=start,
                    combined_stop=start + 32000,
                    source_sample_start=start,
                    time_start_ms=i * 1000,
                )
            )
            np.savez_compressed(
                self.src / f"{i}.npz",
                clean_counts=data[start : start + 32000],
                sampling_rate_hz=32000,
                uv_per_count=0.5,
                source_sample_start=start,
            )
            sources.append(
                dict(path=f"{i}.npz", sample_count=32000, source_sample_start=start)
            )
        run["concatenated_segments"] = parts
        run["trace"] = dict(
            sources=sources,
            format="npz",
            assembly="concatenate_in_list_order",
            array_key="clean_counts",
        )
        self.manifest["targets"]["A1"]["trace_sources"] = sources
        exporter.write_json(self.folder / "MANIFEST.json", self.manifest)
        exporter.write_json(path, run)
        exporter.export(self.src, self.out, self.runs)
        run["trace"]["assembly"] = "single"
        exporter.write_json(path, run)
        with self.assertRaisesRegex(ValueError, "Unverified source assembly"):
            exporter.export(self.src, self.root / "invalid", self.runs)
        run["trace"]["assembly"] = "concatenate_in_list_order"
        exporter.write_json(path, run)
        records, errors = datasets.scan(self.out, self.root / "review")
        self.assertFalse(errors)
        r = records[0]
        cache = {}
        datasets._verify_trace(r, cache, Event())
        self.assertEqual(r["source"].data.step, 3200)
        np.testing.assert_array_equal(r["source"].data[:], data)
        legacy = self.root / "old viewer"
        exporter.export(self.src, legacy, self.runs, npy=True)
        old, _ = datasets.scan(legacy, self.root / "review")
        self.assertEqual(old[0]["source_ref"], r["source_ref"])
        np.testing.assert_array_equal(np.load(next(legacy.rglob("voltage.npy"))), data)
        with r["source"].path.open("ab") as f:
            f.write(b"damage")
        with self.assertRaises(ValueError):
            r["source"].data[:1]
        viewed = datasets.open_run(records, r["run_key"], cache, cancel=Event())
        self.assertTrue(all(not datasets.available(item) for item in viewed))
