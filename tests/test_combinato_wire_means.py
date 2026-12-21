import unittest
from threading import Event
from concurrent.futures import CancelledError
import numpy as np
from spike_review.combinato_browser.wire_means import event_aligned_means


class WireMeansTests(unittest.TestCase):
    def test_event_cap_is_reproducible_and_shared_by_channels(self):
        rng = np.random.default_rng(42)
        trace = rng.normal(size=40000)
        events = np.arange(100, 39900, 30)
        result = event_aligned_means({"A": trace, "B": trace * 3}, events, 32000)
        repeat = event_aligned_means({"A": trace, "B": trace * 3}, events, 32000)
        self.assertEqual(result["events_included"], 400)
        self.assertEqual(result["events_eligible"], len(events))
        np.testing.assert_array_equal(result["means_uv"]["A"], repeat["means_uv"]["A"])
        np.testing.assert_allclose(result["means_uv"]["B"], result["means_uv"]["A"] * 3)

    def test_event_window_mask_check_matches_interval_reference(self):
        from spike_review.combinato_browser.wire_means import _event_mask_valid

        rng = np.random.default_rng(42)
        mask = rng.random(4000) > 0.05
        parts = [
            dict(combined_start=0, combined_stop=2000, time_start_ms=0.0),
            dict(combined_start=2000, combined_stop=4000, time_start_ms=1982704.204),
        ]
        times = []
        intervals = []
        for part in parts:
            origin = part["time_start_ms"]
            invalid = np.flatnonzero(~mask[part["combined_start"] : part["combined_stop"]])
            times.extend(origin + rng.uniform(-2, 65, 500))
            times.extend(origin + invalid / 32 - 1.25)
            times.extend(origin + (invalid + 1) / 32 + 1.25)
            intervals.extend((origin + i / 32, origin + (i + 1) / 32) for i in invalid)
        times = np.asarray(times)
        expected = np.ones(len(times), dtype=bool)
        for lo, hi in intervals:
            expected &= ~((times + 1.25 >= lo) & (times - 1.25 < hi))
        actual = _event_mask_valid((mask, parts, 32000), times, Event())
        np.testing.assert_array_equal(actual, expected)

    def test_parallel_and_serial_averages_agree_and_release_sources(self):
        class Trace:
            def __init__(self, data):
                self.data = data
                self.released = False

            def __len__(self):
                return len(self.data)

            def __getitem__(self, index):
                return self.data[index]

            def release(self):
                self.released = True

        rng = np.random.default_rng(7)
        arrays = {str(i): rng.normal(size=3000) for i in range(4)}
        times = [100, 500, 1400, 2800]
        serial = event_aligned_means(arrays, times, 32000)
        traces = {key: Trace(value) for key, value in arrays.items()}
        parallel = event_aligned_means(traces, times, 32000, max_workers=2)
        for key in arrays:
            np.testing.assert_array_equal(serial["means_uv"][key], parallel["means_uv"][key])
            self.assertTrue(traces[key].released)

    def test_common_events_mask_edges_and_baseline(self):
        a = np.full(1000, 10.0)
        b = np.full(1000, 20.0)
        a[[200, 500]] += [4, 8]
        b[[200, 500]] += [2, 6]
        mask = np.ones(1000, dtype=bool)
        mask[500] = False
        result = event_aligned_means({"A": a, "B": b}, [5, 200, 500, 995], 32000, {"B": mask})
        self.assertEqual((result["events_total"], result["events_included"]), (4, 1))
        self.assertEqual(result["means_uv"]["A"][40], 4)
        self.assertEqual(result["means_uv"]["B"][40], 2)
        self.assertEqual(result["time_ms"][0], -1.25)
        self.assertEqual(result["time_ms"][-1], 1.25)

    def test_misalignment_or_no_valid_events_rejected(self):
        with self.assertRaises(ValueError):
            event_aligned_means({"A": np.ones(200), "B": np.ones(199)}, [100], 32000)
        with self.assertRaises(ValueError):
            event_aligned_means({"A": np.ones(200)}, [1], 32000)
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            event_aligned_means({"A": np.ones(200)}, [100], 32000, cancel=cancel)

    def test_windows_cannot_cross_concatenated_segment_boundaries(self):
        result = event_aligned_means(
            {"A": np.ones(1000)}, [200, 495, 500, 800], 32000, segments=[(0, 500), (500, 1000)]
        )
        self.assertEqual(result["events_included"], 2)


if __name__ == "__main__":
    unittest.main()


class WireComparisonTests(unittest.TestCase):
    def test_packet_clock_accepts_only_documented_segment_gaps(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from spike_review.combinato_browser.wire_means import _clock_key

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "MANIFEST.json"
            clock = root / "source_clock.npz"
            parts = [
                dict(source_sample_start=0, combined_start=0, combined_stop=1024),
                dict(source_sample_start=2000, combined_start=1024, combined_stop=2048),
            ]
            manifest.write_text(
                json.dumps({"source_clock": "source_clock.npz", "concatenated_segments": parts})
            )

            def save_clock(starts, stamps):
                np.savez(
                    clock,
                    source_sample_starts=np.array(starts),
                    packet_timestamps_us=np.array(stamps),
                    valid_sample_counts=np.full(4, 512),
                    sample_rate_hz=32000,
                )

            save_clock([0, 512, 2000, 2512], [0, 16000, 1000000, 1016000])
            metadata = (str(manifest), [0, 3024], 32000, [manifest, clock])
            with patch("spike_review.combinato_cross_channel_overlap.metadata", return_value=metadata), patch(
                "spike_review.combinato_cross_channel_overlap.time_windows",
                return_value=[(0.0, 32.0), (1000.0, 1032.0)],
            ):
                self.assertTrue(_clock_key({})[0].startswith("neuralynx-packet-clock-sha256:"))
                # A retained segment may end halfway through its final packet.
                parts[0]["combined_stop"] = parts[1]["combined_start"] = 768
                parts[1]["combined_stop"] = 1792
                manifest.write_text(json.dumps({"source_clock": clock.name, "concatenated_segments": parts}))
                with patch("spike_review.combinato_cross_channel_overlap.time_windows",
                           return_value=[(0.0, 24.0), (1000.0, 1032.0)]):
                    _clock_key({})
                    save_clock([0, 512, 2000, 2512], [0, 16000, 1000100, 1016100])
                    with self.assertRaisesRegex(ValueError, "Segment origin"):
                        _clock_key({})
                parts[0]["combined_stop"] = parts[1]["combined_start"] = 1024
                parts[1]["combined_stop"] = 2048
                manifest.write_text(json.dumps({"source_clock": clock.name, "concatenated_segments": parts}))
                save_clock([0, 512, 2001, 2513], [0, 16000, 1000000, 1016000])
                with self.assertRaisesRegex(ValueError, "undocumented discontinuity"):
                    _clock_key({})
                save_clock([0, 512, 2000, 2512], [0, 16000, 1000000, 1026000])
                with self.assertRaisesRegex(ValueError, "unmapped packet-clock discontinuity"):
                    _clock_key({})

    def test_comparison_uses_common_events_scales_and_reports_missing_wire(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from spike_review.combinato_browser.wire_means import calculate_wire_means

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"channel_order": ["A1", "A2", "A3"]}))
            records = []
            for version in ("spectral", "blocked_lrr"):
                for channel in ("A1", "A2"):
                    directory = root / version / channel / "combinato" / channel
                    directory.mkdir(parents=True)
                    datafile = directory / f"data_{channel}.h5"
                    datafile.touch()
                    (directory.parent / "RUN.json").write_text(
                        json.dumps({"input_manifest": str(manifest)})
                    )
                    records.append(
                        dict(
                            subject="s",
                            session="d",
                            segment="Segment 000",
                            channel=channel,
                            run_key=str(directory),
                            datafile=str(datafile),
                            sortdir=str(directory / "sort_neg_review"),
                            version=("test", version),
                        )
                    )
            target = next(
                r for r in records if r["version"][1] == "spectral" and r["channel"] == "A1"
            )
            trace = np.full(1000, 10, dtype=np.int16)
            trace[200] = 18
            trace[500] = 30
            source = SimpleNamespace(data=trace, parts=(), uv_per_count=0.5)
            clock = ("same-clock", (0, 1000), 32000, ((0.0, 31.25),))

            def excluded(path):
                mask = np.ones(1000, dtype=bool)
                if "blocked_lrr" in path and "A2" in path:
                    mask[500] = False
                return mask, [dict(combined_start=0, combined_stop=1000, time_start_ms=0.0)], 32000

            with patch("spike_review.combinato_browser.wire_means._clock_key", return_value=clock), patch(
                "spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source
            ), patch("spike_review.combinato_mask_regions.open_mask", side_effect=excluded):
                result = calculate_wire_means(target, records, np.array([6.25, 15.625]))
            self.assertEqual((result["events_total"], result["events_included"]), (2, 1))
            self.assertEqual(result["channels"], ["A1", "A2", "A3"])
            self.assertEqual(len(result["means_uv"]), 4)
            self.assertEqual(result["means_uv"][("Spectral interpolation", "A1")][40], 4)
            self.assertTrue(any("A3" in item for item in result["unavailable"]))

            with patch("spike_review.combinato_browser.wire_means._clock_key", return_value=clock), patch(
                "spike_review.extended_cluster_thumbnails.source_for_sort", side_effect=ValueError("Missing cleaned trace test.npy")
            ):
                with self.assertRaisesRegex(ValueError, "A1: Missing cleaned trace test.npy"):
                    calculate_wire_means(target, records, np.array([6.25]))
            with patch("spike_review.combinato_browser.wire_means._clock_key", return_value=clock), patch(
                "spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source
            ), patch("spike_review.combinato_mask_regions.open_mask", return_value=None):
                result = calculate_wire_means(target, records, np.array([6.25]))
                self.assertIn("Spectral interpolation A1", result["missing_masks"])
                self.assertIn(("Spectral interpolation", "A1"), result["means_uv"])

    def test_mismatched_clocks_do_not_produce_a_comparison(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from spike_review.combinato_browser.wire_means import calculate_wire_means

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"channel_order": ["A1"]}))
            records = []
            for version in ("spectral", "blocked_lrr"):
                directory = root / version / "A1" / "combinato" / "A1"
                directory.mkdir(parents=True)
                data = directory / "data_A1.h5"
                data.touch()
                (directory.parent / "RUN.json").write_text(
                    json.dumps({"input_manifest": str(manifest)})
                )
                records.append(
                    dict(
                        subject="s",
                        session="d",
                        segment="S",
                        channel="A1",
                        run_key=str(directory),
                        datafile=str(data),
                        sortdir=str(directory / "sort"),
                        version=("test", version),
                    )
                )

            def clock(record):
                return ("clock-" + record["version"][1], (0, 200), 32000, ((0.0, 6.25),))

            source = SimpleNamespace(data=np.ones(200), parts=(), uv_per_count=1.0)
            with patch("spike_review.combinato_browser.wire_means._clock_key", side_effect=clock), patch(
                "spike_review.extended_cluster_thumbnails.source_for_sort", return_value=source
            ), patch("spike_review.combinato_mask_regions.open_mask", return_value=None):
                result = calculate_wire_means(records[0], records, [3.125])
            self.assertEqual(result["methods"], ["Spectral interpolation"])
            self.assertTrue(
                any("no verified matching run" in message for message in result["unavailable"])
            )
