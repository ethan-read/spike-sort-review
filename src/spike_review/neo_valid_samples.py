"""Read Neuralynx packet samples through Neo's parsed memmaps, honoring nb_valid.

Neo's flat signal chunk reader flattens all 512 stored slots in every NCS
record, including unused slots in partially filled interior records. This
adapter keeps the normal flat sample order while copying only slots declared
valid by Neo's parsed packet metadata. Packet timestamps remain available as a
sample-to-clock ledger.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class ValidPacketReader:
    def __init__(self, reader):
        if reader.segment_count(0) != 1:
            raise RuntimeError("ValidPacketReader expects a single flat Neo segment")
        self.reader = reader
        self.names = [str(item["name"]) for item in reader.header["signal_channels"]]
        self.records = []
        first_timestamps = None
        first_valid = None
        for name in self.names:
            matches = [value for key, value in reader._sigs_memmaps[0].items()
                       if str(key[0]) == name]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one parsed packet array for {name}")
            records = matches[0]
            valid = np.asarray(records["nb_valid"], dtype=np.int64)
            timestamps = np.asarray(records["timestamp"], dtype=np.int64)
            if first_timestamps is None:
                first_timestamps, first_valid = timestamps, valid
            elif not np.array_equal(timestamps, first_timestamps) or not np.array_equal(valid, first_valid):
                raise RuntimeError(f"Packet clock/valid-count mismatch for {name}")
            if np.any(valid < 0) or np.any(valid > 512):
                raise RuntimeError(f"Invalid nb_valid values in {name}")
            self.records.append(records)
        self.valid_counts = first_valid
        self.timestamps_us = first_timestamps
        self.sample_starts = np.r_[0, np.cumsum(self.valid_counts[:-1])].astype(np.int64)
        self.sample_stops = self.sample_starts + self.valid_counts
        self.n_samples = int(self.valid_counts.sum())
        self.clock_gap_seconds = np.zeros(len(self.valid_counts), dtype=np.float64)
        if len(self.valid_counts) > 1:
            observed = np.diff(self.timestamps_us).astype(np.float64) / 1e6
            expected = self.valid_counts[:-1].astype(np.float64) / float(
                reader.header["signal_channels"][0]["sampling_rate"]
            )
            deviations = observed - expected
            # NCS timestamps have 1 us quantization. Treat deviations no larger
            # than one sample as timestamp rounding, not sample-clock jitter.
            meaningful = np.abs(deviations) > 1 / float(
                reader.header["signal_channels"][0]["sampling_rate"]
            )
            self.clock_gap_seconds[1:] = np.where(meaningful, deviations, 0.0)
        self.clock_offset_seconds = np.cumsum(self.clock_gap_seconds)

    def read_counts(self, start: int, stop: int) -> np.ndarray:
        if start < 0 or stop < start or stop > self.n_samples:
            raise ValueError(f"Invalid valid-sample range {start}:{stop} of {self.n_samples}")
        out = np.empty((stop - start, len(self.records)), dtype=np.int16)
        if stop == start:
            return out
        packet = max(0, int(np.searchsorted(self.sample_stops, start, side="right")))
        cursor = 0
        while packet < len(self.valid_counts) and self.sample_starts[packet] < stop:
            lo = max(start, int(self.sample_starts[packet]))
            hi = min(stop, int(self.sample_stops[packet]))
            if hi > lo:
                packet_lo = lo - int(self.sample_starts[packet])
                packet_hi = hi - int(self.sample_starts[packet])
                for ci, records in enumerate(self.records):
                    out[cursor:cursor + hi - lo, ci] = records["samples"][packet, packet_lo:packet_hi]
                cursor += hi - lo
            packet += 1
        if cursor != stop - start:
            raise RuntimeError(f"Copied {cursor} samples for requested range {start}:{stop}")
        return out

    def sample_times_seconds(self, start: int, stop: int, fs: float) -> np.ndarray:
        """Return session-relative sample-clock times, adjusted for real gaps.

        NCS timestamps are microsecond-quantized, so their ordinary ±1 us
        rounding is not used to perturb the 32 kHz sample grid. A discontinuity
        larger than one sample is preserved as a time offset from that packet
        onward; exact timestamp values remain available in the packet ledger.
        """
        if start < 0 or stop < start or stop > self.n_samples:
            raise ValueError(f"Invalid valid-sample range {start}:{stop} of {self.n_samples}")
        result = np.empty(stop - start, dtype=np.float64)
        if stop == start:
            return result
        packet = max(0, int(np.searchsorted(self.sample_stops, start, side="right")))
        cursor = 0
        while packet < len(self.valid_counts) and self.sample_starts[packet] < stop:
            lo = max(start, int(self.sample_starts[packet]))
            hi = min(stop, int(self.sample_stops[packet]))
            if hi > lo:
                logical_samples = np.arange(lo, hi, dtype=np.float64)
                result[cursor:cursor + hi - lo] = (
                    logical_samples / fs + self.clock_offset_seconds[packet]
                )
                cursor += hi - lo
            packet += 1
        if cursor != stop - start:
            raise RuntimeError(f"Mapped {cursor} times for requested range {start}:{stop}")
        return result

    def write_packet_ledger(self, path: Path, fs: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            fields = ("packet_index", "valid_sample_start", "valid_sample_stop_exclusive",
                      "valid_samples", "stored_slots", "packet_timestamp_us",
                      "next_packet_gap_us")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for i, (start, stop, n_valid, timestamp) in enumerate(zip(
                    self.sample_starts, self.sample_stops, self.valid_counts,
                    self.timestamps_us)):
                gap_us = ""
                if i + 1 < len(self.valid_counts):
                    gap_us = (int(self.timestamps_us[i + 1] - timestamp)
                              - int(round(int(n_valid) * 1e6 / fs)))
                writer.writerow({
                    "packet_index": i,
                    "valid_sample_start": int(start),
                    "valid_sample_stop_exclusive": int(stop),
                    "valid_samples": int(n_valid),
                    "stored_slots": 512,
                    "packet_timestamp_us": int(timestamp),
                    "next_packet_gap_us": gap_us,
                })
