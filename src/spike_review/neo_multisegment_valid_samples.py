"""Packet-aware reader spanning Neo segments while preserving packet clocks."""
from __future__ import annotations

import numpy as np

from spike_review.neo_valid_samples import ValidPacketReader


class _SegmentView:
    def __init__(self, reader, segment_index):
        self.header = reader.header
        self._sigs_memmaps = [reader._sigs_memmaps[segment_index]]

    def segment_count(self, block_index):
        return 1


class MultiSegmentPacketReader:
    def __init__(self, reader):
        self.reader = reader
        self.parts = [ValidPacketReader(_SegmentView(reader, i)) for i in range(reader.segment_count(0))]
        self.part_offsets = np.r_[0, np.cumsum([part.n_samples for part in self.parts])].astype(np.int64)
        self.valid_counts = np.concatenate([part.valid_counts for part in self.parts])
        self.timestamps_us = np.concatenate([part.timestamps_us for part in self.parts])
        self.sample_starts = np.r_[0, np.cumsum(self.valid_counts[:-1])].astype(np.int64)
        self.sample_stops = self.sample_starts + self.valid_counts
        self.n_samples = int(self.sample_stops[-1]) if len(self.sample_stops) else 0
        self.clock_gap_seconds = np.zeros(len(self.valid_counts), dtype=np.float64)
        if len(self.valid_counts) > 1:
            fs = float(reader.header['signal_channels'][0]['sampling_rate'])
            observed = np.diff(self.timestamps_us).astype(np.float64) / 1e6
            expected = self.valid_counts[:-1].astype(np.float64) / fs
            delta = observed - expected
            self.clock_gap_seconds[1:] = np.where(np.abs(delta) > 1 / fs, delta, 0.0)
        self.clock_offset_seconds = np.cumsum(self.clock_gap_seconds)

    def read_counts(self, start, stop):
        if start < 0 or stop < start or stop > self.n_samples:
            raise IndexError(f'Invalid sample interval [{start}, {stop})')
        chunks = []
        for index, part in enumerate(self.parts):
            lo = max(start, int(self.part_offsets[index]))
            hi = min(stop, int(self.part_offsets[index + 1]))
            if lo < hi:
                chunks.append(part.read_counts(lo - int(self.part_offsets[index]), hi - int(self.part_offsets[index])))
        if not chunks:
            return np.empty((0, len(self.reader.header['signal_channels'])), dtype=np.int16)
        return np.concatenate(chunks, axis=0)
