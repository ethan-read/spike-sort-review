"""Synthetic portable sorting inputs for tests."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def make_run(root, uid="one", channel="A1", trace=True):
    directory = Path(root) / uid
    directory.mkdir(parents=True)
    rate = 32000
    segments = [{"source_start_sample": 0, "sample_count": 64000, "time_start_ms": 0.0}]
    clock = "a" * 64
    timing = dict(
        sample_rate_hz=rate,
        time_origin="ms_from_first_retained_sample",
        segments=segments,
        packet_clock_sha256=clock,
    )
    voltage = (np.arange(64000) % 101 - 50).astype("<i2")
    np.save(directory / "voltage.npy", voltage)
    checksum = hashlib.sha256((directory / "voltage.npy").read_bytes()).hexdigest()
    source = dict(
        id="trace-" + uid,
        name="Synthetic trace",
        uv_per_count=0.5,
        processing="synthetic-v1",
        sha256=checksum,
    )
    times = np.arange(24, dtype=float) * 50 + 10
    waves = np.random.default_rng(42).normal(0, 3, (24, 64))
    waves += (np.sin(np.arange(64) / 5) * 40)[None, :]
    with h5py.File(directory / "events.h5", "w") as f:
        for sign in ("pos", "neg"):
            f.create_dataset(sign + "/times", data=times)
            f.create_dataset(sign + "/spikes", data=waves)
    sortings = {}
    for sign in ("pos", "neg"):
        filename = "sort_" + sign + ".h5"
        sortings[sign] = filename
        with h5py.File(directory / filename, "w") as f:
            f.attrs["sign"] = sign
            for key, value in dict(
                index=np.arange(24),
                classes=np.repeat([1, 2, 3], 8),
                matches=np.zeros(24, dtype=int),
                groups=[[1, 1], [2, 1], [3, 2]],
                types=[[1, 1], [2, 2]],
            ).items():
                f.create_dataset(key, data=value)
    identity = dict(subject="subject_91", recording="2001-01-02", channel=channel)
    sort = dict(
        schema=1,
        id=uid,
        name="Synthetic " + uid,
        run_id="synthetic-run",
        events="events.h5",
        sortings=sortings,
        source=source,
        **identity,
        **timing,
    )
    (directory / "sort.json").write_text(json.dumps(sort), encoding="utf-8")
    if not trace:
        (directory / "voltage.npy").unlink()
    if trace:
        metadata = dict(schema=1, **source, **identity, **timing, voltage="voltage.npy")
        (directory / "trace.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory
