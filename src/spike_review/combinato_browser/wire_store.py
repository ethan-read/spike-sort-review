"""Persist wire means with a lightweight snapshot of their input files."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .wire_means import HALF_WINDOW_MS, MAX_MEAN_EVENTS, SAMPLE_SEED, _method, _peer_path

VERSION = 1


def input_snapshot(target, records):
    if target.get("portable"):
        from ..datasets import stamp, wires
        peers = wires(target, records)
        for r in peers.values():
            if r.get("mask_verified") and stamp(r["mask"]) != r["mask_verified"]:
                raise ValueError("Mask changed. Refresh the recording.")
        inputs=[(ch,r["run_key"],r["source_ref"],r["clock"],r["parts"],r["offsets"],
                 list(r["verified"].values()),r.get("mask_verified"))
                for ch,r in sorted(peers.items())]
        return hashlib.sha256(json.dumps([VERSION,inputs],sort_keys=True).encode()).hexdigest()
    """Identify candidate runs, metadata, traces, masks and packet-clock inputs."""
    from spike_review.extended_cluster_thumbnails import source_for_sort

    relevant = [r for r in records if all(r.get(k) == target.get(k) for k in ("subject", "session", "segment")) and _method(r)]
    if not any(r["run_key"] == target["run_key"] for r in relevant):
        relevant.append(target)
    paths = set()
    entries = []

    def add(path):
        paths.add(str(Path(path).resolve()))

    def read_metadata(path):
        path = Path(path)
        add(path)
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    seen = set()
    for record in relevant:
        if record["run_key"] in seen:
            continue
        seen.add(record["run_key"])
        directory = Path(record["run_key"])
        entries.append((record["run_key"], record["channel"], str(record["version"])))
        parent = directory.parent.parent.parent
        prefix = re.fullmatch(r"(.+?)(\d+)", record["channel"])
        try:
            channels = sorted(p.name for p in parent.iterdir() if p.is_dir()
                              and prefix and re.fullmatch(re.escape(prefix.group(1)) + r"\d+", p.name, re.IGNORECASE))
        except OSError:
            channels = []
        if record["channel"] not in channels:
            channels.append(record["channel"])
            channels.sort()
        entries.append((str(parent), channels))
        for channel in channels:
            peer_dir = Path(*(channel if part == record["channel"] else part for part in directory.parts))
            add(peer_dir)
            peer = _peer_path(record, channel)
            if peer is None:
                continue
            runpath = Path(peer).parent.parent / "RUN.json"
            info = read_metadata(runpath)
            if info.get("input"):
                source_path = Path(info["input"])
                add(source_path if source_path.is_absolute() else runpath.parent / source_path)
            trace = info.get("trace")
            if isinstance(trace, str):
                add(runpath.parent.parent.parent / trace)
            elif isinstance(trace, dict):
                from spike_review.extended_cluster_thumbnails import PROJECT_ROOT
                for part in trace.get("sources", []):
                    source_path = Path(part["path"])
                    add(source_path if source_path.is_absolute() else PROJECT_ROOT / source_path)
            manifest_path = info.get("input_manifest")
            if manifest_path:
                manifest_path = Path(manifest_path)
                manifest = read_metadata(manifest_path)
                if info.get("mask"):
                    add(manifest_path.parent / info["mask"])
                if manifest.get("source_clock"):
                    add(manifest_path.parent / manifest["source_clock"])
            if info.get("preprocessing"):
                cleaning = read_metadata(info["preprocessing"])
                try:
                    from spike_review.combinato_cross_channel_overlap import cleaning_source
                    add(cleaning_source(cleaning))
                except (KeyError, ValueError, TypeError):
                    pass
            try:
                source = source_for_sort(peer)
                add(source.path)
                for part in source.source_files:
                    add(part["resolved_path"])
                add(source.path.parent / "PACKAGE_TRANSFORM.json")
            except (OSError, ValueError, KeyError, TypeError):
                # Track metadata and the conventional peer location even when unavailable.
                add(peer)
    stats = []
    for name in sorted(paths):
        try:
            st = os.stat(name)
            stats.append((name, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        except OSError:
            stats.append((name, None, None, None))
    value = dict(version=VERSION, window=HALF_WINDOW_MS, max_events=MAX_MEAN_EVENTS,
                 seed=SAMPLE_SEED, records=sorted(entries, key=str), files=stats)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def result_path(root, key):
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return Path(root) / "outputs" / "combinato_wire_means" / (digest + ".json")


def save_result(root, key, snapshot, result):
    path = result_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**result, "time_ms": result["time_ms"].tolist(),
               "means_uv": [{"method": method, "channel": channel, "values": values.tolist()}
                            for (method, channel), values in result["means_uv"].items()]}
    data = dict(version=VERSION, key=key, snapshot=snapshot, result=payload)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temp = out.name
            json.dump(data, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def load_result(root, key, snapshot):
    import numpy as np
    path = result_path(root, key)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != VERSION or data.get("key") != json.loads(json.dumps(key)) or data.get("snapshot") != snapshot:
        return None
    result = data["result"]
    result["time_ms"] = np.asarray(result["time_ms"], dtype=float)
    result["means_uv"] = {(x["method"], x["channel"]): np.asarray(x["values"], dtype=float)
                          for x in result["means_uv"]}
    if not np.isfinite(result["time_ms"]).all() or any(
        v.shape != result["time_ms"].shape or not np.isfinite(v).all()
        for v in result["means_uv"].values()
    ):
        raise ValueError("Invalid saved wire means")
    return result
