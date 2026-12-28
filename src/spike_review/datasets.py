"""Portable metadata and local review identities. No Qt or executable configuration."""

from collections import Counter, defaultdict
from concurrent.futures import CancelledError
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
from threading import Event
from zipfile import BadZipFile

import h5py
import numpy as np

from .combinato_browser.runtime import PROJECT_ROOT


def stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def digest(path, cancel, cache):
    before = stamp(path)
    if path in cache and cache[path][0] == before:
        return cache[path][1]
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if cancel.is_set():
                raise CancelledError()
            h.update(chunk)
    if before != stamp(path):
        raise ValueError(f"{path.name} changed during verification")
    if len(cache) >= 1024:
        cache.pop(next(iter(cache)))
    cache[path] = (before, h.hexdigest())
    return h.hexdigest()


def field(data, key):
    value = data[key]
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"Invalid {key}")
    return value


def resolve(root, manifest, relative):
    if (
        not isinstance(relative, str)
        or not relative
        or PureWindowsPath(relative).anchor
        or "\\" in relative
    ):
        raise ValueError("Expected a relative path with forward slashes")
    path = (manifest.parent / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("File outside the selected folder or unavailable")
    return path


def read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError("Expected manifest schema 1")
    field(data, "id")
    field(data, "name")
    return data


def timing(data):
    rate = float(data["sample_rate_hz"])
    if (
        not math.isfinite(rate)
        or rate <= 0
        or data["time_origin"] != "ms_from_first_retained_sample"
    ):
        raise ValueError("Invalid time origin or sampling rate")
    parts = []
    pos = 0
    previous = 0
    last_source_stop = 0
    for item in data["segments"]:
        if (
            type(item["source_start_sample"]) is not int
            or item["source_start_sample"] < last_source_stop
        ):
            raise ValueError("Invalid original sample offset")
        start = float(item["time_start_ms"])
        count = item["sample_count"]
        if (
            not math.isfinite(start)
            or start < previous
            or (not pos and start != 0)
            or type(count) is not int
            or count < 1
        ):
            raise ValueError("Invalid segment timing or length")
        parts.append(
            dict(combined_start=pos, combined_stop=pos + count, time_start_ms=start)
        )
        previous = start + count * 1000 / rate
        if not math.isfinite(previous):
            raise ValueError("Invalid segment extent")
        last_source_stop = item["source_start_sample"] + count
        pos += count
    if not parts:
        raise ValueError("Empty segment map")
    return rate, tuple(parts)


def windows(record):
    return [
        (
            p["time_start_ms"],
            p["time_start_ms"]
            + (p["combined_stop"] - p["combined_start"]) * 1000 / record["rate"],
        )
        for p in record["parts"]
    ]


def _check_storage(file):
    """Do not follow HDF5 links into external files or virtual datasets."""
    seen = set()

    def visit(group):
        if group.id in seen:
            return
        seen.add(group.id)
        for key in group:
            if not isinstance(group.get(key, getlink=True), h5py.HardLink):
                raise ValueError("Only inline HDF5 data are supported")
            item = group[key]
            if isinstance(item, h5py.Group):
                visit(item)
            elif (
                not isinstance(item, h5py.Dataset)
                or item.external
                or item.is_virtual
                or item.dtype.kind not in "biuf"
            ):
                raise ValueError("Expected inline numeric datasets")

    visit(file)


def _core(root, path, data, workspace, cancel, cache):
    channel = field(data, "channel")
    subject, session = field(data, "subject"), field(data, "recording")
    if "segments" in data:
        rate, parts = timing(data)
    else:
        rate = float(data["sample_rate_hz"])
        if (
            not math.isfinite(rate)
            or rate <= 0
            or data["time_origin"] != "ms_from_first_retained_sample"
        ):
            raise ValueError("Invalid sampling or time origin")
        parts = ()
    events = resolve(root, path, data["events"])
    name, uid = data["name"], data["id"]
    if "run_id" in data:
        field(data, "run_id")
    segment = field(data, "segment") if "segment" in data else "Full recording"
    ref = data["source"]
    field(ref, "id")
    field(ref, "name")
    clock = data.get("packet_clock_sha256")
    if clock is not None and not re.fullmatch("[0-9a-f]{64}", clock):
        raise ValueError("Invalid packet clock fingerprint")
    result = []
    with h5py.File(events, "r") as f:
        _check_storage(f)
        for sign, filename in data["sortings"].items():
            polarity = {"pos": "Positive", "neg": "Negative"}[sign]
            cat = resolve(root, path, filename)
            times, spikes = f[sign + "/times"], f[sign + "/spikes"]
            if (
                times.ndim != 1
                or not times.size
                or spikes.ndim != 2
                or spikes.shape[0] != times.size
                or not spikes.shape[1]
            ):
                raise ValueError("Missing or mismatched stored waveforms")
            with h5py.File(cat, "r") as h:
                _check_storage(h)
                value = h.attrs["sign"]
                if isinstance(value, bytes):
                    value = value.decode()
                index = h["index"]
                if any(
                    h[key].dtype.kind not in "iu"
                    for key in ("classes", "matches", "groups", "types")
                ):
                    raise ValueError("Non-integer cluster metadata")
                if (
                    value != sign
                    or index.ndim != 1
                    or not len(index)
                    or index.dtype.kind not in "iu"
                    or h["classes"].shape != index.shape
                    or h["matches"].shape != index.shape
                    or h["groups"].shape[1:] != (2,)
                    or h["types"].shape[1:] != (2,)
                ):
                    raise ValueError("Invalid sorting or event indices")
                for start in range(0, len(index), 65536):
                    if cancel.is_set():
                        raise CancelledError()
                    batch = index[start : start + 65536]
                    if batch.min() < 0 or batch.max() >= times.size:
                        raise ValueError("Invalid sorting or event indices")

            result.append(
                dict(
                    portable=True,
                    method_id=data.get("method_id"),
                    subject=subject,
                    session=session,
                    channel=channel,
                    polarity=polarity,
                    version=(data.get("run_id", uid), name),
                    category=data.get("run_id", uid),
                    segment=segment,
                    run=name,
                    run_key=uid,
                    datafile=str(events),
                    workspace=Path(workspace),
                    sign=sign,
                    baseline=cat,
                    core_stamps={q: stamp(q) for q in (events, cat, path)},
                    manifest=path,
                    rate=rate,
                    parts=parts,
                    offsets=tuple(
                        p["source_start_sample"] for p in data.get("segments", [])
                    ),
                    clock=clock,
                    source_ref=ref,
                    phase_reference=field(data, "phase_reference") if "phase_reference" in data else None,
                    warning=str(data.get("warning", "")),
                    bandpass=str(data["bandpass"]) if data.get("bandpass") else None,
                    trace=None,
                    trace_status="Missing trace · " + ref["name"],
                    mask=None,
                    raw=None,
                    clock_file=None,
                    behavior=[],
                )
            )
    if not result:
        raise ValueError("No polarities")
    return result


def shared_notes(path):
    """Index optional read-only comments by baseline sorting, polarity and group."""
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("Expected a local notes file under 8 MiB")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("notes"), list):
        raise ValueError("Invalid shared notes format")
    result = defaultdict(dict)
    for item in data["notes"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid shared note")
        key = (field(item, "sort_id"), field(item, "sign"))
        gid = item["group_id"]
        digest = field(item, "event_digest")
        text = item["text"]
        if (
            key[1] not in ("pos", "neg")
            or type(gid) is not int
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or not isinstance(text, str)
            or not text.strip()
            or gid in result[key]
        ):
            raise ValueError("Invalid or duplicate group note")
        result[key][gid] = (digest, text)
    return result


def scan(root, workspace=PROJECT_ROOT, cache=None, *, cancel=None):
    """Inventory the selected local tree without reading continuous voltage samples."""
    from . import movement

    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Choose a data folder")
    cancel = cancel or Event()
    cache = {} if cache is None else cache
    traces = defaultdict(list)
    sorts = []
    behavior = defaultdict(list)
    errors = []
    for directory, folders, files in os.walk(
        root, onerror=lambda exc: errors.append(str(exc))
    ):
        folders[:] = sorted(
            f
            for f in folders
            if not f.startswith(".") and not (Path(directory) / f).is_symlink()
        )
        for name in ("trace.json", "sort.json", movement.MANIFEST):
            if cancel.is_set():
                raise CancelledError()
            if name not in files:
                continue
            path = Path(directory) / name
            try:
                if path.is_symlink():
                    raise ValueError("Manifest must be a local file")
                if name == movement.MANIFEST:
                    session = movement.read_session(root, path)
                    behavior[session["subject"]].append(session)
                    continue
                data = read(path)
                if name == "trace.json":
                    traces[data["id"]].append((path, data))
                else:
                    sorts.append((path, data))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                errors.append(f"{path.relative_to(root)} · {exc}")
    ids = Counter(data["id"] for _, data in sorts)
    records = []
    for path, data in sorted(sorts):
        try:
            if ids[data["id"]] != 1:
                raise ValueError("Conflicting sort ID · remove duplicate copies")
            rows = _core(root, path, data, workspace, cancel, cache)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            OverflowError,
            RuntimeError,
        ) as exc:
            if isinstance(exc, CancelledError):
                raise
            errors.append(f"{path.relative_to(root)} · {exc}")
            continue
        for r in rows:
            choices = traces[r["source_ref"]["id"]]
            if len(choices) > 1:
                r["trace_status"] = "Ambiguous trace ID · " + r["source_ref"]["name"]
            elif choices:
                try:
                    tp, meta = choices[0]
                    voltage = resolve(root, tp, meta["voltage"])
                    r["trace"] = (tp, meta, voltage)
                    r["trace_status"] = "Verify on open · " + meta["name"]
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    r["trace_status"] = f"Trace unavailable · {exc}"
            for kind in ("mask", "raw"):
                if kind not in data:
                    continue
                try:
                    r[kind] = resolve(root, path, data[kind])
                    r[kind + "_sha256"] = data.get(kind + "_sha256")
                except (OSError, ValueError) as exc:
                    errors.append(f"{path.name} · {kind} input unavailable · {exc}")
            r["behavior"] = behavior[r["subject"]]
            clock_file = data.get("provenance", {}).get("clock")
            if clock_file:
                try:
                    r["clock_file"] = resolve(root, path, clock_file)
                except (OSError, ValueError) as exc:
                    errors.append(f"{path.name} · clock unavailable · {exc}")
            records.append(r)
    try:
        shared = shared_notes(root / "shared-notes.json")
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        errors.append(f"Shared notes unavailable · {exc}")
        shared = {}
    by_selection = defaultdict(set)
    for r in records:
        r["shared_notes"] = shared.get((r["run_key"], r["sign"]), {})
        by_selection[
            (r["subject"], r["session"], r["segment"], r["category"], r["channel"])
        ].add(r["run_key"])
    conflicts = set().union(*(ids for ids in by_selection.values() if len(ids) > 1))
    if conflicts:
        errors.append(
            "Conflicting run/channel identities: " + ", ".join(sorted(conflicts))
        )
    return [r for r in records if r["run_key"] not in conflicts], errors


def prepare_review(r, cancel, cache):
    """Publish a complete private copy once, even with simultaneous opens."""
    if any(stamp(path) != sig for path, sig in r["core_stamps"].items()):
        raise ValueError("Inputs changed. Refresh the inventory.")
    cat_hash = digest(r["baseline"], cancel, cache)
    event_hash = digest(Path(r["datafile"]), cancel, cache)
    identity = [r["run_key"], r["sign"], event_hash, cat_hash]
    key = hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()
    r["sortdir"] = str(
        r["workspace"] / "reviews" / key / ("sort_" + r["sign"] + "_review")
    )
    r["baseline_hash"] = cat_hash
    dest = Path(r["sortdir"]) / "sort_cat.h5"
    if any(stamp(path) != sig for path, sig in r["core_stamps"].items()):
        raise ValueError("Core inputs changed. Refresh to verify.")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        shutil.copyfile(r["baseline"], tmp)
        if digest(tmp, cancel, {}) != r["baseline_hash"]:
            raise ValueError("Baseline changed during copy")
        try:
            os.link(tmp, dest)
        except FileExistsError:
            pass
    finally:
        tmp.unlink(missing_ok=True)


def _verify_trace(r, cache, cancel):
    from .extended_cluster_thumbnails import ThumbnailSource

    tp, meta, path = r["trace"]
    ref = r["source_ref"]
    if not r["parts"]:
        raise ValueError("No retained recording intervals")
    initial = {p: stamp(p) for p in (tp, path)}
    if read(tp) != meta:
        raise ValueError("Trace metadata changed. Refresh.")
    if (
        any(meta[k] != r[k] for k in ("subject", "channel"))
        or meta["recording"] != r["session"]
    ):
        raise ValueError("Trace identity mismatch")
    if (
        timing(meta) != (r["rate"], r["parts"])
        or meta.get("packet_clock_sha256") != r["clock"]
        or meta["segments"] != read(r["manifest"])["segments"]
    ):
        raise ValueError("Trace timing differs from sort")
    scale = float(meta["uv_per_count"])
    if not math.isfinite(scale) or scale <= 0 or scale != float(ref["uv_per_count"]):
        raise ValueError("Calibration mismatch")
    if (
        meta["processing"] != ref["processing"]
        or meta.get("transformed")
        or ref.get("transformed")
    ):
        raise ValueError(
            "Transformed copy or different processing. Attach exact sorting input."
        )
    count = r["parts"][-1]["combined_stop"]
    from . import chunked_voltage

    storage = meta.get("storage", "npy")
    if storage == chunked_voltage.FORMAT:
        if meta.get("chunk_samples") != chunked_voltage.chunk_samples(r["rate"]):
            raise ValueError("Invalid voltage chunk duration")
        reader = chunked_voltage.ChunkedVoltage(path, count, r["rate"], initial[path])
        key = (storage, path, count, reader.step)
        if key in cache and cache[key][0] == initial[path]:
            actual = cache[key][1]
        else:
            actual = reader.digest(cancel)
            if len(cache) >= 1024:
                cache.pop(next(iter(cache)))
            cache[key] = (initial[path], actual)
    elif storage == "npy":
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.dtype("<i2")
            or array.shape != (count,)
        ):
            raise ValueError(
                "Expected a flat int16 NPY trace matching the segment lengths"
            )
        actual = digest(path, cancel, cache)
    else:
        raise ValueError("Unsupported voltage storage")
    if meta["sha256"] != ref["sha256"] or actual != ref["sha256"]:
        raise ValueError("Trace checksum mismatch")
    r["source"] = ThumbnailSource(
        path,
        r["rate"],
        0,
        uv_per_count=scale,
        sample_count=count,
        parts=r["parts"],
        source_format=storage,
        verified_stamp=initial[path],
    )
    if any(stamp(p) != s for p, s in initial.items()):
        del r["source"]
        raise ValueError("Trace inputs changed. Refresh to verify.")
    r["verified"] = initial
    r["trace_status"] = "Verified · " + meta["name"]


def open_run(records, run_id, cache, voltage=True, *, cancel):
    from . import movement

    selected = next(r for r in records if r["run_key"] == run_id)
    result = []
    for item in records:
        if cancel.is_set():
            raise CancelledError()
        if (item["subject"], item["session"]) != (
            selected["subject"],
            selected["session"],
        ):
            continue
        r = item.copy()
        if r["category"] != selected["category"] or r["segment"] != selected["segment"]:
            continue
        r["version"] = selected["version"]
        prepare_review(r, cancel, cache)
        if not voltage:
            r["raw"] = None
            if r["trace"]:
                r["trace_status"] = "Voltage skipped · use Refresh to verify"
                r["trace"] = None
        verify_optional(r, cache, cancel)
        movement.attach(r)
        if r["trace"]:
            try:
                _verify_trace(r, cache, cancel)
            except (
                ValueError,
                KeyError,
                OSError,
                TypeError,
                AttributeError,
                OverflowError,
                BadZipFile,
                EOFError,
            ) as exc:
                r["trace_status"] = f"Unavailable · {exc}"
        result.append(r)
    return result


def compatible(a, b):
    return bool(
        a.get("parts")
        and a.get("clock")
        and a.get("category") == b.get("category")
        and all(
            a[k] == b[k]
            for k in (
                "subject",
                "session",
                "segment",
                "rate",
                "parts",
                "offsets",
                "clock",
            )
        )
    )


def available(r):
    if not r.get("portable"):
        return True
    try:
        return "source" in r and all(stamp(p) == s for p, s in r["verified"].items())
    except OSError:
        return False


def wires(record, records):
    found = {record["channel"]: record} if available(record) else {}
    candidates = defaultdict(dict)
    for other in records:
        if (
            other["channel"] != record["channel"]
            and compatible(record, other)
            and available(other)
        ):
            candidates[other["channel"]][other["run_key"]] = other
    for name, choices in candidates.items():
        if len(choices) == 1:
            found[name] = next(iter(choices.values()))
    return found


def capabilities(record, records):
    """The same availability decisions drive the inventory and the review tabs."""
    ready = available(record)
    peer = any(
        compatible(record, r) and r["channel"] != record["channel"] for r in records
    )
    stack = ready and len(wires(record, records)) > 1 and record["rate"] % 4000 == 0
    reason = record["trace_status"]
    if not ready and record.get("source"):
        reason = "Trace changed · refresh to verify"
    return dict(
        events=ready,
        preview=ready,
        stack=stack,
        overlap=peer,
        raw=bool(record.get("raw_verified")),
        behavior=bool(record.get("behavior")),
        reason=reason,
    )


def _read_mask(path):
    if path.suffix == ".h5":
        from .mask_io import load_mask

        return load_mask(path)
    return np.load(path, allow_pickle=False, mmap_mode="r")


def mask_data(record):
    if record.get("mask_verified"):
        if stamp(record["mask"]) != record["mask_verified"]:
            raise ValueError("Mask changed. Refresh.")
        mask = _read_mask(record["mask"])
        if record["mask"].suffix == ".h5":
            mask.verified_stamp = record["mask_verified"]
        return mask
    return None


def mask_intervals(record, *, cancel):
    mask = mask_data(record)
    if mask is None:
        return None
    from .mask_ranges import excluded_ranges, intervals_ms

    ranges = excluded_ranges(mask, cancel)
    if ranges is not None:
        return intervals_ms(ranges, record["parts"], record["rate"])
    spans = []
    for part in record["parts"]:
        begin = part["combined_start"]
        previous = False
        edges = []
        for start in range(begin, part["combined_stop"], 1000000):
            if cancel.is_set():
                raise CancelledError()
            excluded = ~mask[start : min(start + 1000000, part["combined_stop"])]
            edges.extend(
                np.flatnonzero(np.diff(excluded, prepend=previous)) + start - begin
            )
            previous = excluded[-1]
        if previous:
            edges.append(part["combined_stop"] - begin)
        spans.append(
            np.array(edges).reshape(-1, 2) * 1000 / record["rate"]
            + part["time_start_ms"]
        )
    return np.concatenate(spans)


def verify_optional(record, cache, cancel):
    for kind in ("mask", "raw"):
        path = record[kind]
        if not path:
            continue
        try:
            before = stamp(path)
            if digest(path, cancel, cache) != record[kind + "_sha256"]:
                raise ValueError(f"Unverified {kind} checksum")
            if kind == "mask":
                if not record["parts"]:
                    raise ValueError("Missing intervals")
                mask = _read_mask(path)
                if mask.dtype != np.bool_ or mask.shape != (
                    record["parts"][-1]["combined_stop"],
                ):
                    raise ValueError("Invalid mask length or type")
            else:
                from .combinato_browser.recording import header, PACKET, HEADER

                h = header(path)
                if (
                    h["FileType"] != "NCS"
                    or h["AcqEntName"] != record["channel"]
                    or float(h["SamplingFrequency"]) != record["rate"]
                    or int(h["RecordSize"]) != PACKET.itemsize
                    or path.stat().st_size <= HEADER
                    or (path.stat().st_size - HEADER) % PACKET.itemsize
                    or not float(h["ADBitVolts"]) > 0
                    or h["InputInverted"] not in ("True", "False")
                ):
                    raise ValueError("Incompatible NCS header")
                packets = np.memmap(path, mode="r", offset=HEADER, dtype=PACKET)
                clock = hashlib.sha256()
                for field_name in ("time", "valid"):
                    for i in range(0, len(packets), 65536):
                        if cancel.is_set():
                            raise CancelledError()
                        block = packets[i : i + 65536]
                        clock.update(block[field_name].astype("<i8").tobytes())
                        if field_name == "valid" and (
                            np.any(block["valid"] > 512)
                            or np.any(block["valid"] == 0)
                            or np.any(block["rate"] != record["rate"])
                        ):
                            raise ValueError("Invalid packet samples")
                if (
                    clock.hexdigest() != record["clock"]
                    or int(h["ADMaxValue"]) != 32767
                    or not math.isfinite(float(h["ADBitVolts"]))
                ):
                    raise ValueError("Raw timing or calibration mismatch")
            if stamp(path) != before:
                raise ValueError("File changed during verification")
            record[kind + "_verified"] = before
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            AttributeError,
            BadZipFile,
            OverflowError,
            EOFError,
        ) as exc:
            record["warning"] += f" · {kind} unavailable ({exc})"
