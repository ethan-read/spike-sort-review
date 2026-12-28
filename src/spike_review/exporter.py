"""Read trusted legacy runs, publish portable sorting baselines and exact voltage."""

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from threading import Event
from zipfile import ZipFile
from contextlib import nullcontext

import h5py
import numpy as np

from . import chunked_voltage, datasets, mask_io, mask_ranges
from .combinato_browser.trace_windows import read_trace_header

BLOCK = 1 << 20
ORIGIN = "ms_from_first_retained_sample"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encoded(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False
    ).encode()


def identity(*values):
    return hashlib.sha256(encoded(values)).hexdigest()


def checksum(path):
    return datasets.digest(path, Event(), {})


def write_json(path, value):
    path.write_bytes(encoded(value) + b"\n")


def label(value):
    require(
        isinstance(value, str)
        and value.strip()
        and len(value) <= 160
        and not re.search(r"[/\\:\x00-\x1f]", value),
        "Use short labels without paths",
    )
    return value


class Inputs:
    """All references stay inside the explicitly supplied, trusted research root."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.stamps = {}

    def file(self, folder, name):
        path = (folder / name).resolve(strict=True)
        require(
            path.is_relative_to(self.root) and path.is_file(),
            "Input outside research root",
        )
        self.stamps.setdefault(path, datasets.stamp(path))
        return path

    def check(self):
        for path, stamp in self.stamps.items():
            require(
                datasets.stamp(path) == stamp, f"Input changed during export: {path}"
            )


def clock_map(path, run, manifest):
    rate = run["sample_rate_hz"]
    start, stop = run["source_sample_interval"]
    require(
        [start, stop]
        == [manifest["source_sample_start"], manifest["source_sample_stop_exclusive"]],
        "Interval mismatch",
    )
    parts = run.get("concatenated_segments") or manifest.get("concatenated_segments")
    if manifest.get("concatenated_segments"):
        require(parts == manifest["concatenated_segments"], "Different segment maps")
    if not parts:
        parts = [
            dict(
                combined_start=0,
                combined_stop=stop - start,
                source_sample_start=start,
                time_start_ms=0,
            )
        ]
    with np.load(path, allow_pickle=False) as z:
        require(
            float(z["sample_rate_hz"]) == rate and math.isfinite(rate) and rate > 0,
            "Clock rate mismatch",
        )
        arrays = []
        for key in (
            "source_sample_starts",
            "packet_timestamps_us",
            "valid_sample_counts",
        ):
            a = z[key]
            require(
                a.dtype.kind in "iu" and a.ndim == 1 and a.size,
                "Malformed packet clock",
            )
            arrays.append(a.astype("<i8"))
    starts, times, valid = arrays
    require(
        len(starts) == len(times) == len(valid)
        and np.all((valid > 0) & (valid <= 512))
        and np.all(np.diff(starts) >= valid[:-1])
        and np.all(np.diff(times) > 0),
        "Invalid packet sequence",
    )
    segments = []
    cursor = 0
    for part in parts:
        offset = part["source_sample_start"]
        count = part["combined_stop"] - part["combined_start"]
        require(
            part["combined_start"] == cursor and count > 0, "Invalid segment layout"
        )
        i = int(np.searchsorted(starts, offset, side="right")) - 1
        j = int(np.searchsorted(starts, offset + count)) - 1
        require(
            0 <= i <= j
            and offset < starts[i] + valid[i]
            and starts[j] + valid[j] >= offset + count,
            "Missing clock coverage",
        )
        require(
            np.all(np.diff(starts[i : j + 1]) == valid[i:j])
            and np.all(
                np.abs(np.diff(times[i : j + 1]) - valid[i:j] * 1e6 / rate) <= 1.01
            ),
            "Internal clock gap",
        )
        first = float(times[i]) + (offset - int(starts[i])) * 1e6 / rate
        if not segments:
            origin = first
        require(
            abs(first - origin - part["time_start_ms"] * 1000) <= 1.01
            and abs(first - part.get("first_retained_packet_clock_us", first)) <= 1.01,
            "Segment origin mismatch",
        )
        row = dict(
            source_start_sample=offset,
            sample_count=count,
            time_start_ms=part["time_start_ms"],
        )
        for key in ("source_session", "segment"):
            if key in part:
                row[key] = label(part[key])
        segments.append(row)
        cursor += count
    intervals = [
        [s["source_start_sample"], s["source_start_sample"] + s["sample_count"]]
        for s in segments
    ]
    require(
        intervals[0][0] == start
        and intervals[-1][1] == stop
        and intervals == run.get("source_sample_intervals", intervals),
        "Segment boundaries disagree",
    )
    clock = hashlib.sha256(times.tobytes() + valid.tobytes()).hexdigest()
    timing = dict(
        sample_rate_hz=rate,
        time_origin=ORIGIN,
        segments=segments,
        packet_clock_sha256=clock,
    )
    datasets.timing(timing)
    return timing, arrays


def voltage_chunks(inputs, directory, run, target, segments, transforms):
    spec = run["trace"]
    if isinstance(spec, str):
        require(spec == target["trace"], "Manifest trace mismatch")
        files = [
            (
                inputs.file(directory, spec),
                sum(p["sample_count"] for p in segments),
                None,
            )
        ]
    else:
        require(
            (
                spec["assembly"] == "concatenate_in_list_order"
                or (spec["assembly"] == "single" and len(segments) == 1)
            )
            and spec["sources"] == target["trace_sources"]
            and len(spec["sources"]) == len(segments)
            and spec["format"] in ("npz", "npy"),
            "Unverified source assembly",
        )
        files = []
        for item, part in zip(spec["sources"], segments):
            require(
                item["sample_count"] == part["sample_count"]
                and item.get("source_sample_start", part["source_start_sample"])
                == part["source_start_sample"]
                and all(
                    item.get(k, part.get(k)) == part.get(k)
                    for k in ("segment", "source_session")
                ),
                "Input segment mismatch",
            )
            key = (
                spec.get("array_key", "clean_counts")
                if spec["format"] == "npz"
                else None
            )
            if key:
                require(
                    item.get("array_key", key)
                    == key
                    == target.get("trace_array_key", key),
                    "Voltage key mismatch",
                )
            files.append(
                (inputs.file(inputs.root, item["path"]), part["sample_count"], key)
            )
    for i, (path, count, key) in enumerate(files):
        if (path.parent / "PACKAGE_TRANSFORM.json").exists():
            # Only the rebuilt runs explicitly name the quantized counts as sorter input.
            meta = json.loads(
                inputs.file(path.parent, "PACKAGE_TRANSFORM.json").read_text(encoding="utf-8")
            )
            require(
                key == "clean_counts"
                and target.get("trace_array_key") == key
                and spec.get("array_key") == key
                and meta["transform"] == "clip then quantize to int16"
                and meta["stored_dtype"] == "int16"
                and meta["uv_per_count"] == run["uv_per_count"]
                and meta["sample_count"] == count,
                "Unverified transformed input",
            )
            transforms.append(
                dict(
                    segment=i,
                    clip_limit_uv=float(meta["clip_limit_uv"]),
                    clipped_samples=int(meta["clipped_samples"]),
                )
            )
        if key:
            with np.load(path, allow_pickle=False) as z:
                require(
                    float(z["uv_per_count"]) == run["uv_per_count"]
                    and float(z["sampling_rate_hz"]) == run["sample_rate_hz"]
                    and int(z["source_sample_start"])
                    == segments[i]["source_start_sample"],
                    "Voltage metadata mismatch",
                )
            with ZipFile(path) as archive, archive.open(key + ".npy") as stream:
                yield from samples(stream, count)
        else:
            with path.open("rb") as stream:
                yield from samples(stream, count)


def samples(stream, count):
    require(
        read_trace_header(stream) == ((count,), np.dtype("<i2")),
        "Expected exact little-endian int16 voltage",
    )
    remaining = count * 2
    while remaining:
        data = stream.read(min(BLOCK, remaining))
        require(data, "Truncated voltage")
        yield data
        remaining -= len(data)
    require(not stream.read(1), "Trailing voltage data")


def write_voltage(path, count, chunks):
    header = chunked_voltage.npy_header(count)
    digest = hashlib.sha256(header)

    with path.open("xb") if path else nullcontext() as stream:
        if stream:
            stream.write(header)
        for data in chunks:
            digest.update(data)
            if stream:
                stream.write(data)
    if path:
        require(checksum(path) == digest.hexdigest(), "Voltage readback mismatch")
    return digest.hexdigest()


def copy_arrays(source, path, mapping, sign=None):
    """Rebuild from numeric arrays only, excluding user attributes and curation nodes."""
    with h5py.File(path, "x") as out:
        if sign:
            out.attrs["sign"] = sign
        for dest, key in mapping.items():
            src = source[key]
            require(
                src.dtype.kind in "iuf"
                and src.ndim in (1, 2)
                and not src.is_virtual
                and not src.external,
                "Invalid numeric input",
            )
            dst = out.create_dataset(
                dest, shape=src.shape, dtype=src.dtype, track_times=False
            )
            for i in range(0, len(src), 4096):
                dst[i : i + 4096] = src[i : i + 4096]
    with h5py.File(path, "r") as saved:
        for dest, key in mapping.items():
            a, b = source[key], saved[dest]
            require(a.dtype == b.dtype and a.shape == b.shape, "Array format changed")
            for i in range(0, len(a), 4096):
                require(
                    a[i : i + 4096].tobytes() == b[i : i + 4096].tobytes(),
                    f"Readback mismatch: {dest}",
                )


def export_events(inputs, folder, core, run, timing, automatic):
    channel = run["channel"]
    sortings = {}
    mapping = {}
    _, parts = datasets.timing(timing)
    windows = datasets.windows(dict(parts=parts, rate=timing["sample_rate_hz"]))
    with h5py.File(inputs.file(folder, "data_" + channel + ".h5"), "r") as data:
        if "thr" in data:
            mapping["thr"] = "thr"
        for sign in ("pos", "neg"):
            count = run["extracted_counts"][sign]
            status = run["clustering_status"][sign]
            if sign not in data:
                require(count == 0 and status == "no_detections", "Missing polarity")
                continue
            times = data[sign + "/times"]
            waves = data[sign + "/spikes"]
            require(
                times.shape == (count,) and waves.ndim == 2 and waves.shape[0] == count,
                "Detection count mismatch",
            )
            previous = -math.inf
            for i in range(0, count, 65536):
                t = times[i : i + 65536]
                require(
                    previous <= t[0]
                    and np.all(np.diff(t) >= 0)
                    and np.all(
                        np.logical_or.reduce([(t >= a) & (t < b) for a, b in windows])
                    ),
                    "Event outside recording intervals or unordered",
                )
                previous = t[-1]
            for key in ("times", "spikes"):
                mapping[sign + "/" + key] = sign + "/" + key
            if status != "clustered":
                require(
                    status in ("below_minimum_for_clustering", "no_detections"),
                    "Unknown clustering status",
                )
                continue
            name = f"sort_{sign}.h5"
            with h5py.File(
                inputs.file(folder, f"sort_{sign}_review/sort_cat.h5"), "r"
            ) as cat:
                require(
                    cat.attrs["sign"] in (sign, sign.encode()),
                    "Catalog polarity mismatch",
                )
                arrays = {
                    k: k for k in ("index", "matches", "groups_orig", "types_orig")
                }
                arrays.update(
                    classes="curation/original_classes"
                    if "curation" in cat
                    else "classes",
                    groups="groups_orig" if automatic else "groups",
                    types="types_orig" if automatic else "types",
                )
                classes = cat[arrays["classes"]][:]
                groups = cat["groups_orig"][:]
                require(
                    set(classes) <= set(groups[:, 0])
                    and set(groups[:, 1]) <= set(cat["types_orig"][:, 0]),
                    "Incomplete automatic baseline",
                )
                if not automatic:
                    reviewed = cat["groups"][:]
                    labels = cat["types"][:]
                    require(
                        set(classes) <= set(reviewed[:, 0])
                        and set(reviewed[:, 1]) <= set(labels[:, 0])
                        and set(labels[:, 1]) <= {-1, 0, 1, 2}
                        and all(
                            len(set(labels[labels[:, 0] == gid, 1])) == 1
                            for gid in set(reviewed[:, 1])
                        ),
                        "Incomplete or ambiguous saved group classifications",
                    )
                copy_arrays(cat, core / name, arrays, sign)
            sortings[sign] = name
        require(sortings, "No clustered polarities")
        copy_arrays(data, core / "events.h5", mapping)
    return sortings


def export_channel(inputs, out, name, path, voltage, warning, npy, automatic):
    run = json.loads(path.read_text(encoding="utf-8"))
    directory = path.parents[2]
    manifest_path = inputs.file(directory, "MANIFEST.json")
    require(
        inputs.file(directory, run["input_manifest"]) == manifest_path,
        "Different input manifest",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("subject", "session", "segment", "uv_per_count", "sample_rate_hz"):
        require(run[key] == manifest[key], f"Conflicting {key}")
    require(
        run["software_filter"] is False
        and run["denoise"] is False
        and "HDF5 event times are ms since first retained sample"
        in run["timestamp_units"],
        "Unrepresented filtering or event origin",
    )
    require(
        math.isfinite(run["uv_per_count"]) and run["uv_per_count"] > 0, "Invalid scale"
    )
    channel = label(run["channel"])
    target = manifest["targets"][channel]
    require(
        path.parents[1].name == channel
        and channel not in manifest.get("excluded_channels", []),
        "Excluded or mismatched channel",
    )
    timing, arrays = clock_map(
        inputs.file(directory, manifest["source_clock"]), run, manifest
    )
    info = dict(
        schema=1,
        subject=label(run["subject"]),
        recording=label(run["session"]),
        channel=channel,
        segment=label(run["segment"]),
        **timing,
    )
    acquisition = label(manifest.get("run", run["session"]))
    run_id = identity(
        name, info["subject"], info["recording"], acquisition, info["segment"]
    )
    count = sum(s["sample_count"] for s in timing["segments"])
    transforms = []
    chunks = voltage_chunks(
        inputs, directory, run, target, timing["segments"], transforms
    )
    storage = {}
    if voltage and not npy:
        tmp = out / "voltage.srv"
        rate = timing["sample_rate_hz"]
        sha = chunked_voltage.pack(tmp, count, rate, chunks)
        storage = dict(
            storage=chunked_voltage.FORMAT,
            chunk_samples=chunked_voltage.chunk_samples(rate),
        )
    else:
        tmp = out / "voltage.npy" if voltage else None
        sha = write_voltage(tmp, count, chunks)
    processing = manifest.get("method") or name
    label(processing)
    source_id = identity(info, acquisition, run["uv_per_count"], processing, sha)
    ref = dict(
        id=source_id,
        name=name + " · " + channel,
        processing=processing,
        sha256=sha,
        uv_per_count=run["uv_per_count"],
    )
    if tmp:
        traces = out / "traces" / source_id[:24]
        if traces.exists():
            require(
                json.loads((traces / "trace.json").read_text(encoding="utf-8"))["id"] == source_id,
                "Trace ID collision",
            )
            tmp.unlink()
        else:
            traces.mkdir(parents=True)
            tmp.rename(traces / tmp.name)
            write_json(
                traces / "trace.json", dict(**info, **ref, voltage=tmp.name, **storage)
            )
    core = out / "core" / identity(run_id, channel)[:24]
    core.mkdir(parents=True)
    sortings = export_events(
        inputs, path.parent / channel, core, run, timing, automatic
    )
    mask_path = inputs.file(directory, run["mask"])
    require(
        mask_path == inputs.file(directory, target["valid_mask"]),
        "Mask reference mismatch",
    )
    mask = mask_io.load_mask(mask_path)
    require(mask.shape == (count,), "Mask length mismatch")
    dest = core / "mask.h5"
    mask_io.save_mask(dest, mask)
    saved = mask_io.load_mask(dest)
    for i in range(0, count, BLOCK):
        require(
            np.array_equal(mask[i : i + BLOCK], saved[i : i + BLOCK]),
            "Mask readback mismatch",
        )
    mask_ranges.add_export_index(saved, Event())
    np.savez_compressed(
        core / "clock.npz",
        source_sample_starts=arrays[0],
        packet_timestamps_us=arrays[1],
        valid_sample_counts=arrays[2],
        sample_rate_hz=run["sample_rate_hz"],
    )
    provenance = {
        k: run[k]
        for k in (
            "seed",
            "threshold",
            "waveform_guard_samples",
            "software_filter",
            "denoise",
            "clustering_status",
            "extracted_counts",
            "combinato_revision",
            "spc_sha256",
            "numpy",
            "tables",
            "pywavelets",
        )
        if k in run
    }
    provenance.update(
        acquisition=acquisition,
        baseline="automatic" if automatic else "saved_groups",
        waveform_units="uV",
        clock="clock.npz",
    )
    if "python" in run:
        provenance["python"] = run["python"].split()[0]
    for k in (
        "mask_definition",
        "join_exclusion",
        "buffer_seconds",
        "training_stride_samples",
        "blend_seconds_each_side",
    ):
        if k in manifest:
            provenance[k] = manifest[k]
    require(
        not re.search(
            r"(/Users/|/home/|/Volumes/|[a-zA-Z]:[\\/])", encoded(provenance).decode()
        ),
        "Path in provenance",
    )
    notes = [warning, manifest.get("warning", "")]
    if transforms:
        provenance["quantization_before_sorting"] = transforms
        notes.append(
            f"Quantized sorter input. {sum(x['clipped_samples'] for x in transforms)} clipped samples."
        )
    if channel in manifest.get("manual_exclusions", {}):
        notes.append("Additional exclusions applied. Inspect the validity mask.")
    notes = " · ".join(label(n) for n in notes if n)
    uid = identity(
        run_id,
        source_id,
        checksum(core / "events.h5"),
        [checksum(core / f) for f in sortings.values()],
    )
    from .sorting import original_settings

    settings = original_settings(
        provenance, directory.parent.name, manifest.get("extraction_block_seconds", 60)
    )
    write_json(core / "sorting_settings.json", settings)
    write_json(
        core / "sort.json",
        dict(
            **info,
            id=uid,
            run_id=run_id,
            method_id=settings["method"],
            sorting_settings_sha256=checksum(core / "sorting_settings.json"),
            name=name,
            source=ref,
            events="events.h5",
            sortings=sortings,
            mask=dest.name,
            mask_sha256=checksum(dest),
            warning=notes,
            provenance=provenance,
        ),
    )
    return dict(
        name=name,
        channel=channel,
        counts=run["extracted_counts"],
        polarities=list(sortings),
        samples=count,
    )


def hashes(directory):
    entries = {}
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "Links are not portable")
        if p.is_file() and p != directory / "checksums.json":
            entries[p.relative_to(directory).as_posix()] = checksum(p)
    return entries


def check_core(path):
    """Recheck retained packet timing and stable identities after relocation."""
    core = path.parent
    meta = datasets.read(path)
    if "sorting_settings_sha256" in meta:
        require(
            checksum(core / "sorting_settings.json") == meta["sorting_settings_sha256"],
            "Sorting settings checksum mismatch",
        )
    origin = meta["provenance"]["acquisition"]
    require(
        meta["provenance"]["baseline"] in ("automatic", "saved_groups"),
        "Unknown group baseline",
    )
    first = meta["segments"][0]["source_start_sample"]
    last = meta["segments"][-1]
    stop = last["source_start_sample"] + last["sample_count"]
    cursor = 0
    parts = []
    for row in meta["segments"]:
        count = row["sample_count"]
        part = dict(
            combined_start=cursor,
            combined_stop=cursor + count,
            source_sample_start=row["source_start_sample"],
            time_start_ms=row["time_start_ms"],
        )
        for key in ("source_session", "segment"):
            if key in row:
                part[key] = row[key]
        parts.append(part)
        cursor += count
    timing, _ = clock_map(
        core / "clock.npz",
        dict(
            sample_rate_hz=meta["sample_rate_hz"],
            source_sample_interval=[first, stop],
            concatenated_segments=parts,
        ),
        dict(source_sample_start=first, source_sample_stop_exclusive=stop),
    )
    require(
        all(meta[k] == v for k, v in timing.items()),
        "Clock evidence disagrees with sort",
    )
    info = {
        k: meta[k]
        for k in ("schema", "subject", "recording", "channel", "segment", *timing)
    }
    ref = meta["source"]
    require(
        identity(info, origin, ref["uv_per_count"], ref["processing"], ref["sha256"])
        == ref["id"],
        "Source identity mismatch",
    )
    run_id = identity(
        meta["name"], meta["subject"], meta["recording"], origin, meta["segment"]
    )
    files = [
        checksum(core / f"sort_{sign}.h5")
        for sign in ("pos", "neg")
        if sign in meta["sortings"]
    ]
    require(
        run_id == meta["run_id"]
        and identity(run_id, ref["id"], checksum(core / "events.h5"), files)
        == meta["id"],
        "Baseline identity mismatch",
    )
    require(
        meta["events"] == "events.h5"
        and meta["mask"] == "mask.h5"
        and all(name == f"sort_{sign}.h5" for sign, name in meta["sortings"].items()),
        "Unexpected export layout",
    )


def validate(root):
    root = Path(root).resolve(strict=True)
    sizes = {}
    # A download may include complete methods or individual subject/method pairs.
    parts = sorted(p.name for p in root.glob("traces-*") if p.is_dir())
    for kind in ("core", "traces", "behavior", *parts):
        folder = root / kind
        if kind != "core" and not folder.exists():
            continue
        require(not folder.is_symlink(), "Linked bundle")
        files = hashes(folder)
        require(
            files and files == json.loads((folder / "checksums.json").read_text(encoding="utf-8")),
            f"{kind} checksums or file inventory changed",
        )
        sizes[kind] = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    require(
        "traces" not in sizes or not any(k in sizes for k in parts),
        "Choose either combined or separate trace bundles",
    )
    with tempfile.TemporaryDirectory() as work:
        records, errors = datasets.scan(root, Path(work))
        require(records and not errors, str(errors) or "Empty bundle")
        require(
            {r["manifest"] for r in records}
            == set((root / "core").glob("*/sort.json")),
            "Unexpected inventory",
        )
        for path in {r["manifest"] for r in records}:
            check_core(path)
            mask_ranges.validate_export_index(
                mask_io.load_mask(path.parent / "mask.h5"), Event()
            )
        linked = set()
        cache = {}
        for r in records:
            datasets.verify_optional(r, cache, Event())
            require(r.get("mask_verified"), "Invalid mask")
            component = "traces-" + str(r.get("method_id"))
            subject_part = (
                "traces-"
                + r["subject"].replace("_", "-")
                + "-"
                + str(r.get("method_id"))
            )
            matches = [
                name for name in ("traces", component, subject_part) if name in sizes
            ]
            require(len(matches) <= 1, "Overlapping trace bundles")
            if matches:
                require(r["trace"], "Missing or ambiguous voltage")
                require(
                    r["trace"][0].parent.parent == root / matches[0],
                    "Trace in wrong method bundle",
                )
                datasets._verify_trace(r, cache, Event())
                linked.add(r["trace"][0])
        require(linked == set(root.rglob("trace.json")), "Unreferenced trace")
    return dict(
        bytes=sizes, sorts=len({r["run_key"] for r in records}), polarities=len(records)
    )


def export(
    root,
    destination,
    runs,
    channels=(),
    core_only=False,
    warning="",
    *,
    npy=False,
    automatic=False,
):
    inputs = Inputs(root)
    dest = Path(destination).resolve()
    require(not dest.exists(), "Choose a new destination")
    require(
        not dest.is_relative_to(Path(__file__).resolve().parents[2]),
        "Keep exports outside the software repository",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".export-") as scratch:
        out = Path(scratch) / "dataset"
        out.mkdir(mode=0o700)
        rows = []
        skipped = []
        for name, directory in runs:
            label(name)
            folder = (inputs.root / directory).resolve(strict=True)
            require(
                folder.is_relative_to(inputs.root)
                and (folder / "MANIFEST.json").is_file(),
                "Expected a segment folder with MANIFEST.json",
            )
            found = set()
            for path in sorted(folder.glob("*/combinato/RUN.json")):
                channel = path.parents[1].name
                if channels and channel not in channels:
                    continue
                found.add(channel)
                path = inputs.file(folder, path)
                data = json.loads(path.read_text(encoding="utf-8"))
                if not channels and set(data["clustering_status"].values()) <= {
                    "no_detections",
                    "below_minimum_for_clustering",
                }:
                    skipped.append([name, channel, "no clustered polarity"])
                    continue
                rows.append(
                    export_channel(
                        inputs, out, name, path, not core_only, warning, npy, automatic
                    )
                )
            require(
                found and not set(channels) - found,
                f"Missing channels in {name}: {set(channels) - found}",
            )
        for folder in out.iterdir():
            write_json(folder / "checksums.json", hashes(folder))
        result = validate(out)
        inputs.check()
        require(not dest.exists(), "Destination already exists")
        out.rename(dest)
    return dict(**result, channels=rows, skipped=skipped)
