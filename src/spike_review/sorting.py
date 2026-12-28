"""Named, local sorting runs. Only installed code defines executable settings."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
import time
import tempfile

import h5py
import numpy as np

from . import datasets
from .combinato_browser.runtime import PROJECT_ROOT
from .exporter import (
    checksum,
    identity,
    label,
    require,
    write_json,
    check_core,
    copy_arrays,
)

REVISION = "91bbf02c8eebadba3314e1ccaa0a928216cc5471"
SIGNS = ("pos", "neg")
# The later legacy pipelines replaced invalid samples before noise estimation.
LAYOUTS = {
    "blocked": ("lrr", False),
    "spectral": ("si", False),
    "blocked_lrr_rms_gap20": ("lrr", True),
    "blocked_lrr_sixth_order": ("lrr", True),
    "spectral_sixth_order": ("si", True),
    "spectral_sixth_order_low_comb": ("si", True),
}


def recipe(fill, seed, threshold=5.0, polarity="both"):
    from combinato import options, artifact_criteria
    from combinato.extract.extract_spikes import options as extraction

    keys = """MaxClustersPerTemp MinSpikesPerClusterMultiSelect RecursiveDepth
        ReclusterClusters MinInputSizeRecluster FirstMatchFactor SecondMatchFactor
        MaxDistMatchGrouping MinInputSize TempStep MarkArtifactClasses
        FractionOfBiggestCluster nFeatures Wavelet RecheckArtifacts feature_factor
        ExcludeVariableClustersMatch FirstMatchMaxDist SecondMatchMaxDist""".split()
    return dict(
        schema=1,
        combinato_revision=REVISION,
        seed=seed,
        polarity=polarity,
        extraction=dict(
            extraction,
            threshold_factor=threshold,
            do_filter=False,
            denoise=False,
            block_seconds=60,
            halo_ms=100,
            guard_samples=[-24, 50],
            fill_invalid_with_median=fill,
            noise="median(abs(valid core voltage)) / 0.6745",
        ),
        clustering={key: options[key] for key in keys},
        artifact_criteria=artifact_criteria,
        spc=dict(
            max_events_per_session=20000,
            min_temp=0,
            max_temp=0.201,
            cycles=100,
            neighbors=11,
        ),
    )


def original_settings(provenance, layout, block_seconds=60):
    method, fill = LAYOUTS.get(layout, (None, None))
    known = (
        method
        and block_seconds == 60
        and provenance.get("combinato_revision") == REVISION
        and provenance.get("threshold")
        == "5 × median(|valid voltage|) / 0.6745 per 60 s core"
        and provenance.get("waveform_guard_samples") == [-24, 50]
        and provenance.get("software_filter") is False
        and provenance.get("denoise") is False
        and type(provenance.get("seed")) is int
    )
    return dict(
        schema=1,
        method=method,
        recorded=provenance,
        reconstructed_defaults=recipe(fill, provenance["seed"]) if known else None,
    )


def select(args, workspace):
    from .combinato_browser.runtime import data_folder

    root = args.dataset or data_folder(workspace)
    records, errors = datasets.scan(root, workspace)
    candidates = {}
    for r in records:
        if (
            r["session"] != args.recording
            or r["channel"] != args.channel
            or (args.subject and r["subject"] != args.subject)
            or (args.segment and r["segment"] != args.segment)
            or (args.source_id and r["source_ref"]["id"] != args.source_id)
        ):
            continue
        meta = datasets.read(r["manifest"])
        if "provenance" not in meta:
            continue
        p = meta["provenance"]
        if "sorting_settings_sha256" in meta:
            path = datasets.resolve(
                Path(root).resolve(), r["manifest"], "sorting_settings.json"
            )
            require(
                checksum(path) == meta["sorting_settings_sha256"],
                "Sorting settings checksum mismatch",
            )
            settings = json.loads(path.read_bytes())
        else:
            # Early portable trial bundles predated the recipe sidecar.
            settings = original_settings(
                p,
                {"Blocked LR trial": "blocked", "Spectral trial": "spectral"}.get(
                    meta["name"]
                ),
            )
        if settings["method"] == args.method:
            candidates[r["run_key"]] = (r, meta, settings)
    require(
        candidates,
        "No matching exported sort with method metadata. Check --dataset or re-export. "
        + " ".join(errors[:2]),
    )
    require(
        len(candidates) == 1,
        "Ambiguous input. Specify --subject, --segment or --source-id. Choices: "
        + ", ".join(x[0]["source_ref"]["id"] for x in candidates.values()),
    )
    r, meta, settings = next(iter(candidates.values()))
    defaults = settings["reconstructed_defaults"]
    require(
        defaults and r["rate"] == 32000, "Unsupported legacy settings or sample rate"
    )
    fill = defaults["extraction"]["fill_invalid_with_median"]
    seed = meta["provenance"]["seed"]
    require(
        type(fill) is bool and defaults == recipe(fill, seed),
        "Incompatible sorting defaults",
    )
    seed = seed if args.seed is None else args.seed
    require(
        type(seed) is int and 0 < seed < 2**31, "Seed must be a positive 31-bit integer"
    )
    require(0 < args.threshold < np.inf, "Threshold must be positive and finite")
    require(
        r["trace"] and r["mask"],
        "Attach the matching cleaned trace and validity mask. " + r["trace_status"],
    )
    check_core(r["manifest"])
    require(1 <= args.features <= 63, "Choose 1 to 63 wavelet features")
    require(
        0 < args.group_distance < np.inf,
        "Grouping distance must be positive and finite",
    )
    settings = recipe(fill, seed, args.threshold, args.polarity)
    settings["clustering"].update(
        nFeatures=args.features, MaxDistMatchGrouping=args.group_distance
    )
    return r, meta, settings


def extract(r, config, folder):
    from combinato import DefaultFilter
    from combinato.extract.extract_spikes import extract_spikes, options
    from combinato.extract.tools import OutFile

    source = r["source"]
    valid = datasets.mask_data(r)
    require(valid is not None, "Verified validity mask required")
    fs = int(r["rate"])
    block = config["block_seconds"] * fs
    halo = config["halo_ms"] * fs // 1000
    before, after = config["guard_samples"]
    filt = DefaultFilter(1 / fs)
    saved = options.copy()
    counts = dict.fromkeys(SIGNS, 0)
    writer = OutFile("wire", "data_wire.h5", destination=str(folder))
    try:
        options.update(do_filter=False, denoise=False)
        for part in r["parts"]:
            a, b = part["combined_start"], part["combined_stop"]
            for start in range(a, b, block):
                stop = min(b, start + block)
                left, right = max(a, start - halo), min(b, stop + halo)
                voltage = (
                    source.data[left:right].astype(np.float32) * source.uv_per_count
                )
                mask = valid[left:right]
                core = voltage[start - left : stop - left][
                    mask[start - left : stop - left]
                ]
                if not len(core):
                    continue
                median = float(np.median(abs(core)))
                if config["fill_invalid_with_median"]:
                    voltage[~mask] = median
                scale = float(np.median(abs(voltage)))
                require(scale and median, f"Zero noise estimate at sample {start}")
                threshold = config["threshold_factor"] * median / 0.6745
                options["threshold_factor"] = threshold * 0.6745 / scale
                times = (
                    part["time_start_ms"]
                    + (np.arange(left, right, dtype=float) - a) * 1000 / fs
                )
                result = extract_spikes(voltage, times, 1 / fs, filt)
                prefix = np.r_[0, np.cumsum(~mask, dtype=np.int32)]
                for k, sign in enumerate(SIGNS):
                    waves, t = result[k]
                    idx = left + np.searchsorted(times, t)
                    inside = (
                        (idx >= start)
                        & (idx < stop)
                        & (idx + before >= a)
                        & (idx + after <= b)
                    )
                    safe = (
                        prefix[np.clip(idx - left + after, 0, right - left)]
                        == prefix[np.clip(idx - left + before, 0, right - left)]
                    )
                    keep = inside & safe
                    result[k] = (waves[keep], t[keep])
                    counts[sign] += int(keep.sum())
                result[2] = [(times[start - left], times[stop - 1 - left], threshold)]
                writer.write(result)
    finally:
        options.update(saved)
        writer.close()
    return counts


def cluster(folder, sign, settings, binary):
    seed = settings["seed"]
    jobs = f"sort_{sign}_local.txt"
    commands = [
        [
            "prepare",
            "--datafile",
            "wire/data_wire.h5",
            *(["--neg"] if sign == "neg" else []),
            "--label",
            "local",
        ],
        ["cluster", "--jobs", jobs, "--single", "--rng", str(seed)],
        [
            "combine",
            "--jobs",
            jobs,
            "--single",
            "--no-plots",
            "--label",
            sign + "_local",
        ],
    ]
    env = dict(
        os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    for cmd in commands:
        log = folder / f"{sign}_{cmd[0]}.log"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "spike_review._sort_worker",
                    str(binary),
                    str(settings["clustering"]["nFeatures"]),
                    str(settings["clustering"]["MaxDistMatchGrouping"]),
                    *cmd,
                ],
                cwd=folder,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        require(result.returncode == 0, f"{cmd[0]} failed. See {log}")
    return folder / "wire" / (sign + "_local") / "sort_cat.h5"


def run(args, workspace=PROJECT_ROOT):
    from importlib.metadata import version

    name = label(args.name.strip())
    require(name.casefold() != "original", "Original is reserved")
    r, meta, settings = select(args, workspace)
    from .cli import executable

    binary = executable(args.spc)
    require(binary, "Set SPIKE_REVIEW_SPC or pass --spc with a trusted SPC executable")
    parent = workspace / "new-sortings"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / identity(meta["id"], name.casefold())
    require(not dest.exists(), "Sorting name already used for this channel")
    started = time.time()
    cancel = Event()
    cache = {}
    datasets.verify_optional(r, cache, cancel)
    require(r.get("mask_verified"), "Mask verification failed")
    datasets._verify_trace(r, cache, cancel)
    folder = Path(tempfile.mkdtemp(prefix=".work-", dir=parent))
    print("Working in", folder, flush=True)
    try:
        settings.update(
            name=name,
            parent_id=meta["id"],
            source_id=meta["source"]["id"],
            mask_sha256=meta["mask_sha256"],
            spc_sha256=checksum(binary),
            python=sys.version.split()[0],
            versions={
                key: version(key)
                for key in (
                    "numpy",
                    "scipy",
                    "tables",
                    "PyWavelets",
                    "spike-sort-review",
                )
            },
        )
        write_json(folder / "sorting_settings.json", settings)
        counts = extract(r, settings["extraction"], folder)
        print("Detected", counts, flush=True)
        sortings = {}
        for sign, count in counts.items():
            if (
                args.polarity not in ("both", sign)
                or count < settings["clustering"]["MinInputSize"]
            ):
                continue
            path = cluster(folder, sign, settings, binary)
            filename = f"sort_{sign}.h5"
            with h5py.File(path, "r") as cat:
                require(
                    np.array_equal(np.sort(cat["index"][:]), np.arange(count)),
                    "Incomplete event assignments",
                )
                require(
                    set(cat["classes"][:]) <= set(cat["groups"][:, 0])
                    and set(cat["groups"][:, 1]) <= set(cat["types"][:, 0]),
                    "Incomplete grouping",
                )
                copy_arrays(
                    cat,
                    folder / filename,
                    {
                        k: k
                        for k in (
                            "index",
                            "classes",
                            "matches",
                            "groups",
                            "types",
                            "groups_orig",
                            "types_orig",
                        )
                    },
                    sign,
                )
            sortings[sign] = filename
        require(sortings, "Too few events for clustering in the selected polarities")
        require(
            datasets.available(r)
            and datasets.mask_data(r) is not None
            and all(datasets.stamp(k) == v for k, v in r["core_stamps"].items()),
            "Input changed during sorting",
        )
        (folder / "wire/data_wire.h5").rename(folder / "events.h5")
        shutil.rmtree(folder / "wire")
        result = dict(
            schema=1,
            id=identity(meta["id"], settings),
            name=name,
            parent_id=meta["id"],
            source_id=meta["source"]["id"],
            events="events.h5",
            sortings=sortings,
            status="complete",
            counts=counts,
            started=started,
            seconds=time.time() - started,
        )
        manifest = folder / "result.json"
        write_json(manifest, result)
        local_rows(r, manifest, cancel, cache)
        folder.rename(dest)
    except BaseException as exc:
        write_json(
            folder / "failure.json",
            dict(
                status="failed",
                error=str(exc),
                started=started,
                seconds=time.time() - started,
            ),
        )
        raise
    print(
        f"Completed {name} in {dest}. Refresh the viewer, select {name} under Sorting and click Open."
    )


def local_rows(parent, path, cancel, cache):
    info = datasets.read(path)
    base = datasets.read(parent["manifest"])
    require(
        info["status"] == "complete"
        and info["parent_id"] == base["id"]
        and info["source_id"] == base["source"]["id"],
        "Wrong sorting parent",
    )
    meta = dict(base, id=info["id"], events=info["events"], sortings=info["sortings"])
    rows = datasets._core(
        path.parent.resolve(), path, meta, parent["workspace"], cancel, cache
    )
    for row in rows:
        row["sorting_name"] = label(info["name"])
        row["parent_id"] = info["parent_id"]
        row["manifest"] = parent["manifest"]
        row["core_stamps"][parent["manifest"]] = datasets.stamp(parent["manifest"])
        for key in (
            "trace",
            "trace_status",
            "mask",
            "mask_sha256",
            "raw",
            "raw_sha256",
            "clock_file",
            "behavior",
        ):
            if key in parent:
                row[key] = parent[key]
    return rows


def inventory(root, workspace, cache, *, cancel):
    records, errors = datasets.scan(root, workspace, cache, cancel=cancel)
    parents = {r["run_key"]: r for r in records}
    for path in sorted((workspace / "new-sortings").glob("*/result.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            info = datasets.read(path)
            parent = parents.get(info["parent_id"])
            if parent:
                require(
                    path.parent.name
                    == identity(info["parent_id"], info["name"].casefold()),
                    "Invalid sorting directory",
                )
                records.extend(local_rows(parent, path, cancel, cache))
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            IndexError,
            AttributeError,
        ) as exc:
            errors.append(f"Local sorting {path.parent.name} · {exc}")
    return records, errors
