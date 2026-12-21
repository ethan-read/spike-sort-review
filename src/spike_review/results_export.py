"""Export lightweight, Git-friendly sorting results (metadata, event times, plots).

Never exports core datasets, voltage traces, raw recordings, waveforms, thumbnails,
or local filesystem paths. Personal notes and confidence stay excluded unless
explicitly requested.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event

import h5py
import numpy as np

from . import datasets, sorting
from .combinato_browser.calculations import autocorrelogram
from .combinato_browser.manual import event_digest, group_members, read_overlays
from .combinato_browser.note_store import NoteStore
from .combinato_browser.runtime import PROJECT_ROOT
from .combinato_rate_trace import firing_rate

TYPE_LABELS = {
    -2: "non_noise",
    -1: "artifact",
    0: "unassigned",
    1: "mu",
    2: "su",
}
ALLOWED_EXTENSIONS = {".json", ".txt", ".md", ".png"}
MANAGED_ENTRIES = ("manifest.json", "README.md", "shared-notes.json", "sorts")
WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _slug(value, fallback="item"):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._- ")
    if not cleaned:
        cleaned = fallback
    if cleaned.upper().split(".", 1)[0] in WINDOWS_RESERVED:
        cleaned = "_" + cleaned
    return cleaned[:64]


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _review_sortdir(record, workspace, cancel, cache):
    """Return the existing private review folder for this record without creating one."""
    if workspace is None:
        return None
    cat_hash = datasets.digest(record["baseline"], cancel, cache)
    event_hash = datasets.digest(Path(record["datafile"]), cancel, cache)
    identity = [record["run_key"], record["sign"], event_hash, cat_hash]
    key = hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    folder = Path(workspace) / "reviews" / key / ("sort_" + record["sign"] + "_review")
    return folder if (folder / "sort_cat.h5").is_file() else None


def _read_catalog(cat_path, events_path, sign):
    """Read group membership, classifications, and event times/waveforms safely."""
    with h5py.File(events_path, "r") as events:
        all_times = np.asarray(events[f"{sign}/times"][:], dtype=float)
        all_spikes = np.asarray(events[f"{sign}/spikes"][:], dtype=float)
    with h5py.File(cat_path, "r") as cat:
        index = np.asarray(cat["index"][:], dtype=np.int64)
        classes = np.asarray(cat["classes"][:], dtype=np.int64)
        assignments = np.asarray(cat["groups"][:], dtype=np.int64)
        type_rows = np.asarray(cat["types"][:], dtype=np.int64)
        types = {int(gid): int(typ) for gid, typ in type_rows}
        extra = {}
        if "curation" in cat and "manual_clusters" in cat["curation"]:
            node = cat["curation"]
            version = int(node.attrs.get("version", 0))
            manual_ids = set(map(int, node["manual_clusters"][:]))
            if version == 2:
                extra = read_overlays(np.asarray(node["members"][:], dtype=np.int64))
                if "group_types" in node:
                    for gid, typ in np.asarray(node["group_types"][:], dtype=np.int64):
                        types.setdefault(int(gid), int(typ))
            elif version == 1:
                extra = {
                    int(cid): (int(gid), index[classes == cid])
                    for cid, gid in assignments
                    if int(cid) in manual_ids
                }
                keep = ~np.isin(assignments[:, 0], sorted(manual_ids))
                assignments = assignments[keep]
                if "original_classes" in node:
                    classes = np.asarray(node["original_classes"][:], dtype=np.int64)
            else:
                raise ValueError(f"Unsupported manual curation format version {version}")
    groups = []
    for gid, _cluster_count, ids in group_members(index, classes, assignments, extra):
        native_classes = sorted(
            int(cid) for cid in assignments[assignments[:, 1] == gid, 0]
        )
        manual_classes = sorted(
            int(cid) for cid, (owner, _) in extra.items() if owner == gid
        )
        typ = int(types.get(gid, 0))
        if gid == -1 and gid not in types:
            typ = -1
        times = np.sort(all_times[ids])
        spikes = all_spikes[ids]
        groups.append(
            dict(
                group_id=int(gid),
                group_type=typ,
                group_type_name=TYPE_LABELS.get(typ, "unknown"),
                classes=native_classes,
                manual_classes=manual_classes,
                event_ids=ids,
                event_digest=event_digest(ids),
                times_ms=times,
                spikes_uv=spikes,
            )
        )
    return groups


def _group_metrics(times, spikes, windows):
    count = int(len(times))
    total_s = sum((stop - start) / 1000.0 for start, stop in windows) if windows else 0.0
    mean_rate = round(count / total_s, 6) if total_s > 0 else None
    isi_pct = None
    if count > 1:
        isis = np.diff(times)
        valid_isi = isis[np.isfinite(isis) & (isis >= 0)]
        if len(valid_isi):
            isi_pct = round(float(np.mean(valid_isi < 3.0) * 100.0), 4)
    p2t = None
    if len(spikes) and spikes.shape[1]:
        mean_wave = np.nanmean(spikes, axis=0)
        if np.all(np.isfinite(mean_wave)):
            p2t = round(float(np.max(mean_wave) - np.min(mean_wave)), 4)
    return mean_rate, isi_pct, p2t


def _write_event_times(path, record, group):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# sort_id: {record['run_key']}",
        f"# sign: {record['sign']}",
        f"# group_id: {group['group_id']}",
        f"# group_type: {group['group_type_name']}",
        f"# event_count: {len(group['times_ms'])}",
        f"# event_digest: {group['event_digest']}",
        "# time_origin: ms_from_first_retained_sample",
        "# unit: ms",
    ]
    lines = header + [f"{t:.6f}" for t in group["times_ms"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_group_plot(path, record, group, windows, mean_rate, isi_pct):
    """Render a compact 2x2 diagnostic summary PNG using stored events only."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path.parent.mkdir(parents=True, exist_ok=True)
    times = group["times_ms"]
    spikes = group["spikes_uv"]
    rate_hz = float(record["rate"])
    fig = Figure(figsize=(8.4, 5.6), dpi=120)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ax_wave, ax_isi, ax_acg, ax_rate = axes.ravel()

    # 1. Mean +/- SD stored waveform
    if len(spikes) and spikes.shape[1]:
        x_ms = np.arange(spikes.shape[1], dtype=float) * 1000.0 / rate_hz
        mean_w = np.nanmean(spikes, axis=0)
        std_w = np.nanstd(spikes, axis=0)
        ax_wave.fill_between(x_ms, mean_w - std_w, mean_w + std_w, alpha=0.25, color="#1f77b4")
        ax_wave.plot(x_ms, mean_w, color="#1f77b4", linewidth=1.6)
        ax_wave.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")
        ax_wave.set_xlabel("Time from waveform start (ms)")
        ax_wave.set_ylabel("Amplitude (µV)")
        ax_wave.set_title(f"Stored waveform (n={len(spikes)})")
    else:
        ax_wave.text(0.5, 0.5, "No waveforms", ha="center", va="center", transform=ax_wave.transAxes)
        ax_wave.set_title("Stored waveform")

    # 2. ISI histogram (0-50 ms)
    if len(times) > 1:
        isis = np.diff(times)
        isis_in = isis[(isis >= 0.0) & (isis <= 50.0)]
        ax_isi.hist(isis_in, bins=np.arange(0, 51, 1), color="#4c78a8", edgecolor="none")
        ax_isi.axvline(3.0, color="#d62728", linestyle="--", linewidth=1.0)
        ax_isi.set_xlim(0, 50)
    ax_isi.set_xlabel("ISI (ms)")
    ax_isi.set_ylabel("Count")
    isi_label = f" · <3 ms: {isi_pct:.2f}%" if isi_pct is not None else ""
    ax_isi.set_title(f"ISI (0–50 ms){isi_label}")

    # 3. Autocorrelogram (0-100 ms, 1 ms bins)
    acg = autocorrelogram(times, max_lag_ms=100, bin_ms=1)
    lags = np.arange(1, len(acg))
    ax_acg.bar(lags, acg[1:], width=1.0, color="#4c78a8", align="center")
    ax_acg.set_xlim(0, 100)
    ax_acg.set_xlabel("Lag (ms)")
    ax_acg.set_ylabel("Count")
    ax_acg.set_title("Autocorrelogram (1–100 ms)")

    # 4. Firing rate across retained segments
    if windows:
        traces = firing_rate(times, windows)
        for edges, rates in traces:
            if len(rates):
                centers_s = (edges[:-1] + edges[1:]) / 2000.0
                ax_rate.plot(centers_s, rates, color="#2ca02c", linewidth=1.0)
        ax_rate.set_xlabel("Time (s)")
        ax_rate.set_ylabel("Rate (Hz)")
        ax_rate.set_title("Firing rate (1 s bins)")
    else:
        ax_rate.text(
            0.5,
            0.5,
            "Segment intervals unavailable",
            ha="center",
            va="center",
            transform=ax_rate.transAxes,
        )
        ax_rate.set_title("Firing rate")

    rate_text = f" · {mean_rate:.2f} Hz" if mean_rate is not None else ""
    title = (
        f"{record['subject']} · {record['session']} · {record['channel']} · "
        f"{record['sign']} · Group {group['group_id']} ({group['group_type_name'].upper()}) · "
        f"{len(times)} events{rate_text}"
    )
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, format="png")


def _select_records(records, subjects=(), recordings=(), channels=(), methods=()):
    def norm(items):
        return {item.casefold() for item in items}

    sub_f, rec_f, ch_f, meth_f = map(norm, (subjects, recordings, channels, methods))
    selected = []
    for r in records:
        if "sorting_name" in r:
            continue
        if sub_f and r["subject"].casefold() not in sub_f:
            continue
        if rec_f and r["session"].casefold() not in rec_f:
            continue
        if ch_f and r["channel"].casefold() not in ch_f:
            continue
        if meth_f:
            candidates = {r["run"].casefold()}
            if r.get("method_id"):
                candidates.add(str(r["method_id"]).casefold())
            if not (candidates & meth_f):
                continue
        selected.append(r)
    return selected


def _sort_rel_dir(record, used_dirs):
    run_label = record.get("method_id") or record["run"]
    base = Path("sorts") / _slug(record["subject"], "subject") / _slug(
        record["session"], "recording"
    ) / _slug(run_label, "run") / _slug(record["channel"], "channel") / _slug(
        record["sign"], "sign"
    )
    rel = base
    if rel.as_posix() in used_dirs:
        rel = base.parent / f"{base.name}_{record['run_key'][:8]}"
    used_dirs.add(rel.as_posix())
    return rel


def _summary_markdown(manifest):
    lines = [
        "# Spike Sort Results",
        "",
        "Lightweight review outputs generated by `spike-review export-results`.",
        "Core HDF5 datasets (`core.zip`) and voltage traces are stored separately.",
        "No thumbnails or continuous voltage files are included in this export.",
        "",
        f"- Generated (UTC): `{manifest['generated_utc']}`",
        f"- Sorts exported: {manifest['summary']['sorts']}",
        f"- Groups exported: {manifest['summary']['groups']}",
        f"- Single-unit (SU): {manifest['summary']['by_type'].get('su', 0)}",
        f"- Multi-unit (MU): {manifest['summary']['by_type'].get('mu', 0)}",
        f"- Artifact: {manifest['summary']['by_type'].get('artifact', 0)}",
        f"- Unassigned: {manifest['summary']['by_type'].get('unassigned', 0)}",
        "",
        "| Subject | Recording | Method / Run | Channel | Sign | Source | SU | MU | Art | Unassigned | Metadata |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for entry in manifest["sorts"]:
        counts = entry["group_counts"]
        lines.append(
            f"| {entry['subject']} | {entry['recording']} | {entry['run_name']} | "
            f"{entry['channel']} | {entry['sign']} | {entry['catalog_source']} | "
            f"{counts.get('su', 0)} | {counts.get('mu', 0)} | "
            f"{counts.get('artifact', 0)} | {counts.get('unassigned', 0)} | "
            f"[metadata.json]({entry['metadata_file']}) |"
        )
    if manifest["notes_included"]:
        lines.extend(["", "Signed group notes are included in [shared-notes.json](shared-notes.json)."])
    return "\n".join(lines) + "\n"


def _verify_stage(stage):
    for path in stage.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in export: {path.name}")
        if path.is_file() and path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Disallowed file type in results export: {path.name}")


def _publish(stage, destination, replace):
    destination = Path(destination).resolve()
    if destination.exists():
        if not destination.is_dir():
            raise ValueError("Destination must be a directory")
        existing = [p for p in destination.iterdir() if p.name != ".git"]
        if existing and not replace:
            raise ValueError(
                "Destination is not empty. Choose a new directory or pass --replace."
            )
    else:
        destination.mkdir(parents=True, exist_ok=True)
    if replace:
        for name in MANAGED_ENTRIES:
            target = destination / name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
    for item in stage.iterdir():
        target = destination / item.name
        if target.exists():
            raise ValueError(f"Refusing to overwrite unexpected entry: {item.name}")
        shutil.move(str(item), str(target))


def export_results(
    dataset,
    destination,
    *,
    workspace=PROJECT_ROOT,
    subjects=(),
    recordings=(),
    channels=(),
    methods=(),
    candidates_only=False,
    plots=True,
    all_plots=False,
    include_notes=False,
    author="",
    use_baseline=False,
    replace=False,
):
    """Export metadata, event-time lists, and optional summary PNGs to destination."""
    dataset_root = Path(dataset).resolve(strict=True)
    dest_path = Path(destination).resolve()
    if dest_path == dataset_root or dest_path.is_relative_to(dataset_root):
        raise ValueError("Destination must be outside the dataset folder")
    if author and any(ord(c) < 32 for c in author):
        raise ValueError("Invalid author label")

    cancel = Event()
    cache = {}
    all_records, errors = sorting.inventory(
        dataset_root, Path(workspace), cache, cancel=cancel
    )
    records = _select_records(
        all_records,
        subjects=subjects,
        recordings=recordings,
        channels=channels,
        methods=methods,
    )
    if not records:
        detail = f" ({errors[0]})" if errors else ""
        raise ValueError(f"No matching sortings found in {dataset_root}{detail}")

    records.sort(
        key=lambda r: (
            r["subject"].casefold(),
            r["session"],
            (r.get("method_id") or r["run"]).casefold(),
            r["channel"].casefold(),
            r["sign"],
            r["run_key"],
        )
    )
    if dest_path.exists() and not replace:
        if any(p.name != ".git" for p in dest_path.iterdir()):
            raise ValueError(
                "Destination is not empty. Choose a new directory or pass --replace."
            )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = tempfile.mkdtemp(prefix=".spike-results-", dir=dest_path.parent)
    stage = Path(staging_parent) / "out"
    stage.mkdir()
    try:
        used_dirs = set()
        manifest_sorts = []
        shared_note_items = []
        by_type = Counter()
        total_groups = 0
        total_plots = 0
        note_store = (
            NoteStore(Path(workspace) / "outputs/combinato_group_notes")
            if include_notes
            else None
        )

        for record in records:
            review_dir = (
                None
                if use_baseline
                else _review_sortdir(record, workspace, cancel, cache)
            )
            cat_path = (
                review_dir / "sort_cat.h5"
                if review_dir is not None
                else record["baseline"]
            )
            catalog_source = "review" if review_dir is not None else "baseline"
            windows = datasets.windows(record) if record.get("parts") else []
            groups = _read_catalog(cat_path, Path(record["datafile"]), record["sign"])
            rel_dir = _sort_rel_dir(record, used_dirs)
            abs_dir = stage / rel_dir
            abs_dir.mkdir(parents=True, exist_ok=True)

            group_entries = []
            group_counts = Counter()
            for group in groups:
                gid = group["group_id"]
                gtype = group["group_type"]
                gname = group["group_type_name"]
                is_candidate = gid > 0 and gtype in (1, 2)
                if candidates_only and not is_candidate:
                    continue
                total_groups += 1
                by_type[gname] += 1
                group_counts[gname] += 1

                times_rel = Path("events") / f"group_{gid}.txt"
                _write_event_times(abs_dir / times_rel, record, group)
                mean_rate, isi_pct, p2t = _group_metrics(
                    group["times_ms"], group["spikes_uv"], windows
                )

                plot_rel = None
                if plots and (all_plots or is_candidate):
                    plot_rel = Path("plots") / f"group_{gid}.png"
                    _render_group_plot(
                        abs_dir / plot_rel, record, group, windows, mean_rate, isi_pct
                    )
                    total_plots += 1

                entry = dict(
                    group_id=gid,
                    group_type=gtype,
                    group_type_name=gname,
                    classes=group["classes"],
                    manual_classes=group["manual_classes"],
                    event_count=int(len(group["times_ms"])),
                    event_digest=group["event_digest"],
                    mean_rate_hz=mean_rate,
                    isi_under_3ms_pct=isi_pct,
                    peak_to_trough_uv=p2t,
                    event_times_file=times_rel.as_posix(),
                    plot_file=plot_rel.as_posix() if plot_rel is not None else None,
                )

                if include_notes and review_dir is not None and note_store is not None:
                    note = note_store.load((str(review_dir), gid))
                    if note is not None:
                        saved_digest = note.get("event_digest")
                        saved_classes = note.get("classes_at_note_creation")
                        matches_events = (
                            saved_digest == group["event_digest"]
                            if saved_digest is not None
                            else (
                                saved_classes is None
                                or sorted(saved_classes) == group["classes"]
                            )
                        )
                        if matches_events:
                            entry["confidence"] = note.get("confidence", "undecided")
                            text = note["text"].strip()
                            if text:
                                if author.strip():
                                    text = f"{text}\n- {author.strip()}"
                                shared_note_items.append(
                                    dict(
                                        sort_id=record["run_key"],
                                        sign=record["sign"],
                                        group_id=gid,
                                        event_digest=group["event_digest"],
                                        text=text,
                                    )
                                )
                group_entries.append(entry)

            sort_meta = dict(
                schema=1,
                sort_id=record["run_key"],
                run_id=record["category"],
                run_name=record["run"],
                method_id=record.get("method_id"),
                subject=record["subject"],
                recording=record["session"],
                segment=record["segment"],
                channel=record["channel"],
                sign=record["sign"],
                catalog_source=catalog_source,
                sample_rate_hz=record["rate"],
                time_origin="ms_from_first_retained_sample",
                segments=[
                    dict(
                        time_start_ms=part["time_start_ms"],
                        sample_count=part["combined_stop"] - part["combined_start"],
                    )
                    for part in record["parts"]
                ],
                packet_clock_sha256=record.get("clock"),
                source=dict(
                    id=record["source_ref"]["id"],
                    name=record["source_ref"]["name"],
                    processing=record["source_ref"].get("processing"),
                    uv_per_count=record["source_ref"].get("uv_per_count"),
                    sha256=record["source_ref"].get("sha256"),
                ),
                bandpass=record.get("bandpass"),
                warning=record.get("warning") or "",
                groups=group_entries,
            )
            _write_json(abs_dir / "metadata.json", sort_meta)
            manifest_sorts.append(
                dict(
                    sort_id=record["run_key"],
                    subject=record["subject"],
                    recording=record["session"],
                    segment=record["segment"],
                    run_name=record["run"],
                    method_id=record.get("method_id"),
                    channel=record["channel"],
                    sign=record["sign"],
                    catalog_source=catalog_source,
                    group_counts=dict(sorted(group_counts.items())),
                    metadata_file=(rel_dir / "metadata.json").as_posix(),
                )
            )

        notes_written = False
        if include_notes and shared_note_items:
            _write_json(
                stage / "shared-notes.json",
                dict(schema=1, notes=shared_note_items),
            )
            notes_written = True

        manifest = dict(
            schema=1,
            generated_utc=datetime.now(timezone.utc).isoformat(),
            notes_included=notes_written,
            plots_enabled=bool(plots),
            thumbnails_included=False,
            summary=dict(
                sorts=len(manifest_sorts),
                groups=total_groups,
                plots=total_plots,
                by_type=dict(sorted(by_type.items())),
            ),
            sorts=manifest_sorts,
        )
        _write_json(stage / "manifest.json", manifest)
        (stage / "README.md").write_text(_summary_markdown(manifest), encoding="utf-8")
        _verify_stage(stage)
        _publish(stage, dest_path, replace=replace)
        return dict(
            destination=str(dest_path),
            sorts=len(manifest_sorts),
            groups=total_groups,
            plots=total_plots,
            notes=len(shared_note_items),
            by_type=dict(sorted(by_type.items())),
        )
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)
