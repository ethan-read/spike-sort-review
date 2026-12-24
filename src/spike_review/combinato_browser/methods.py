"""Read the selected sort's provenance without loading continuous voltages."""

import csv
import json
from pathlib import Path
import numpy as np

UNKNOWN = "Not recorded"


def read(path):
    if not path or not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clock(seconds):
    minutes, ticks = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{ticks / 100:05.2f}".removesuffix(".00")


def manifest_for(record):
    base = Path(record["datafile"]).parents[2]
    run = read(base / "combinato" / "RUN.json")
    if not run:
        raise ValueError("No run metadata for this sorting")
    if run.get("channel", record["channel"]) != record["channel"]:
        raise ValueError("Channel and run metadata disagree")
    path = base.parent / "MANIFEST.json"
    if not path.is_file() or not run.get("input_manifest"):
        path = Path(run.get("input_manifest", ""))
    manifest = read(path)
    if manifest:
        if (
            manifest.get("session", record["session"]) != record["session"]
            or manifest.get("sample_rate_hz") != run.get("sample_rate_hz")
            or [
                manifest.get("source_sample_start"),
                manifest.get("source_sample_stop_exclusive"),
            ]
            != run.get("source_sample_interval")
            or (
                manifest.get("concatenated_segments")
                and run.get("concatenated_segments")
                and run["concatenated_segments"]
                != manifest.get("concatenated_segments")
            )
        ):
            raise ValueError("Run and manifest timing disagree")
    return run, manifest, path


def segment_map(run, m):
    rate = float(run["sample_rate_hz"])
    parts = run.get("concatenated_segments") or m.get("concatenated_segments")
    if not parts:
        if "source_sample_interval" in run:
            start, stop = run["source_sample_interval"]
        else:
            start, stop = [round(t * rate) for t in run["source_interval_s"]]
        parts = [dict(combined_start=0, combined_stop=stop - start, time_start_ms=0)]
    stop = last = 0
    for part in parts:
        if (
            part["combined_start"] != stop
            or part["combined_stop"] <= stop
            or part["time_start_ms"] / 1000 < last - 1e-6
        ):
            raise ValueError("Invalid segment boundaries")
        last = part["time_start_ms"] / 1000 + (part["combined_stop"] - stop) / rate
        stop = part["combined_stop"]
    return parts


def mask_rows(target):
    summary = target.get("mask_summary", target)
    rows = summary if isinstance(summary, list) else [summary]
    result = []
    for row in rows:
        if not row or "median_rms_uv" not in row:
            continue
        row = dict(row)
        if "threshold_uv" not in row and "robust_sd_uv" in row:
            # Existing blocked LRR manifests store the two ingredients separately.
            row["threshold_uv"] = row["median_rms_uv"] + 4.5 * row["robust_sd_uv"]
        result.append(row)
    return result


def boundary_gap(root, first, second, rate):
    """Read only the two packet headers at a documented segment boundary."""
    from .recording import HEADER, PACKET

    if first.get("source") != second.get("source") or not first.get("source"):
        return None
    path = root / first["source"]
    if not path.is_file() or "segment_first_timestamp_us" not in second:
        return None
    packets = np.memmap(path, mode="r", offset=HEADER, dtype=PACKET)
    stamp = second["segment_first_timestamp_us"]
    i = int(np.searchsorted(packets["time"], stamp))
    if (
        not 0 < i < len(packets)
        or packets[i]["time"] != stamp
        or not np.all(packets[i - 1 : i + 1]["rate"] == rate)
    ):
        return None
    prev = packets[i - 1]
    return stamp - int(prev["time"]) - int(prev["valid"]) * 1e6 / rate


def acquisition(root, record, metadata):
    from .recording import sources, header, reference

    lines = []
    try:
        if metadata.get("source") and str(metadata["source"]).lower().endswith(".ncs"):
            paths = [root / metadata["source"]]
        else:
            paths = sources(root, record)
        for path in paths:
            h = header(path)
            items = ["Reference " + reference(path, h)]
            if "ADBitVolts" in h:
                items.append(f"{float(h['ADBitVolts'].split()[0]) * 1e6:.6g} µV/count")
            if "InputInverted" in h:
                items.append("input inverted " + h["InputInverted"].lower())
            for side in ("Low", "High"):
                prefix = "Dsp" + side + "Cut"
                if prefix + "Frequency" in h:
                    state = h.get(prefix + "FilterEnabled", "").lower()
                    value = (
                        h[prefix + "Frequency"]
                        + " Hz "
                        + h.get(prefix + "FilterType", "")
                    )
                    items.append(
                        f"{side.lower()} cut "
                        + ("off" if state == "false" else value.strip())
                    )
            lines.append(
                items[0]
                + "\n"
                + " · ".join(items[1:3])
                + "\nHeader DSP · "
                + " · ".join(items[3:])
                if len(items) >= 5
                else " · ".join(items)
            )
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return list(dict.fromkeys(lines)) or ["Acquisition reference unavailable"]


def describe(root, record, *, cancel, provenance=None):
    """A trusted launcher may supply extra provenance for legacy recording layouts."""
    if record.get("portable"):
        ref=record["source_ref"]
        return ([("Sorting",record["run"]),("Source",ref["name"]),("Verification",record["trace_status"])],
                [("Sampling",f"{record['rate']:g} Hz · {len(record['parts'])} segment(s)"),
                 ("Processing",str(ref.get("processing",UNKNOWN))),
                 ("Exclusions","Mask verified" if record.get("mask_verified") else "Mask unavailable")],
                [record["warning"],"Sort ID "+record["run_key"],"Source ID "+ref["id"],
                 "Packet clock "+str(record.get("clock") or UNKNOWN)])
    root = Path(root)
    run, m, path = manifest_for(record)
    ch = record["channel"]
    rate = float(run["sample_rate_hz"])
    parts = segment_map(run, m)
    target = m.get("targets", {}).get(ch, {})
    rows = mask_rows(target)
    info = m.get("input_sources", {}).get(ch, {}) or read(run.get("preprocessing"))
    details = []
    timing = []
    models = []
    predictors = []
    masks = []
    stages = []
    filters = []
    cleaning = []
    logs = []
    metadata = []
    previous = None
    total = parts[-1]["combined_stop"] / rate

    for i, part in enumerate(parts):
        if cancel.is_set():
            return
        session = part.get("source_session", record["session"])
        segment = part.get("segment", "segment_000")
        start = part["time_start_ms"] / 1000
        length = (part["combined_stop"] - part["combined_start"]) / rate
        end = start + length

        tag = f"S{i + 1} · " if len(parts) > 1 else ""
        if i:
            timing.append(
                f"Retained gap · {clock(previous)}–{clock(start)} ({start - previous:.3f} s)"
            )
        if len(parts) > 1:
            timing.append(f"{tag}{session} · {clock(start)}–{clock(end)}")
            details.append(f"{tag}{session} / {segment}")
        previous = end
        coeff = []
        if provenance is not None:
            meta, log, coeff = provenance.segment(
                root, record, run, m, path, info, i, part, rows
            )
            if meta:
                metadata.append(meta)
            if log:
                logs.append(log)
        edges = m.get("blocks_samples", m.get("blocks"))
        pred = (
            m.get("fit_models", {})
            .get("block_0", {})
            .get("targets", {})
            .get(ch, {})
            .get("predictors", [])
        )
        if coeff:
            bounds = np.array(json.loads(coeff[0]["block_edges_s"]))
            bounds = bounds - bounds[0]
            pred = [r["predictor"] for r in coeff]
        elif edges and len(parts) == 1 and m.get("method") != "adaptive":
            bounds = np.array(edges) / rate
            if m.get("method") in ("blocked", "quiet"):
                pred = [c for c in m["channel_order"] if c != ch]
        else:
            continue
        if (
            not np.isclose(bounds[-1], length, rtol=0, atol=1 / rate)
            or bounds[0] != 0
            or np.any(np.diff(bounds) <= 0)
        ):
            continue
        if pred:
            predictors.append(pred)
            details.append(tag + "Predictors · " + ", ".join(pred))
        equal = np.ptp(np.diff(bounds)) <= 1.01 / rate
        pairs = [
            f"{clock(start + a)}–{clock(start + b)}" for a, b in zip(bounds, bounds[1:])
        ]
        intervals = "\n".join(
            "   ·   ".join(pairs[j : j + 2]) for j in range(0, len(pairs), 2)
        )
        models.append(
            f"{tag}{len(bounds) - 1} {'equal ' if equal else ''}blocks\n{intervals}"
        )
    if metadata:
        info = metadata[0]
    count = len(parts)
    timing.insert(
        0,
        f"{rate / 1000:g} kHz · {clock(total)} retained"
        + (f" · {clock(end)} elapsed" if count > 1 else "")
        + " (mm:ss)",
    )
    if count > 1:
        multiple = len(
            {x.get("source_session", record["session"]) for x in parts}
        ) > 1 or all(x.get("segment", "").startswith("run_") for x in parts)
        timing.insert(
            1,
            f"{count} separate recordings combined"
            if multiple
            else f"{count} segments combined",
        )
    else:
        timing.append("1 segment")
    if m.get("acquisition_gap_seconds") is not None:
        timing.append(f"Acquisition gap · {m['acquisition_gap_seconds']:.3f} s")
    elif len(metadata) == count:
        for x, y in zip(metadata, metadata[1:]):
            gap = boundary_gap(root, x, y, rate)
            if gap is not None:
                timing.append(
                    f"Packet discontinuity · {gap:g} µs"
                    if abs(gap) < 1000
                    else f"Packet discontinuity · {gap / 1e6:.4f} s"
                )
    valid = None
    if len(rows) == count and all("valid_samples" in row for row in rows):
        valid = sum(row["valid_samples"] for row in rows)
    elif run.get("mask") and path.is_file():
        from spike_review.mask_io import load_mask

        try:
            mask = load_mask(path.parent / run["mask"])
            if len(mask) == parts[-1]["combined_stop"]:
                valid = 0
                for j in range(0, len(mask), 4000000):
                    if cancel.is_set():
                        return
                    valid += np.count_nonzero(mask[j : j + 4000000])
        except (OSError, ValueError, KeyError):
            pass
    timing.append(
        f"Valid after masking · {clock(valid / rate)} ({100 * valid / rate / total:.2f}%)"
        if valid is not None
        else "Valid duration · " + UNKNOWN
    )
    timing.extend(acquisition(root, record, info))
    use_spectral = bool(info)
    if provenance is not None:
        use_spectral = provenance.processing(
            record, m, info, metadata, timing, filters, cleaning, logs, details
        )
    if use_spectral:
        processing = info.get("processing", [])
        if processing:
            filters.append(
                "600–6000 Hz · sixth-order Butterworth, zero-phase"
                if processing[0].startswith(
                    "order-6 600-6000 Hz Butterworth sosfiltfilt"
                )
                else processing[0]
            )
            details.append(processing[0])
        elif "sixth-order" in m.get("method", ""):
            filters.append("Sixth-order bandpass")
        spec = info.get("spectral", {})
        for key, name in [("60_hz_targets", "60 Hz"), ("1_khz_targets", "1 kHz")]:
            f = spec.get(key)
            if f:
                cleaning.append(f"{name} harmonics · {min(f)}–{max(f)} Hz")
        if spec:
            details.append(
                f"{spec.get('algorithm', 'Spectral caps')} · {spec.get('window_s')} s windows, {spec.get('hop_s')} s hop, {spec.get('minimum_prominence_db')} dB screen."
            )
        if m.get("low_comb") or "low-comb" in m.get("method", ""):
            cleaning.append("Additional 55.56 Hz family screened within 600–2000 Hz.")
        if info.get("rail_handling"):
            details.append(info["rail_handling"])
    if m.get("reference"):
        stages.append(("Referencing", m["reference"]))
    elif models:
        desc = (
            f"Prediction from {len(predictors[0])} other wires subtracted."
            if predictors and all(x == predictors[0] for x in predictors)
            else "Prediction from other wires subtracted."
        )
        if m.get("method") == "quiet":
            desc += " High-RMS training intervals excluded."
        stages.append(("Blocked linear regression", "\n".join([desc, *models])))
        if predictors:
            details.append(
                f"Held-out fits · exclude the predicted block and {m.get('buffer_seconds', 60)} s on either side. Training every {1000 * m.get('training_stride_samples', 32) / rate:g} ms. Blend ±{m.get('blend_seconds_each_side', 5)} s at joins."
            )
    elif m.get("method") == "adaptive":
        stages.append(
            (
                "Adaptive linear regression",
                "Prediction updated across time using the other wires.",
            )
        )
        details.append("Five-sample predictor windows · adaptation rate 0.0001.")
    elif rows:
        stages.append(("Linear regression", "Block boundaries · " + UNKNOWN))
    if m.get("invalid_intervals"):
        details.append(str(m["invalid_intervals"]))
    if m.get("settings"):
        details.append(m["settings"])
    if rows:
        for i, row in enumerate(rows):
            tag = f"S{i + 1} · " if len(rows) > 1 else ""
            threshold = row.get("threshold_uv")
            label = f"{threshold:.3f} µV" if threshold is not None else UNKNOWN
            masks.append(
                f"{tag}Threshold {label} · median {row['median_rms_uv']:.3f} µV"
            )
            if "rms_intervals" in row:
                details.append(
                    f"{tag}{row['rms_intervals']} elevated intervals · {row.get('filled_gaps', UNKNOWN)} gaps filled · robust SD {row['robust_sd_uv']:.4f} µV"
                )
        masks.append("Median + 4.5 robust SD · 100 ms windows every 10 ms.")
        details.append(
            "Robust SD = 1.4826 × MAD. Require ≥80% valid samples and 10 consecutive elevated windows. Fill gaps ≤20 ms."
        )
        stages.append(("Residual RMS mask", "\n".join(masks)))
    elif run.get("mask"):
        stages.append(
            (
                "Exclusions",
                str(
                    m.get("invalid_intervals") or m.get("mask") or "Saved validity mask"
                )[:350],
            )
        )
    filt = run.get("software_filter")
    if isinstance(filt, dict):
        stages.append(
            (
                "Filter before detection",
                f"{filt['lowpass_hz']} Hz low-pass · {filt['taps']} taps · {filt['method']}. Mask margin {filt['mask_margin_samples']} samples.",
            )
        )
    stages.append(("Spike detection", str(run.get("threshold", UNKNOWN))))
    for i, log in enumerate(logs):
        if not log.is_file():
            continue
        with log.open(encoding="utf-8") as stream:
            actual = set()
            for row in csv.DictReader(stream):
                if cancel.is_set():
                    return
                if row.get("status", "selected") == "selected":
                    value = row.get("nominal_hz", row.get("target_hz"))
                    if value:
                        actual.add(float(value))
            if actual:
                details.append(
                    f"S{i + 1} · {len(actual)} targets selected in at least one window ({min(actual):g}–{max(actual):g} Hz). Full bands in {log}."
                )
    if m.get("warning"):
        details.append(str(m["warning"]))
    if m.get("replacement_input_note"):
        details.append(m["replacement_input_note"])
    details.append(
        "Run metadata · " + str(Path(record["datafile"]).parents[1] / "RUN.json")
    )
    if path.is_file():
        details.append("Manifest · " + str(path))
    return (
        [
            ("Recording", "\n".join(timing)),
            ("Software filtering", "\n".join(filters) or UNKNOWN),
            ("Spectral interpolation", "\n".join(cleaning) or UNKNOWN),
        ],
        stages,
        details,
    )
