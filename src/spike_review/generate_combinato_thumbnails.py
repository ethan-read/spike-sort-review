#!/usr/bin/env python3
"""Backfill event-aligned 3 ms cluster images without modifying sorting files.

Use --all for discovered review sortings or --datafile for one channel. Existing
images are left untouched by default; failures are reported and processing moves
on to the next channel. Images are written atomically beside each review sort.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path
from threading import Event

import h5py
import numpy as np

from spike_review.combinato_browser.runtime import prepare_environment
from spike_review.combinato_browser.manual import thumbnail_stem, read_overlays


def generate(datafile, sortdirs, *, replace=False):
    from spike_review.extended_cluster_thumbnails import render_group, render_thumbnail, source_for_sort

    datafile = Path(datafile)
    source = source_for_sort(datafile)
    results = []
    with h5py.File(datafile, "r") as data:
        for sortdir in map(Path, sortdirs):
            catalog = sortdir / "sort_cat.h5"
            if not catalog.is_file():
                continue
            before = catalog.stat()
            with h5py.File(catalog, "r") as sorting:
                classes = sorting["classes"][:]
                indices = sorting["index"][:].astype(np.int64)
                matches = sorting["matches"][:]
                original = sorting["curation/original_classes"][:] if "curation" in sorting else classes
                manual = set(sorting["curation/manual_clusters"][:]) if "curation" in sorting else set()
                extra = read_overlays(sorting["curation/members"][:]) if "curation/members" in sorting else {}
                if manual and not extra:
                    extra = {cid: (None, indices[classes == cid]) for cid in manual}
                classes = original
                sign = sorting.attrs["sign"]
                sign = sign.decode() if isinstance(sign, bytes) else str(sign)
            if (
                sign not in ("pos", "neg")
                or len(indices) != len(classes)
                or len(matches) != len(classes)
            ):
                raise ValueError(f"Invalid class or polarity arrays in {catalog}")
            times = data[sign]["times"][:]
            if (
                np.any(indices < 0)
                or np.any(indices >= len(times))
                or len(np.unique(indices)) != len(indices)
            ):
                raise ValueError(f"Invalid event index mapping in {catalog}")
            times = times[indices]
            ids = np.unique(classes)
            items = []
            paths = {}
            for cid in [*ids, *extra]:
                selected = np.isin(indices, extra[cid][1]) if cid in extra else classes == cid
                stem = thumbnail_stem(cid, indices[selected], cid in extra)
                paths[cid] = path = sortdir / (stem + ".png")
                payload_path = path.with_suffix(".npz")
                if path.exists() and payload_path.exists() and not replace:
                    continue
                items.append(dict(id=int(cid), times=times[selected], matches=matches[selected]))
            if not items:
                continue
            # Match the existing display's global scale without loading all
            # waveforms at once. Indices are sorted to satisfy HDF5 indexing.
            mean_min = mean_max = 0.0
            spikes = data[sign]["spikes"]
            for cid in ids:
                idx = np.sort(indices[classes == cid])
                if len(idx):
                    total = np.zeros(spikes.shape[1], dtype=float)
                    for start in range(0, len(idx), 4096):
                        total += spikes[idx[start : start + 4096]].sum(axis=0, dtype=float)
                    mean = total / len(idx)
                    mean_min = min(mean_min, float(np.min(mean)))
                    mean_max = max(mean_max, float(np.max(mean)))
            ylim = (min(-1.0, 1.5 * mean_min), max(1.0, 1.5 * mean_max))
            rendered = render_group(source, items, ylim, Event(), return_data=True)
            after = catalog.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise RuntimeError(f"Sorting changed while generating thumbnails: {catalog}")
            for cid, payload in rendered:
                if payload is None:
                    results.append((str(sortdir), cid, "no complete window"))
                    continue
                path = paths[cid]
                payload_path = path.with_suffix(".npz")
                fd, payload_tmp = tempfile.mkstemp(prefix=".thumbnail-", suffix=".npz", dir=sortdir)
                os.close(fd)
                try:
                    np.savez_compressed(payload_tmp, **payload)
                    os.replace(payload_tmp, payload_path)
                finally:
                    if os.path.exists(payload_tmp):
                        os.unlink(payload_tmp)
                image = render_thumbnail(payload, ylim, manual=cid in manual)
                fd, temporary = tempfile.mkstemp(prefix=".thumbnail-", suffix=".png", dir=sortdir)
                os.close(fd)
                try:
                    if not image.save(temporary, "PNG"):
                        raise OSError(f"Could not write {path}")
                    os.replace(temporary, path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                results.append((str(sortdir), cid, "written"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--datafile", type=Path)
    parser.add_argument("--replace", action="store_true", help="regenerate existing 3 ms images")
    args = parser.parse_args()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    prepare_environment()
    from PyQt5.QtWidgets import QApplication
    from spike_review.combinato_browser.catalog import discover_sortings
    from spike_review.combinato_browser.runtime import PROJECT_ROOT

    _app = QApplication.instance() or QApplication([])
    if args.all:
        records = discover_sortings(PROJECT_ROOT)
        batches = {}
        for record in records:
            batches.setdefault(record["datafile"], set()).add(record["sortdir"])
    else:
        path = args.datafile.resolve()
        batches = {str(path): {str(path.parent / f"sort_{sign}_review") for sign in ("pos", "neg")}}
    failures = []
    count = 0
    for number, (datafile, sortdirs) in enumerate(sorted(batches.items()), 1):
        try:
            results = generate(datafile, sorted(sortdirs), replace=args.replace)
            count += sum(row[2] == "written" for row in results)
            print(
                f"[{number}/{len(batches)}] {datafile}: {len(results)} images processed", flush=True
            )
            failures.extend(row for row in results if row[2] != "written")
        except Exception as exc:
            failures.append((datafile, None, str(exc)))
            print(f"FAILED {datafile}: {exc}", file=sys.stderr, flush=True)
    print(f"Created {count} images; {len(failures)} unavailable.", flush=True)
    for item in failures:
        print("UNAVAILABLE", *item, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
