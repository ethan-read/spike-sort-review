"""Reset review labels and confidence without changing events or group membership."""

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import tables


def reset_labels(root):
    """Map current groups to automatic artifacts by cluster identity, not reused IDs."""
    if "groups_orig" not in root or "types_orig" not in root:
        raise ValueError(
            "Missing automatic group or type table. Cannot identify automatic artifacts."
        )
    original = dict(root.groups_orig[:])
    types = dict(root.types_orig[:])
    members = defaultdict(list)
    for cid, gid in root.groups[:]:
        if cid not in original or original[cid] not in types:
            raise ValueError(f"Missing automatic classification for cluster {cid}")
        members[int(gid)].append(types[original[cid]] == -1)
    labels = {-1: -1, 0: 0}
    for gid, artifacts in members.items():
        labels.setdefault(gid, -1 if all(artifacts) else 1)
    nodes = [root.types]
    if "curation" in root and "group_types" in root.curation:
        nodes.append(root.curation.group_types)
    for node in nodes:
        for gid in node[:, 0]:
            labels.setdefault(int(gid), 1)
    return labels, nodes


def signature(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def reset_reviews(records, store, project_root, live):
    """Stage and validate the batch before publishing. Retain private recovery copies."""
    root = Path(project_root).resolve()
    backups = root / "outputs" / "curation_backups"
    backups.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="reset-", dir=backups))
    changes = []
    plans = {}
    modified = []
    closed = {}

    def stage(path, sig, live_sorting=None):
        relative = path.relative_to(root)
        saved = backup / "before" / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        if live_sorting is None:
            shutil.copy2(path, saved)
        else:
            live_sorting.snapshot(saved)
        temp = backup / f"pending-{len(changes)}"
        shutil.copy2(saved, temp)
        changes.append((path, sig, saved, temp))
        return temp

    try:
        for record in records:
            directory = record["sortdir"]
            if directory in plans:
                continue
            path = (Path(directory) / "sort_cat.h5").resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(
                    "Review outside the local project or reviewer workspace"
                )
            session = live.get(directory)
            if session is not None:
                sorting = session.sorting_manager.sorting
                if session.dirty or sorting.h5fid.mode == "r":
                    raise ValueError(
                        "Save pending edits and check write access before resetting."
                    )
                sorting.h5fid.flush()
                labels, nodes = reset_labels(sorting.h5fid.root)
                sig = signature(path)
                arrays = [(n._v_pathname, n[:]) for n in nodes]
            else:
                with tables.open_file(path, "r") as source:
                    sig = signature(path)
                    labels, nodes = reset_labels(source.root)
                    arrays = [(n._v_pathname, n[:]) for n in nodes]
            plans[directory] = labels
            updates = {}
            for key, values in arrays:
                new = values.copy()
                new[:, 1] = [labels[int(gid)] for gid in values[:, 0]]
                if not np.array_equal(values, new):
                    updates[key] = new
            if updates:
                temp = stage(path, sig, sorting if session is not None else None)
                with tables.open_file(temp, "r+") as output:
                    for key, values in updates.items():
                        node = output.get_node(key)
                        node[:] = values
                        if not np.array_equal(node[:], values):
                            raise ValueError("Failed to verify reset labels")
                if session is not None:
                    modified.append((path, sorting))
            for gid in labels:
                key = directory, gid
                note = store.path(key).resolve()
                if not note.exists():
                    continue
                sig = signature(note)
                payload = store.load(key)
                if payload.get("confidence") != "low":
                    temp = stage(note, sig)
                    temp.write_text(
                        json.dumps(
                            dict(payload, confidence="low"),
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

        for path, sig, saved, temp in changes:
            if signature(path) != sig:
                raise RuntimeError(
                    f"Review changed during reset. Retry after closing other viewers. {path}"
                )
            with temp.open("r+b") as stream:
                os.fsync(stream.fileno())
        published = []
        try:
            for path, sorting in modified:
                sorting.h5fid.close()
                closed[path] = sorting
            for path, sig, saved, temp in changes:
                if path not in closed and signature(path) != sig:
                    raise RuntimeError(f"Review changed during reset. {path}")
                os.replace(temp, path)
                published.append((path, saved))
            for path, sorting in closed.items():
                sorting.h5fid = tables.open_file(path, "r+")
        except Exception:
            for sorting in closed.values():
                if sorting.h5fid.isopen:
                    sorting.h5fid.close()
            for path, saved in reversed(published):
                restore = backup / "restore"
                shutil.copy2(saved, restore)
                os.replace(restore, path)
            raise
        finally:
            for path, sorting in closed.items():
                if not sorting.h5fid.isopen:
                    sorting.h5fid = tables.open_file(path, "r+")
    except Exception as exc:
        raise RuntimeError(f"{exc}\nRecovery folder: {backup}") from exc
    finally:
        for _, _, _, temp in changes:
            temp.unlink(missing_ok=True)

    for directory, session in live.items():
        if directory not in plans:
            continue
        labels = plans[directory]
        for table in (session.type_table, session.sorting_manager.sorting.types):
            for row in table:
                row[1] = labels.get(int(row[0]), 1)
        for gid, group in session.groupsById.items():
            group.group_type = labels.get(gid, 1)
    if not changes:
        backup.rmdir()
        return None
    return backup
