"""Human overlays reference detection IDs. Native Combinato classes stay disjoint."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import SimpleNamespace
import hashlib
import json

import numpy as np


def event_digest(ids):
    return hashlib.sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()


def union(clusters):
    return (
        np.unique(np.concatenate([c.ids for c in clusters]))
        if clusters
        else np.empty(0, np.int64)
    )


def group_digest(sessions, clusters, *, original=False):
    if original:
        sorting = sessions.sorting_manager.sorting
        return event_digest(sorting.index[np.isin(sessions.manual.original, clusters)])
    wanted = set(clusters)
    return event_digest(
        union(
            [
                c
                for g in sessions.groupsById.values()
                for c in g.clusters
                if c.name in wanted
            ]
        )
    )


def thumbnail_stem(cid, ids, changed):
    suffix = "_" + event_digest(ids) if changed else ""
    return f"class_{int(cid):03d}_minus1_5_plus1_5ms{suffix}"


def record_edit(action, **details):
    return dict(
        action=action,
        actor="human",
        utc=datetime.now(timezone.utc).isoformat(),
        **details,
    )


def overlays(sessions):
    return {
        int(c.name): (int(gid), c.ids)
        for gid, g in sessions.groupsById.items()
        for c in g.clusters
        if c.manual
    }


def read_overlays(rows):
    return {
        int(cid): (int(gid), rows[rows[:, 0] == cid, 2])
        for cid, gid in np.unique(rows[:, :2], axis=0)
    }


def group_members(index, classes, assignments, extra):
    """Common disk reader for candidate summaries and cross-channel comparisons."""
    for gid in sorted(set(assignments[:, 1]) | {owner for owner, _ in extra.values()}):
        native = assignments[assignments[:, 1] == gid, 0]
        mask = np.isin(classes, native)
        additions = [ids for owner, ids in extra.values() if owner == gid]
        ids = np.unique(np.concatenate([index[mask], *additions]))
        if len(ids):
            yield int(gid), len(np.unique(classes[mask])) + len(additions), ids


def rebuild(group):
    # Native plots remain unchanged. Only events outside their union add a trace.
    native = [c for c in group.clusters if not c.manual]
    manual = [c for c in group.clusters if c.manual]
    shown = native.copy()
    if manual:
        ids = np.concatenate([c.ids for c in manual])
        unique, first = np.unique(ids, return_index=True)
        take = first[~np.isin(unique, union(native))]
        if len(take):
            waves = np.concatenate([c.spikes for c in manual])[take]
            times = np.concatenate([c.times for c in manual])[take]
            shown.append(
                SimpleNamespace(spikes=waves, times=times, meanspike=waves.mean(0))
            )
    group.plot_clusters = shown
    full = group.clusters
    try:
        group.clusters = shown
        group.update()
    finally:
        group.clusters = full


def make_cluster(manager, cid, ids, manual):
    from combinato.guisort.cluster import Cluster

    ix = ids.astype(np.int64) - manager.start_idx
    if (
        not len(ix)
        or np.any(ix < 0)
        or np.any(ix >= manager.stop_idx - manager.start_idx)
    ):
        raise ValueError("Invalid event IDs for this recording")
    order = np.argsort(manager.times[manager.sign][ix], kind="stable")
    ix = ix[order]
    cluster = Cluster(
        int(cid), "", manager.spikes[manager.sign][ix], manager.times[manager.sign][ix]
    )
    cluster.ids = ids[order]
    cluster.manual = manual
    if manual:
        sources = np.unique(
            manager.sorting.classes[np.isin(manager.sorting.index, ids)]
        )
        cluster.manual_tip = (
            f"Human selection · {len(ids):,} events\n"
            "Combinato clusters " + ", ".join(map(str, sources))
        )
    return cluster


@dataclass(frozen=True)
class ManualState:
    original: np.ndarray
    source: dict
    manual: frozenset
    history: tuple

    def next_id(self, sessions):
        used = [0, *sessions.group_table[:, 0], *self.manual]
        used.extend(entry["created"] for entry in self.history if "created" in entry)
        root = sessions.sorting_manager.sorting.h5fid.root
        for name in ("groups_orig", "artifacts", "artifacts_prematch"):
            if name in root:
                used.extend(root._f_get_child(name)[:, 0])
        return int(max(used)) + 1

    def stage(self, file, sorting, sessions):
        root = file.root
        if not np.array_equal(root.index[:], sorting.index) or not np.array_equal(
            root.matches[:], sorting.matches
        ):
            raise ValueError("Detection IDs or assignment categories changed on disk")
        if "curation" in root:
            node = root.curation
            if not np.array_equal(node.original_classes[:], self.original):
                raise ValueError("Original assignments changed on disk")
            if node._v_attrs.version == 1:
                # Upgrade the previous exclusive split format only on an explicit save.
                root.classes[:] = self.original
            for key in ("manual_clusters", "edit_history", "members", "group_types"):
                if key in node:
                    file.remove_node(node, key)
        else:
            node = file.create_group("/", "curation")
            file.create_array(node, "original_classes", self.original)
            file.create_array(
                node,
                "source",
                np.frombuffer(json.dumps(self.source).encode(), dtype=np.uint8),
            )
        if not np.array_equal(root.classes[:], self.original):
            raise ValueError("Automatic assignments changed on disk")
        node._v_attrs.version = 2
        node._v_attrs.members_columns = "human_cluster_id,group_id,detection_id"
        extra = overlays(sessions)
        if set(extra) != self.manual or self.manual.intersection(root.groups[:, 0]):
            raise ValueError("Inconsistent manual cluster IDs")
        rows = [
            np.column_stack((np.full(len(ids), cid), np.full(len(ids), gid), ids))
            for cid, (gid, ids) in extra.items()
        ]
        members = (
            np.vstack(rows).astype(np.int64) if rows else np.empty((0, 3), np.int64)
        )
        file.create_array(node, "members", members)
        file.create_array(
            node, "manual_clusters", np.asarray(sorted(extra), dtype=np.int64)
        )
        file.create_array(node, "group_types", sessions.type_table.copy())
        file.create_array(
            node,
            "edit_history",
            np.frombuffer(json.dumps(self.history).encode(), dtype=np.uint8),
        )
        if not np.array_equal(node.members[:], members):
            raise ValueError("Could not verify manual memberships")

    def save(self, sessions):
        from functools import partial

        sorting = sessions.sorting_manager.sorting
        for gid, group in sessions.groupsById.items():
            sessions.type_table[sessions.type_table[:, 0] == gid, 1] = group.group_type
            for c in group.clusters:
                if not c.manual:
                    sessions.group_table[sessions.group_table[:, 0] == c.name, 1] = gid
        # Keep overlay-only groups out of native Combinato tables.
        native = set(sessions.group_table[:, 1])
        types = sessions.type_table[
            np.isin(sessions.type_table[:, 0], list(native | set(sorting.types[:, 0])))
        ]
        if dict(types) == dict(sorting.types):
            types = sorting.types.copy()
        sorting.save_groups_and_types(
            sessions.group_table.copy(),
            types,
            stage=partial(self.stage, sessions=sessions),
        )


def initialize(backend, record):
    from combinato.guisort.group_list_model import GroupListModel

    sessions = backend.sessions
    manager = backend.sorting_manager
    sorting = manager.sorting
    root = sorting.h5fid.root
    source = {
        key: record[key]
        for key in ("subject", "session", "run", "segment", "channel", "polarity")
    }
    source["event_digest"] = event_digest(sorting.index)
    original = sorting.classes.copy()
    extra, history = {}, ()
    legacy = False
    if "curation" in root:
        node = root.curation
        original = node.original_classes[:]
        source = json.loads(node.source[:].tobytes())
        history = tuple(json.loads(node.edit_history[:].tobytes()))
        if (
            source["event_digest"] != event_digest(sorting.index)
            or original.shape != sorting.classes.shape
        ):
            raise ValueError("Manual edits belong to different detections")
        manual = set(map(int, node.manual_clusters[:]))
        if node._v_attrs.version == 1:
            legacy = True
            extra = {
                int(cid): (int(gid), sorting.index[sorting.classes == cid])
                for cid, gid in sorting.groups
                if cid in manual
            }
            sessions.group_table = sorting.groups[
                ~np.isin(sorting.groups[:, 0], list(manual))
            ]
            sorting.classes = original.copy()
        elif node._v_attrs.version == 2:
            rows = node.members[:]
            extra = read_overlays(rows)
            if not np.array_equal(original, sorting.classes) or len(
                set(rows[:, 0])
            ) != len(np.unique(rows[:, :2], axis=0)):
                raise ValueError("Inconsistent overlay assignments")
            for gid, typ in node.group_types[:]:
                if gid not in sessions.type_table[:, 0]:
                    sessions.type_table = np.vstack((sessions.type_table, [gid, typ]))
        else:
            raise ValueError("Unsupported manual curation format")
        if set(extra) != manual or manual.intersection(sessions.group_table[:, 0]):
            raise ValueError("Invalid manual cluster IDs")
    sessions.manual = ManualState(original, source, frozenset(extra), history)
    auto_groups = dict(root.groups_orig[:]) if "groups_orig" in root else {}
    auto_types = dict(root.types_orig[:]) if "types_orig" in root else {}
    for group in sessions.groupsById.values():
        if legacy:
            group.clusters = [
                make_cluster(manager, c.name, sorting.index[original == c.name], False)
                for c in group.clusters
                if c.name not in extra
            ]
        else:
            for c in group.clusters:
                c.manual = False
                c.ids = sorting.index[original == c.name]
        for c in group.clusters:
            c.auto_group = auto_groups.get(c.name)
            c.auto_type = auto_types.get(c.auto_group)
        group.plot_clusters = group.clusters.copy()
    types = dict(sessions.type_table)
    for cid, (gid, ids) in extra.items():
        if len(np.unique(ids)) != len(ids) or not np.isin(ids, sorting.index).all():
            raise ValueError("Invalid manual detection IDs")
        if gid not in sessions.groupsById:
            sessions.groupsById[gid] = GroupListModel(
                str(gid), gid, [], int(types[gid])
            )
        sessions.groupsById[gid].clusters.append(make_cluster(manager, cid, ids, True))
    for group in sessions.groupsById.values():
        if legacy or any(c.manual for c in group.clusters):
            rebuild(group)
    sessions.updateGroupsByName()


@dataclass(frozen=True)
class Edit:
    group: object
    target: int
    ids: np.ndarray
    state: ManualState
    summary: str


def propose(sessions, group, event_ids, action, target=None):
    sorting = sessions.sorting_manager.sorting
    state = sessions.manual
    if not sorting.h5fid.isopen or sorting.h5fid.mode == "r":
        raise ValueError("Open a writable sorting before editing events.")
    ids = np.asarray(event_ids, dtype=np.int64)
    if (
        ids.ndim != 1
        or not len(ids)
        or len(ids) != len(np.unique(ids))
        or (action != "remove" and not np.isin(ids, union(group.clusters)).all())
    ):
        raise ValueError(
            "Select distinct events in the current group using the right PCA plot."
        )
    manual = {int(c.name): c.ids for c in group.clusters if c.manual}
    metadata = {}
    if action == "create":
        target = state.next_id(sessions)
        metadata["created"] = target
    elif action == "remove" and target is None:
        eligible = [
            cid for cid, members in manual.items() if np.isin(ids, members).all()
        ]
        if len(eligible) == 1:
            target = eligible[0]
    if action != "create" and target not in manual:
        raise ValueError("Choose one manual cluster in this group.")
    previous = manual.get(target, np.empty(0, np.int64))
    if action == "remove":
        updated = np.setdiff1d(previous, ids)
        if len(updated) == len(previous):
            raise ValueError("No selected events belong to this manual cluster.")
        verb = "Remove from"
    elif action in ("add", "create"):
        updated = np.union1d(previous, ids)
        verb = "Create" if action == "create" else "Add to"
    else:
        raise ValueError("Unknown action")
    delta = np.setxor1d(previous, updated)
    if not len(delta):
        raise ValueError("All selected events already belong to this cluster.")
    current = set(state.manual)
    if len(updated):
        current.add(target)
    else:
        current.remove(target)
    entry = record_edit(
        action,
        group=int(group.groupId),
        target=int(target),
        event_ids=delta.tolist(),
        **metadata,
    )
    state = replace(state, manual=frozenset(current), history=state.history + (entry,))
    summary = (
        f"{verb} manual cluster {target}?\n"
        f"Group {group.name} · {len(delta):,} events affected · {len(previous):,} → {len(updated):,}\n"
        "Combinato assignments and other manual clusters stay unchanged."
    )
    if action == "remove" and len(ids) > len(delta):
        summary += f"\nSelected points outside this cluster will be ignored ({len(ids) - len(delta):,})."
    if not len(updated):
        summary += "\nThis removes the empty manual cluster."
    return Edit(group, target, updated, state, summary)


def apply_edit(sessions, edit):
    group = edit.group
    group.beginResetModel()
    try:
        clusters = [c for c in group.clusters if c.name != edit.target]
        if len(edit.ids):
            pos = next(
                (i for i, c in enumerate(group.clusters) if c.name == edit.target),
                len(clusters),
            )
            clusters.insert(
                pos, make_cluster(sessions.sorting_manager, edit.target, edit.ids, True)
            )
        unchanged = np.array_equal(union(group.clusters), union(clusters))
        group.clusters = clusters
        sessions.manual = edit.state
        if not unchanged:
            rebuild(group)
    finally:
        group.endResetModel()
