"""Read-only discovery of existing Combinato review sortings."""

import re


def discover_sortings(project_root):
    """Find saved review folders next to their extracted channel data."""
    records = []
    for category in ("sorting_comparison", "sorting_baselines"):
        base = project_root / "outputs" / category
        if not base.is_dir():
            continue
        for catfile in base.glob("subject_*/20*/**/sort_*_review/sort_cat.h5"):
            relative = catfile.relative_to(base)
            if len(relative.parts) < 5 or not re.fullmatch(
                r"20\d\d-\d\d-\d\d[a-z]?", relative.parts[1]
            ):
                continue
            subject, session = relative.parts[:2]
            sortdir = catfile.parent
            if sortdir.name == "sort_pos_review":
                polarity = "Positive"
            elif sortdir.name == "sort_neg_review":
                polarity = "Negative"
            else:
                continue
            channel_dir = sortdir.parent
            channel = channel_dir.name
            expected = channel_dir / f"data_{channel}.h5"
            if not expected.is_file():
                files = list(channel_dir.glob("data_*.h5"))
                if len(files) != 1:
                    continue
                expected = files[0]
            run_parts = [
                part for part in relative.parts[2:-2] if part not in (channel, "combinato")
            ]
            if run_parts[:1] == ["blocked"]:
                run_parts[:1] = ["Blocked LR"]
            elif run_parts[:1] == ["spectral"]:
                run_parts[:1] = ["Spectral interpolation"]
            segment_part = next(
                (part for part in run_parts if re.fullmatch(r"segment_(?:\d+|combined)", part)),
                None,
            )
            segment = (
                "Full recording"
                if segment_part in (None, "segment_combined")
                else f'Segment {segment_part.split("_")[1]}'
            )
            version = " / ".join(part for part in run_parts if part != segment_part) or "Review"
            run_label = f"{version} / {segment}"
            records.append(
                dict(
                    subject=subject,
                    session=session,
                    channel=channel,
                    polarity=polarity,
                    run=run_label,
                    segment=segment,
                    version=(category, version),
                    category=category,
                    run_key=str(channel_dir),
                    datafile=str(expected),
                    sortdir=str(sortdir),
                )
            )
    return records


class SortingCatalog:
    """Saved-review inventory and a stat-validated cache of group summaries."""

    def __init__(self, project_root, records=None):
        self.project_root = project_root
        self.records = discover_sortings(project_root) if records is None else list(records)
        self._summaries = {}

    def refresh(self):
        self._summaries.clear()
        self.records = discover_sortings(self.project_root)

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def groups_for(self, record):
        from pathlib import Path
        import numpy as np
        import tables

        path = Path(record["sortdir"]) / "sort_cat.h5"
        signature = self._signature(path)
        cached = self._summaries.get(str(path))
        if cached is not None and cached[0] == signature:
            return cached[1]
        with tables.open_file(str(path), "r") as source:
            assignments = source.root.groups[:]
            types = dict(source.root.types[:])
            from .manual import group_members, read_overlays
            extra = {}
            if "curation" in source.root and "members" in source.root.curation:
                extra = read_overlays(source.root.curation.members[:])
                types = {**dict(source.root.curation.group_types[:]), **types}
            groups = [(int(gid), int(types[gid]), count, len(ids))
                      for gid, count, ids in group_members(source.root.index[:] if "index" in source.root else np.arange(len(source.root.classes)), source.root.classes[:], assignments, extra)]
        groups = tuple(groups)
        if signature == self._signature(path):
            self._summaries[str(path)] = (signature, groups)
        return groups
