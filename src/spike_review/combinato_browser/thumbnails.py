"""Load precomputed cluster thumbnails into the current group."""

from collections import OrderedDict
from pathlib import Path
import os
import tempfile
from .manual import thumbnail_stem
from .messages import trace_error
from .tasks import BackgroundJob
from .trace_windows import trace_view
from zipfile import BadZipFile
import numpy as np

from spike_review.extended_cluster_thumbnails import render_thumbnail, PRE_SAMPLES, POST_SAMPLES
from PyQt5.QtCore import QSize, Qt, QTimer
from PyQt5.QtGui import QPainter, QPixmap, QPen, QColor
from PyQt5.QtWidgets import QStyledItemDelegate, QStyle, QToolTip


class WideThumbnailDelegate(QStyledItemDelegate):
    """One thumbnail per row, stretched to the available viewport width."""

    def sizeHint(self, option, index):
        image = index.model().clusters[index.row()].image if index.isValid() else None
        height = 250 if image is not None and image.height() in (240, 360) else 210
        if index.isValid() and getattr(index.model().clusters[index.row()], "manual", False):
            height += 23
        return QSize(max(220, self.parent().viewport().width() - 8), height)

    def helpEvent(self, event, view, option, index):
        if index.isValid():
            cluster = index.model().clusters[index.row()]
            if getattr(cluster, "manual", False):
                tip = cluster.manual_tip
            else:
                tip = f"Combinato cluster {cluster.name} · {len(cluster.times):,} events"
                if getattr(cluster, "auto_group", None) is not None:
                    tip += f"\nAutomatic group {cluster.auto_group}"
                    if cluster.auto_group != index.model().groupId:
                        tip += f" · reassigned to group {index.model().groupId}"
                    elif cluster.auto_type is not None and cluster.auto_type != index.model().group_type:
                        tip += " · classification changed since sorting"
            QToolTip.showText(event.globalPos(), tip, view)
            return True
        return super().helpEvent(event, view, option, index)

    def paint(self, painter, option, index):
        if not index.isValid():
            return
        cluster = index.model().clusters[index.row()]
        image = cluster.image
        painter.save()
        font = painter.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() + 1)
        else:
            font.setPixelSize(font.pixelSize() + 1)
        painter.setFont(font)
        rect = option.rect.adjusted(4, 4, -4, -4)
        if getattr(cluster, "manual", False):
            painter.fillRect(option.rect, QColor("#E4F5E7"))
            painter.setPen(QColor("#19613B"))
            kind = "Manual"
        else:
            painter.fillRect(option.rect, Qt.white)
            painter.setPen(QColor("#303942"))
            kind = "Automatic"
        painter.drawText(rect, Qt.AlignTop | Qt.AlignHCenter,
                         f"{kind} · cluster {cluster.name} · {len(cluster.times):,} events")
        rect.adjust(0, max(23, painter.fontMetrics().height() + 2), 0, 0)
        if option.state & QStyle.State_Selected:
            painter.setPen(QPen(Qt.black, 2))
            painter.drawRect(option.rect.adjusted(1, 1, -1, -1))
        if not image.isNull():
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawPixmap(rect, image)
        else:
            painter.setPen(QPen(Qt.darkGray))
            painter.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap,
                             f"Cluster {index.model().clusters[index.row()].name}\nThumbnail unavailable")
        painter.restore()


def regenerate(datafile, items, paths, *, cancel):
    from spike_review.extended_cluster_thumbnails import render_group, source_for_sort
    source = source_for_sort(datafile)
    failed = []
    data = trace_view(source, cancel)
    for cid, payload in render_group(source, items, 1, cancel, return_data=True, data=data):
        if cancel.is_set():
            return ""
        if payload is None:
            failed.append(str(cid))
            continue
        path = paths[cid]
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as out:
            temporary = Path(out.name)
        try:
            np.savez_compressed(temporary, **payload)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return "No complete windows for clusters " + ", ".join(failed) if failed else ""


class ThumbnailController:
    def __init__(self, browser):
        self.browser = browser
        self.cache = OrderedDict()
        self.active = None
        self.prefetch = BackgroundJob("next-thumbnails")
        self.idle = QTimer()
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self._warm_next)
        self.job = BackgroundJob("manual-thumbnails")
        self.timer = QTimer()
        self.timer.setInterval(120)
        self.timer.timeout.connect(self.poll)
        self.invalidate()

    def invalidate(self):
        self.job.cancel()
        self.timer.stop()
        self.paths = None
        self.problem = ""
        self.idle.stop()
        self.prefetch.cancel()
        self.cache.clear()
        self._release_active()

    def _release_active(self):
        if self.active is not None:
            for cluster in self.active[2]:
                cluster.image = QPixmap()
            self.active = None

    def _signature(self, group):
        # Include the entire group because all rows share one voltage scale.
        rows = []
        for cluster in group.clusters:
            path = self.paths.get(cluster.name)
            if path is None:
                path = Path(self.browser.opened_sort) / (thumbnail_stem(cluster.name, (), False) + ".npz")
            record = self.browser.session.record
            if record.get("portable") and not cluster.manual and record["rate"] == 32000:
                sign = self.browser.backend.sorting_manager.sign
                folder = record["manifest"].parent / "thumbnails" / sign
                if not folder.is_symlink() and not folder.parent.is_symlink() and not (folder/path.name).is_symlink():
                    path=folder/path.name
            try:
                stat = path.stat()
                stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            except OSError:
                stamp = None
            rows.append((cluster.name, cluster.manual, path, stamp))
        return tuple(rows)

    def _remember(self, key, result):
        if not key or len(key) > CACHE_ROWS:
            return
        self.cache[key] = result
        while sum(map(len, self.cache)) > CACHE_ROWS:
            self.cache.popitem(last=False)

    def _warm_next(self):
        if self.prefetch.busy:
            done = self.prefetch.poll()
            if done is None:
                self.idle.start(100)
                return
            if not done.error:
                for key, result in done.value:
                    self._remember(key, result)
            return
        if self.active is None or self.job.busy:
            return
        b = self.browser
        box = b.groupComboBox
        sessions = b.backend.sessions
        local = sessions.groupsByName.get(box.itemText(box.currentIndex() + 1))
        candidate = sessions.groupsById.get(b.navigation.next_candidate_id)
        keys = []
        stored = {}
        budget = CACHE_ROWS
        for group in (local, candidate):
            if group is None or not 0 < len(group.clusters) <= budget:
                continue
            key = self._signature(group)
            if key not in self.cache and key not in keys:
                keys.append(key)
                if b.session.record.get("portable") and any(row[-1] is None for row in key):
                    stored[key] = _stored_rows(b.backend.sorting_manager,group)
                budget -= len(key)
        if keys:
            self.prefetch.submit(_prefetch, keys, stored, cancellable=True)
            self.idle.start(100)

    def prepare(self):
        b = self.browser
        sorting = b.backend.sorting_manager.sorting
        from .manual import overlays
        self.paths = {}
        if b.session.record.get("portable"):
            return
        items = []
        for cid, (_, members) in overlays(b.backend.sessions).items():
            mask = np.isin(sorting.index, members)
            ids = sorting.index[mask]
            stem = thumbnail_stem(cid, ids, True)
            path = self.paths[cid] = Path(b.opened_sort) / (stem + ".npz")
            if not path.is_file():
                manager = b.backend.sorting_manager
                times = manager.times[manager.sign][ids.astype(np.int64) - manager.start_idx]
                items.append(dict(id=int(cid), times=times, matches=sorting.matches[mask]))
        if items:
            self.job.submit(regenerate, b.session.record["datafile"], items, self.paths,
                            cancellable=True)
            self.timer.start()

    def poll(self):
        done = self.job.poll()
        if done is None:
            if not self.job.busy:
                self.timer.stop()
            return
        self.timer.stop()
        self.problem = trace_error(done.error) if done.error else done.value
        self.request()

    def bind(self, record):
        self.invalidate()

    def reset(self):
        self.invalidate()

    def close(self):
        self.invalidate()
        self.job.close()
        self.prefetch.close()

    def request(self, *_):
        browser = self.browser
        if browser.backend is None:
            return
        group = browser.current_group()
        if group is None:
            return
        if self.paths is None:
            self.prepare()
        key = self._signature(group)
        if self.active == (group, key, tuple(group.clusters)) and self.ready:
            return
        self._release_active()
        result = self.cache.pop(key, None)
        if result is None:
            result = _render_group(key)
        images, missing, invalid = result[:3]
        fallback = len(result)>3
        if (missing or invalid) and browser.session.record.get("portable"):
            images = _stored_images(_stored_rows(browser.backend.sorting_manager, group))
            result = images, [], [], True
            fallback=True
            missing,invalid=[],[]
        for cluster in group.clusters:
            image = images.get(cluster.name)
            cluster.image = QPixmap.fromImage(image) if image is not None else QPixmap()
        self.active = (group, key, tuple(group.clusters))
        self.ready = not (missing or invalid or self.job.busy)
        if self.ready:
            self._remember(key, result)
        self.prefetch.cancel()
        self.idle.start(450)
        issues = []
        if missing:
            issues.append("Missing thumbnails for clusters " + ", ".join(missing))
        if invalid:
            issues.append("Cannot display thumbnails for clusters " + ", ".join(invalid))
        if self.job.busy:
            issues.append("Generating updated thumbnails…")
        elif issues:
            issues.append(self.problem or "Restore the custom .npz files or regenerate them from the cleaned trace.")
        browser.thumbnail_status.setText(
            ". ".join(issues)
            if issues
            else "−1.5 to +1.5 ms · blue/cyan/orange assignment categories."
        )
        if fallback:
            n = group.clusters[0].spikes.shape[1]
            end = (n-1)*1000/browser.session.record["rate"]
            browser.thumbnail_status.setText(f"Stored waveforms · {n} samples · 0 to {end:g} ms from first sample")
        browser.listView.doItemsLayout()
        browser.listView.viewport().update()


# 720 x 360 RGB32 images use just under 1 MiB per row.
CACHE_ROWS = 24


def _prefetch(keys, stored=None, *, cancel):
    results = []
    for key in keys:
        if stored and key in stored:
            images = _stored_images(stored[key],cancel)
            if cancel.is_set():
                return results
            results.append((key,(images,[],[],True)))
            continue
        result = _render_group(key, cancel)
        if result is None:
            break
        if not result[1] and not result[2]:
            results.append((key, result))
    return results


def _render_group(key, cancel=None):
    """Only immutable file descriptions and QImages cross the thread boundary."""
    missing, invalid = [], []
    loaded = []
    for cid, manual, path, stamp in key:
        if cancel is not None and cancel.is_set():
            return None
        try:
            with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
                payload = {name: data[name] for name in ("shown", "shown_types", "mean", "counts")}
            shown = payload["shown"]
            width = PRE_SAMPLES + POST_SAMPLES
            if (shown.ndim != 2 or not shown.size or shown.shape[1] != width
                    or payload["shown_types"].shape != (len(shown),)
                    or payload["mean"].shape != (width,) or payload["counts"].shape != (3,)
                    or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                           for a in payload.values())
                    or np.any(payload["counts"] < 0) or not np.isin(payload["shown_types"], [0, 1, 2]).all()):
                raise ValueError("Invalid thumbnail traces")
            loaded.append((cid, manual, payload))
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
            failures = missing if isinstance(exc, FileNotFoundError) else invalid
            failures.append(str(cid))
    # Pool cluster means by the number of complete event windows, so each
    # event contributes equally to the group mean.
    weighted_means = [(payload["mean"], int(np.sum(payload["counts"])))
                      for _, manual, payload in loaded if not manual]
    total = sum(count for _, count in weighted_means)
    if total:
        group_mean = sum(mean * count for mean, count in weighted_means) / total
        limit = max(1.0, 1.7 * float(np.max(np.abs(group_mean))))
    else:
        # Overlay means can share events. Use their peak for display scaling only.
        limit = max([1.0] + [1.7 * float(np.max(np.abs(p["mean"]))) for *_, p in loaded])
    low, high = -limit, limit
    images = {}
    for cid, manual, payload in loaded:
        if cancel is not None and cancel.is_set():
            return None
        try:
            image = render_thumbnail(payload, (low, high), manual=manual)
            if image.isNull():
                raise ValueError("Empty image")
            images[cid] = image
        except (ValueError, RuntimeError, TypeError, OverflowError):
            invalid.append(str(cid))
    return images, missing, invalid


def _stored_rows(manager, group):
    """Snapshot immutable NumPy inputs only. Keep Qt models on the GUI thread."""
    sorting = manager.sorting
    return ([(c.name, c.manual, np.asarray(c.spikes), c.ids) for c in group.clusters],
            sorting.index, sorting.classes, sorting.matches)


def _stored_images(snapshot, cancel=None):
    """Use one display scale, preserving event order and assignment colors."""
    clusters, event_ids, classes, matches = snapshot
    rows = []
    limit = 1.
    for cid, manual, waves, ids in clusters:
        if cancel is not None and cancel.is_set():
            return {}
        if not len(waves):
            continue
        if manual:
            order = np.argsort(event_ids)
            types = matches[order[np.searchsorted(event_ids[order], ids)]]
        else:
            types = matches[classes == cid]
        valid = np.flatnonzero(np.isfinite(waves).all(axis=1))
        if not len(valid) or len(types) != len(waves):
            continue
        indices = valid[np.linspace(0,len(valid)-1,min(80,len(valid)),dtype=int)]
        mean = np.mean(waves,axis=0) if len(valid)==len(waves) else np.mean(waves[valid],axis=0)
        limit = max(limit, 1.7*float(np.max(np.abs(mean))))
        rows.append((cid, manual, dict(shown=waves[indices],shown_types=types[indices],
                     mean=mean, counts=[int(np.sum(types[valid]==k)) for k in (2,1,0)])))
    images = {}
    for cid, manual, payload in rows:
        if cancel is not None and cancel.is_set():
            return {}
        images[cid] = render_thumbnail(payload,(-limit,limit),time_labels=False,manual=manual)
    return images
