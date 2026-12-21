"""Own one run's backends and derive active identity from a single selection."""

from dataclasses import dataclass, field
import math


def close_backend(backend):
    """Release HDF5 handles explicitly instead of depending on cyclic GC."""
    manager = getattr(backend, "sorting_manager", None)
    sorting = getattr(manager, "sorting", None)
    for handle in (getattr(sorting, "h5fid", None), getattr(manager, "h5datafile", None)):
        if handle is not None and handle.isopen:
            handle.close()


@dataclass
class LoadedRun:
    entries: dict = field(default_factory=dict)
    active: str | None = None
    locks: list = field(default_factory=list)

    @classmethod
    def open(cls, records, backend_factory):
        """Prepare all polarities before replacing any existing application state."""
        records = list(records)
        if not records or len({r["run_key"] for r in records}) != 1:
            raise ValueError("A sorting selection must identify exactly one run")
        if len({r["polarity"] for r in records}) != len(records):
            raise ValueError("The selected run has duplicate polarity entries")
        run = cls()
        try:
            for record in records:
                if record.get("portable"):
                    from PyQt5.QtCore import QLockFile
                    from pathlib import Path
                    lock = QLockFile(str(Path(record["sortdir"]) / "review.lock"))
                    lock.setStaleLockTime(0)
                    if not lock.tryLock(0):
                        raise RuntimeError("Review in use or unavailable. Close the other viewer and retry.")
                    run.locks.append(lock)
                backend = backend_factory(record["datafile"], record["sortdir"], 0, math.inf)
                run.entries[record["polarity"]] = (backend, record.copy())
        except Exception:
            run.close()
            raise
        return run

    @property
    def key(self):
        return next(iter(self.entries.values()))[1]["run_key"] if self.entries else None

    @property
    def backend(self):
        return self.entries[self.active][0] if self.active is not None else None

    @property
    def record(self):
        return self.entries[self.active][1] if self.active is not None else None

    @property
    def sortdir(self):
        return self.record["sortdir"] if self.record is not None else None

    def activate(self, polarity):
        if polarity not in self.entries:
            raise KeyError(f"No {polarity} sorting in this run")
        self.active = polarity
        return self.record

    def close(self):
        self.active = None
        try:
            for backend, _ in self.entries.values():
                close_backend(backend)
        finally:
            self.entries.clear()
            for lock in self.locks:
                lock.unlock()
            self.locks.clear()
