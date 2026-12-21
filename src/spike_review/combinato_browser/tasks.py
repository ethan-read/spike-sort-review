"""One owned background job with cooperative cancellation and stale-result isolation.

Controllers submit immutable/copy-owned inputs, poll on the GUI thread, and cancel
when their context changes. A superseded worker can finish, but cannot publish a
completion to its replacement. This module has no Qt dependency.
"""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from typing import Any


@dataclass(frozen=True)
class Completion:
    key: Any
    value: Any = None
    error: Exception | None = None


class BackgroundJob:
    def __init__(self, name):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._pending = None
        self._closed = False

    @property
    def busy(self):
        return self._pending is not None

    def submit(self, function, *args, key=None, cancellable=False):
        if self._closed:
            raise RuntimeError("This background worker has been closed")
        self.cancel()
        cancelled = Event()
        kwargs = {"cancel": cancelled} if cancellable else {}
        future = self._pool.submit(function, *args, **kwargs)
        self._pending = (key, future, cancelled)

    def poll(self):
        pending = self._pending
        if pending is None or not pending[1].done():
            return None
        key, future, _ = pending
        self._pending = None
        try:
            return Completion(key, value=future.result())
        except CancelledError:
            return None
        except Exception as exc:
            return Completion(key, error=exc)

    def cancel(self):
        if self._pending is not None:
            _, future, cancelled = self._pending
            self._pending = None
            cancelled.set()
            future.cancel()

    def close(self):
        if not self._closed:
            self.cancel()
            self._closed = True
            self._pool.shutdown(wait=False, cancel_futures=True)
