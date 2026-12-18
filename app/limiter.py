"""Where request counters are kept: the interface and the in-memory version.

The rest of the app only relies on `RateLimiter`.

`SlidingWindowLimiter` keeps the state in the memory of ONE process: a restart
forgets it, and N workers/replicas each keep their own counters, so the real
limit becomes N times higher. With more than one process, write a class with the
same three methods on a shared store (Redis, Postgres) and use it for the two
instances in `auth.py` and `rate_limit.py`.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Hashable
from typing import Protocol

WINDOW_SECONDS = 60.0


class RateLimiter(Protocol):
    def check(self, who: Hashable, bucket: str, limit: int) -> int:
        """Register a request if allowed. 0 = allowed, else seconds to wait."""

    def retry_after(self, who: Hashable, bucket: str, limit: int) -> int:
        """Same answer as `check`, without registering anything."""

    def reset(self) -> None: ...


class SlidingWindowLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        # The clock is injectable so tests can move time without sleeping.
        # monotonic: immune to the system clock being changed.
        self._clock = clock
        self._hits: dict[tuple[Hashable, str], deque[float]] = {}
        self._next_sweep = clock() + WINDOW_SECONDS
        # Endpoints and dependencies are plain `def`, so FastAPI runs them in
        # different worker threads. Without the lock, two threads could both
        # see "limit - 1 used" and both be allowed.
        self._lock = threading.Lock()

    def check(self, who: Hashable, bucket: str, limit: int) -> int:
        """Register a request if allowed.

        Returns 0 when allowed, otherwise the whole seconds to wait before the
        oldest counted request leaves the window (at least 1).
        """
        with self._lock:
            now = self._clock()
            self._sweep(now)
            wait = self._wait(who, bucket, limit, now)
            if not wait:
                self._hits.setdefault((who, bucket), deque()).append(now)
            return wait

    def retry_after(self, who: Hashable, bucket: str, limit: int) -> int:
        with self._lock:
            return self._wait(who, bucket, limit, self._clock())

    def _wait(self, who: Hashable, bucket: str, limit: int, now: float) -> int:
        hits = self._hits.get((who, bucket))
        if hits is None:
            return 0
        while hits and hits[0] <= now - WINDOW_SECONDS:
            hits.popleft()
        if len(hits) < limit:
            return 0
        return max(1, math.ceil(hits[0] + WINDOW_SECONDS - now))

    def _sweep(self, now: float) -> None:
        """Once per window, forget whoever made no request in the last one.

        Otherwise every user or IP ever seen would stay in memory forever.
        """
        if now < self._next_sweep:
            return
        self._next_sweep = now + WINDOW_SECONDS
        expired = [
            key for key, hits in self._hits.items() if not hits or hits[-1] <= now - WINDOW_SECONDS
        ]
        for key in expired:
            del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
