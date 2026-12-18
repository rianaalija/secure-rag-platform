"""Per-user rate limiting (Week 5).

Why: every `/ask` runs an LLM and every upload runs the embedding model. One
client in a loop (a bug, or on purpose) could keep the machine busy and starve
everybody else. We cap how many requests each user can make per minute.

Algorithm: a sliding-window LOG. For each (user, bucket) we keep the timestamps
of the requests that were allowed; a new request is allowed only if fewer than
`limit` of them happened in the last 60 seconds.

Why not a fixed window ("max N per calendar minute", counter reset on the
minute): a client can send N requests at 12:00:59 and N more at 12:01:00, i.e.
2N in two seconds, and still respect the rule. The sliding window looks at the
60 seconds BEFORE each request, so no such boundary exists.

A timestamp is recorded ONLY when the request is allowed. If refused requests
counted too, a client that keeps retrying would keep the window full and never
get unblocked.

Limits of this implementation: the state lives in the memory of ONE process.
A restart forgets it, and N workers/replicas each keep their own counters, so
the real limit becomes N times higher. Fixing that needs a shared store (Redis,
Postgres). The limit is also per user: it does not cap the total load of all
users together.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends

from app.auth import User, current_user
from app.config import Settings, get_settings
from app.errors import RateLimitedError

WINDOW_SECONDS = 60.0


class SlidingWindowLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        # The clock is injectable so tests can move time without sleeping.
        # monotonic: immune to the system clock being changed.
        self._clock = clock
        self._hits: defaultdict[tuple[int, str], deque[float]] = defaultdict(deque)
        # Endpoints and dependencies are plain `def`, so FastAPI runs them in
        # different worker threads. Without the lock, two threads could both
        # see "limit - 1 used" and both be allowed.
        self._lock = threading.Lock()

    def check(self, user_id: int, bucket: str, limit: int) -> int:
        """Register a request if allowed.

        Returns 0 when allowed, otherwise the whole seconds to wait before the
        oldest counted request leaves the window (at least 1).
        """
        with self._lock:
            now = self._clock()
            hits = self._hits[(user_id, bucket)]
            while hits and hits[0] <= now - WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, math.ceil(hits[0] + WINDOW_SECONDS - now))
            hits.append(now)
            return 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindowLimiter()


# Which setting caps each bucket. Buckets are shared on purpose: upload and
# re-index both run the embedding model, so they draw from the same quota;
# search and chunks are the light reads.
_BUCKET_LIMIT_SETTING = {
    "ask": "rate_limit_heavy_per_minute",
    "indexing": "rate_limit_heavy_per_minute",
    "read": "rate_limit_default_per_minute",
}


def rate_limit(bucket: str) -> Callable[..., None]:
    """Build a dependency that limits `bucket` per user.

    It depends on `current_user`, so a request without a valid key gets 401
    before anything is counted. It runs as a dependency, i.e. before the
    endpoint does any embedding, LLM or upload work. The limit is read from the
    settings at request time, so tests can override it (`.env` changes need a
    restart: settings are cached).
    """
    setting_name = _BUCKET_LIMIT_SETTING[bucket]  # unknown bucket: fail at import

    def dependency(
        user: Annotated[User, Depends(current_user)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> None:
        limit = getattr(settings, setting_name)
        retry_after = limiter.check(user.id, bucket, limit)
        if retry_after:
            raise RateLimitedError(
                f"Too many requests: at most {limit} per minute. Retry in {retry_after}s.",
                retry_after=retry_after,
            )

    return dependency
