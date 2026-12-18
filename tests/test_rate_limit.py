"""Week 5 step 3: per-user rate limiting.

The limiter takes an injectable clock, so the window logic is tested by moving
a fake clock: no test sleeps. The endpoint tests need no database (fake user
and fake pipeline).
"""

import threading

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app import db
from app.auth import client_ip, hash_api_key
from app.config import Settings, get_settings
from app.main import app
from app.limiter import WINDOW_SECONDS, SlidingWindowLimiter
from app.rate_limit import limiter
from tests.conftest import FAKE_USER
from tests.test_rag import _hit, fake_pipeline  # noqa: F401  (fixture)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def lim(clock) -> SlidingWindowLimiter:
    return SlidingWindowLimiter(clock=clock)


# ------------------------------------------------------------ the algorithm


def test_refuses_once_limit_is_reached(lim):
    assert [lim.check(1, "ask", 3) for _ in range(3)] == [0, 0, 0]
    assert lim.check(1, "ask", 3) > 0


def test_allowed_again_after_the_window(lim, clock):
    for _ in range(3):
        lim.check(1, "ask", 3)
    assert lim.check(1, "ask", 3) > 0
    clock.now += WINDOW_SECONDS  # the oldest requests leave the window
    assert lim.check(1, "ask", 3) == 0


def test_refused_requests_do_not_extend_the_block(lim, clock):
    """A client that keeps retrying must still be unblocked on schedule."""
    for _ in range(2):
        lim.check(1, "ask", 2)  # t=1000: window full
    for _ in range(50):  # hammering while blocked
        clock.now += 1
        assert lim.check(1, "ask", 2) > 0
    clock.now = 1000.0 + WINDOW_SECONDS  # exactly when the first two expire
    assert lim.check(1, "ask", 2) == 0


def test_buckets_and_users_are_independent(lim):
    assert lim.check(1, "ask", 1) == 0
    assert lim.check(1, "ask", 1) > 0
    assert lim.check(1, "read", 1) == 0  # other bucket
    assert lim.check(2, "ask", 1) == 0  # other user


def test_retry_after_is_seconds_until_oldest_expires(lim, clock):
    lim.check(1, "ask", 2)  # t=1000
    clock.now += 10
    lim.check(1, "ask", 2)  # t=1010
    clock.now += 5.5  # t=1015.5: oldest expires at 1060 -> 44.5s -> rounded up
    assert lim.check(1, "ask", 2) == 45


def test_retry_after_is_at_least_one(lim, clock):
    lim.check(1, "ask", 1)
    clock.now += WINDOW_SECONDS - 0.001  # 1 ms before the window opens
    assert lim.check(1, "ask", 1) == 1


def test_sliding_window_prevents_boundary_double_burst(lim, clock):
    """A fixed window would allow 2*limit around the minute boundary."""
    clock.now = 59.0
    assert [lim.check(1, "ask", 3) for _ in range(3)] == [0, 0, 0]
    clock.now = 61.0  # a fixed window reset at t=60 would allow 3 more here
    assert all(lim.check(1, "ask", 3) > 0 for _ in range(3))
    clock.now = 59.0 + WINDOW_SECONDS
    assert lim.check(1, "ask", 3) == 0


def test_concurrent_requests_never_exceed_limit():
    lim = SlidingWindowLimiter()  # real clock
    threads_n, limit = 32, 5
    barrier = threading.Barrier(threads_n)
    results: list[int] = []

    def worker():
        barrier.wait()  # everybody starts at the same instant
        results.append(lim.check(1, "ask", limit))

    threads = [threading.Thread(target=worker) for _ in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(0) == limit


# ------------------------------------------------------------ the endpoint


def test_third_ask_is_429_and_llm_is_not_called(client, settings, fake_pipeline):  # noqa: F811
    settings.rate_limit_heavy_per_minute = 2
    fake_pipeline["hits"] = [_hit(1, 0.7)]
    fake_pipeline["reply"] = "Answer [1]."
    for _ in range(2):
        assert client.post("/ask", json={"question": "q"}).status_code == 200
    res = client.post("/ask", json={"question": "q"})
    assert res.status_code == 429
    assert res.json()["error"] == "rate_limited"
    assert int(res.headers["Retry-After"]) >= 1
    assert len(fake_pipeline["llm_calls"]) == 2  # rejected before any work


def test_health_is_never_limited(client, settings):
    settings.rate_limit_heavy_per_minute = 1
    settings.rate_limit_default_per_minute = 1
    assert all(client.get("/health").status_code == 200 for _ in range(5))


def test_buckets_of_the_endpoints(client, settings, fake_pipeline):  # noqa: F811
    settings.rate_limit_heavy_per_minute = 1
    fake_pipeline["reply"] = "x"
    # /chunks parses the whole PDF: it draws from the "indexing" quota.
    assert client.get("/documents/not-valid/chunks").status_code == 400  # counted
    assert client.post("/documents/not-valid/index").status_code == 429  # same bucket
    assert client.post("/ask", json={"question": "q"}).status_code == 200  # other bucket


def test_unauthenticated_gets_401_not_429_and_is_not_counted(settings):
    """Real `current_user` (no override): the key is checked before the limit."""
    app.dependency_overrides[get_settings] = lambda: settings
    settings.rate_limit_heavy_per_minute = 1
    try:
        with TestClient(app) as c:
            for _ in range(3):
                res = c.post("/ask", json={"question": "q"})
                assert res.status_code == 401
                assert res.json()["error"] == "unauthorized"
            # Nothing was recorded for any user (the IP is counted apart).
            assert limiter._hits == {}
    finally:
        app.dependency_overrides.clear()


def test_limits_are_validated():
    with pytest.raises(ValueError):
        Settings(rate_limit_heavy_per_minute=0)


# ------------------------------------------------------------ memory


def test_inactive_users_are_forgotten(lim, clock):
    for user in range(100):
        lim.check(user, "ask", 5)
    clock.now += WINDOW_SECONDS
    lim.check("someone", "ask", 5)
    assert list(lim._hits) == [("someone", "ask")]


def test_retry_after_does_not_register_anything(lim):
    assert lim.retry_after(1, "ask", 1) == 0
    assert lim._hits == {}
    lim.check(1, "ask", 1)
    assert lim.retry_after(1, "ask", 1) > 0


# ------------------------------------------------------------ failed logins, per IP


@pytest.fixture
def anonymous(settings, monkeypatch):
    """Client with the REAL authentication over a fake users table; returns the
    client and the list of key lookups that reached the "database"."""
    lookups: list[str] = []
    good = hash_api_key("good-key")

    def lookup(_settings, key_hash):
        lookups.append(key_hash)
        return (1, "alice") if key_hash == good else None

    monkeypatch.setattr(db, "get_user_by_key_hash", lookup)
    settings.rate_limit_auth_failures_per_minute = 3
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as c:
        yield c, lookups
    app.dependency_overrides.clear()


def _try(c, key=None):
    # A malformed id: with a valid key the answer is 400, without touching the DB.
    headers = {"X-API-Key": key} if key else {}
    return c.get("/documents/not-valid/chunks", headers=headers)


def test_repeated_wrong_keys_are_stopped_before_the_database(anonymous):
    c, lookups = anonymous
    assert [_try(c, f"bad-{i}").status_code for i in range(3)] == [401] * 3
    res = _try(c, "bad-again")
    assert res.status_code == 429
    assert int(res.headers["Retry-After"]) >= 1
    assert len(lookups) == 3  # the fourth request cost no query


def test_successful_logins_do_not_count_as_failures(anonymous, settings):
    c, _ = anonymous
    settings.rate_limit_heavy_per_minute = 100
    assert all(_try(c, "good-key").status_code == 400 for _ in range(10))
    assert _try(c).status_code == 401


@pytest.mark.parametrize(
    "host,expected",
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
        ("2001:db8:1:2:bbbb::9", "2001:db8:1:2::/64"),  # same network, same counter
        ("testclient", "testclient"),
    ],
)
def test_client_ip(host, expected):
    request = Request({"type": "http", "client": (host, 1234), "headers": []})
    assert client_ip(request) == expected
