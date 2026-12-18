"""API-key authentication (Week 5).

Each user has one secret API key, sent in the `X-API-Key` header. We store only
its SHA-256 hash, so a database leak does not leak working keys.

Why a plain fast hash is enough here (and bcrypt/argon2 would not add anything):
slow, salted hashes protect LOW-entropy secrets (human passwords) from
guessing. Our keys come from `secrets.token_urlsafe(32)`: 256 random bits,
which cannot be guessed or brute-forced, whatever the hash speed. A fast hash
also keeps the per-request lookup cheap, and being deterministic it lets us
find the user directly with `WHERE api_key_hash = ...` (a UNIQUE column).

The key is shown once, when created (scripts/create_api_key.py). Never log it.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app import db
from app.config import Settings, get_settings
from app.errors import AuthenticationError, RateLimitedError
from app.limiter import RateLimiter, SlidingWindowLimiter
from app.logging_config import audit

# Counts what has no user: failed authentications and readiness checks, per IP.
ip_limiter: RateLimiter = SlidingWindowLimiter()

# auto_error=False: we raise our own AuthenticationError, so the 401 has the
# same JSON shape as every other error. The scheme still shows up in Swagger
# (the "Authorize" button).
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class User:
    id: int
    username: str


def generate_api_key() -> str:
    return secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def client_ip(request: Request) -> str:
    """Address to count requests by.

    An IPv6 user normally controls a whole /64 network, i.e. a practically
    unlimited supply of addresses, so we count the network instead.

    Behind a reverse proxy this is the PROXY's address unless uvicorn is told to
    trust it (`--proxy-headers --forwarded-allow-ips=<proxy>`). We do not read
    X-Forwarded-For ourselves: any client can write it.
    """
    host = request.client.host if request.client else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if address.version == 6:
        return str(ipaddress.ip_network((int(address), 64), strict=False))
    return host


def current_user(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    api_key: Annotated[str | None, Depends(_api_key_header)],
) -> User:
    """Identify the caller from the API key, or raise 401.

    Plain `def` on purpose: the DB lookup is blocking (pg8000), so FastAPI runs
    it in a worker thread instead of freezing the event loop.

    An IP with too many recent failures is refused BEFORE the query: otherwise
    anybody could keep the database busy by sending invented keys. Only failures
    count, so this limit never slows down a valid user, unless they share the IP
    with the attacker.
    """
    ip = client_ip(request)
    limit = settings.rate_limit_auth_failures_per_minute
    retry_after = ip_limiter.retry_after(ip, "auth", limit)
    if retry_after:
        audit("rate_limited", level=logging.WARNING, ip=ip, bucket="auth")
        raise RateLimitedError(
            f"Too many failed authentications. Retry in {retry_after}s.", retry_after=retry_after
        )

    row = db.get_user_by_key_hash(settings, hash_api_key(api_key)) if api_key else None
    if row is None:
        ip_limiter.check(ip, "auth", limit)
        audit(
            "auth_failed",
            level=logging.WARNING,
            ip=ip,
            reason="invalid_key" if api_key else "missing_key",
        )
        # Same message for "missing" and "wrong": nothing to learn from it.
        raise AuthenticationError("Missing or invalid API key.")
    return User(id=row[0], username=row[1])
