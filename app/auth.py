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
import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends
from fastapi.security import APIKeyHeader

from app import db
from app.config import Settings, get_settings
from app.errors import AuthenticationError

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


def current_user(
    settings: Annotated[Settings, Depends(get_settings)],
    api_key: Annotated[str | None, Depends(_api_key_header)],
) -> User:
    """Identify the caller from the API key, or raise 401.

    Plain `def` on purpose: the DB lookup is blocking (pg8000), so FastAPI runs
    it in a worker thread instead of freezing the event loop.
    """
    row = db.get_user_by_key_hash(settings, hash_api_key(api_key)) if api_key else None
    if row is None:
        # Same message for "missing" and "wrong": nothing to learn from it.
        raise AuthenticationError("Missing or invalid API key.")
    return User(id=row[0], username=row[1])
