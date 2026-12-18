"""Shared test fixtures.

We override Settings to use a temporary upload folder and a small size limit,
so tests are fast, isolated and do not pollute the real `uploads/` folder.
"""

import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import db
from app.auth import User, current_user, generate_api_key, hash_api_key
from app.config import Settings, get_settings
from app.main import app
from app.rate_limit import limiter

FAKE_USER = User(id=1, username="test-user")


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """The limiter is global and all `client` tests share FAKE_USER: without a
    reset, requests from one test would count against the next."""
    limiter.reset()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        max_upload_size_mb=1,  # 1 MB: easy to exceed in tests
        upload_dir=str(tmp_path / "uploads"),
        environment="test",
        # Small chunks, so even a short text yields multiple blocks and we can
        # verify the overlap.
        chunk_size_chars=100,
        chunk_overlap_chars=20,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    """Client with a fake authenticated user, so tests need no database.
    (tests/test_auth.py uses the REAL dependency instead.)"""
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[current_user] = lambda: FAKE_USER
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def memory_documents(monkeypatch) -> set[str]:
    """Keep document ownership rows in a set instead of Postgres.

    Used by the tests that exercise upload / chunks without a database.
    Returns the set of document ids currently "owned" by someone.
    """
    owned: set[str] = set()
    monkeypatch.setattr(db, "insert_document", lambda s, doc, owner, name: owned.add(doc))
    monkeypatch.setattr(db, "document_owned_by", lambda s, doc, owner: doc in owned)
    monkeypatch.setattr(db, "delete_document", lambda s, doc: owned.discard(doc))
    return owned


@pytest.fixture
def make_user():
    """Factory for REAL users in the dev database (DB-backed tests only).

    Returns (User, plaintext_api_key). Everything the users own (documents,
    chunks) and the users themselves are deleted at teardown.
    """
    real = Settings()
    created: list[int] = []

    def _make(prefix: str = "test") -> tuple[User, str]:
        username = f"{prefix}-{secrets.token_hex(4)}"
        key = generate_api_key()
        user_id = db.create_user(real, username, hash_api_key(key))
        created.append(user_id)
        return User(id=user_id, username=username), key

    yield _make

    conn = db.connect(real, vectors=False)
    try:
        for user_id in created:
            conn.run(
                "DELETE FROM chunks WHERE document_id IN "
                "(SELECT document_id FROM documents WHERE owner_id = :u)",
                u=user_id,
            )
            conn.run("DELETE FROM documents WHERE owner_id = :u", u=user_id)
            conn.run("DELETE FROM users WHERE id = :u", u=user_id)
    finally:
        conn.close()
