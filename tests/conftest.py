"""Shared test fixtures.

We override Settings to use a temporary upload folder and a small size limit,
so tests are fast, isolated and do not pollute the real `uploads/` folder.

Database tests use their OWN database, `ragdb_test` (created here on the same
server), never the development one. The variables are set before importing the
app, because the app reads its settings at import time and at startup. They also
win over a local `.env`.
"""

import os
import secrets
from pathlib import Path

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres:ragpass@localhost:5433/ragdb_test"
)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["ENVIRONMENT"] = "test"

import pytest
from fastapi.testclient import TestClient

from app import db
from app.auth import User, current_user, generate_api_key, hash_api_key, ip_limiter
from app.config import Settings, get_settings
from app.errors import DatabaseUnavailableError
from app.main import app
from app.rate_limit import limiter

FAKE_USER = User(id=1, username="test-user")


def _prepare_test_database() -> bool:
    """Create the test database and its schema. False if Postgres is not running."""
    name = db.connection_params(TEST_DATABASE_URL)["database"]
    assert name and name.replace("_", "").isalnum() and "test" in name, (
        f"Refusing to run the tests on {name!r}: the name must contain 'test'"
    )
    admin = Settings(database_url=TEST_DATABASE_URL.rsplit("/", 1)[0] + "/postgres")
    try:
        conn = db.connect(admin, vectors=False)
    except DatabaseUnavailableError:
        return False
    try:
        if not conn.run("SELECT 1 FROM pg_database WHERE datname = :n", n=name):
            conn.run(f"CREATE DATABASE {name}")  # identifiers cannot be parameters
    finally:
        conn.close()
    db.init_schema(Settings())
    return True


DB_AVAILABLE = _prepare_test_database()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """The limiters are global, all `client` tests share FAKE_USER and all have the
    same IP: without a reset, requests from one test would count against the next."""
    limiter.reset()
    ip_limiter.reset()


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
def memory_documents(monkeypatch) -> dict[str, int]:
    """Keep document ownership rows in a dict instead of Postgres.

    Used by the tests that exercise upload / chunks without a database.
    Returns {document_id: owner_id}. The owner is checked like the real query does.
    """
    owned: dict[str, int] = {}
    monkeypatch.setattr(db, "insert_document", lambda s, doc, owner, name: owned.update({doc: owner}))
    monkeypatch.setattr(db, "document_owned_by", lambda s, doc, owner: owned.get(doc) == owner)
    monkeypatch.setattr(db, "delete_document", lambda s, doc: owned.pop(doc, None))
    return owned


@pytest.fixture
def make_user():
    """Factory for REAL users in the test database (DB-backed tests only).

    Returns (User, plaintext_api_key). Everything the users own (documents,
    chunks) and the users themselves are deleted at teardown.
    """
    real = Settings()  # points to the test database, see the top of this file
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
