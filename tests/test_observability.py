"""Errors, logs, health checks, and the event loop staying free."""

import asyncio
import json
import logging
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import db
from app import main as main_module
from app.auth import current_user
from app.config import Settings, get_settings
from app.errors import DatabaseUnavailableError
from app.logging_config import audit
from app.main import app
from app.routers import search as search_router
from app.routers import upload as upload_router
from app.services import storage
from app.services.extraction import ExtractedDocument
from scripts import create_api_key
from tests.conftest import DB_AVAILABLE, FAKE_USER
from tests.test_rag import _hit, fake_pipeline  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _capture(caplog):
    caplog.set_level(logging.INFO, logger="secure_rag")


def _events(caplog, name: str) -> list[dict]:
    found = []
    for record in caplog.records:
        message = record.getMessage()
        if message.startswith("{"):
            event = json.loads(message)
            if event["event"] == name:
                found.append(event)
    return found


# ------------------------------------------------------------ errors and logs


def test_unexpected_error_is_logged_but_not_shown(settings, monkeypatch, caplog):
    def broken(*_):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(search_router, "embed_query", broken)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[current_user] = lambda: FAKE_USER
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            res = c.get("/search", params={"q": "x"})
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 500
    assert "secret internal detail" not in res.text
    [record] = [r for r in caplog.records if r.name == "secure_rag" and r.exc_info]
    assert "/search" in record.getMessage()
    assert "secret internal detail" in str(record.exc_info[1])


def test_validation_error_names_the_field_but_not_the_value(client):
    res = client.get("/search", params={"q": "x", "top_k": "SECRET-VALUE"})
    assert res.status_code == 422
    assert "query.top_k" in res.json()["detail"]
    assert "SECRET-VALUE" not in res.text


def test_search_question_length_is_limited(client):
    assert client.get("/search", params={"q": "x" * 1001}).status_code == 422


def test_failed_login_is_audited_without_the_key(settings, monkeypatch, caplog):
    monkeypatch.setattr(db, "get_user_by_key_hash", lambda s, h: None)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        with TestClient(app) as c:
            c.get("/search?q=x", headers={"X-API-Key": "my-secret-key"})
            c.get("/search?q=x")
    finally:
        app.dependency_overrides.clear()
    assert [e["reason"] for e in _events(caplog, "auth_failed")] == ["invalid_key", "missing_key"]
    assert "my-secret-key" not in caplog.text


def test_rate_limit_is_audited(client, settings, caplog):
    settings.rate_limit_heavy_per_minute = 1
    for _ in range(2):
        client.get("/documents/not-valid/chunks")
    [event] = _events(caplog, "rate_limited")
    assert event["user_id"] == FAKE_USER.id and event["bucket"] == "indexing"


def test_upload_is_audited_without_file_name(client, memory_documents, monkeypatch, caplog):
    monkeypatch.setattr(upload_router, "index_stored_document", lambda d, s: 4)
    client.post("/documents", files={"file": ("private-name.pdf", b"%PDF-1.4 x", "application/pdf")})
    [event] = _events(caplog, "upload")
    assert event["chunks"] == 4 and event["user_id"] == FAKE_USER.id
    assert "private-name" not in caplog.text


@pytest.mark.parametrize(
    "reply,score,status,sources",
    [
        ("Secret answer [1].", 0.9, "answered", 2),
        ("Secret answer.", 0.9, "unverified", 2),
        ("I don't know based on the documents.", 0.9, "refused", 2),
        ("", 0.01, "refused", 0),  # nothing relevant: the model is not called
    ],
)
def test_questions_are_audited_without_their_text(
    client, fake_pipeline, caplog, reply, score, status, sources  # noqa: F811
):
    hits = [_hit(1, score, "Secret document"), _hit(2, score, "Secret document")]
    fake_pipeline["hits"], fake_pipeline["reply"] = hits, reply
    client.post("/ask", json={"question": "Secret question?"})
    [event] = _events(caplog, "ask")
    assert event["user_id"] == FAKE_USER.id
    assert event["status"] == status and event["sources_given"] == sources
    # What the model READ, cited or not.
    assert event["documents"] == ([hits[0].document_id] if sources else [])
    assert "Secret" not in caplog.text


def test_reading_documents_is_audited(client, monkeypatch, caplog):
    doc = "a" * 32
    monkeypatch.setattr(search_router, "embed_query", lambda q, s: None)
    monkeypatch.setattr(db, "search_similar", lambda *a, **k: [_hit(1, 0.9, "Secret text")])
    monkeypatch.setattr(db, "document_owned_by", lambda *a: True)
    monkeypatch.setattr(
        upload_router, "load_chunks", lambda d, s: (ExtractedDocument(pages=[]), [])
    )
    monkeypatch.setattr(upload_router, "index_stored_document", lambda d, s: 7)
    client.get("/search", params={"q": "Secret question"})
    client.get(f"/documents/{doc}/chunks")
    client.post(f"/documents/{doc}/index")

    [search] = _events(caplog, "search")
    assert search["results"] == 1 and len(search["documents"]) == 1
    [read] = _events(caplog, "document_read")
    assert read["document_id"] == doc
    [index] = _events(caplog, "reindex")
    assert index["document_id"] == doc and index["chunks"] == 7
    assert {search["user_id"], read["user_id"], index["user_id"]} == {FAKE_USER.id}
    assert "Secret" not in caplog.text


def test_new_user_is_audited_without_the_key(monkeypatch, caplog, capsys):
    monkeypatch.setattr(db, "init_schema", lambda s: None)
    monkeypatch.setattr(db, "create_user", lambda *a: 42)
    monkeypatch.setattr(create_api_key, "generate_api_key", lambda: "my-secret-key")
    monkeypatch.setattr("sys.argv", ["create_api_key", "alice"])
    assert create_api_key.main() == 0
    [event] = _events(caplog, "user_created")
    assert event["user_id"] == 42
    assert "my-secret-key" not in caplog.text and "my-secret-key" in capsys.readouterr().out


def test_audit_values_cannot_forge_log_lines(caplog):
    audit("test", value="x\n2026-01-01 INFO fake line")
    assert "\n" not in caplog.records[-1].getMessage()


def test_disk_error_is_a_500_not_a_corrupted_file(settings, monkeypatch):
    """A full disk is our problem: telling the user "corrupted PDF" was wrong,
    and the message contained the path on the server."""

    def full_disk(*_, **__):
        raise OSError("No space left on device: /srv/uploads")

    monkeypatch.setattr(storage.Path, "open", full_disk)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[current_user] = lambda: FAKE_USER
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            res = c.post("/documents", files={"file": ("a.pdf", b"%PDF-1.4 x", "application/pdf")})
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 500
    assert "/srv/uploads" not in res.text


# ------------------------------------------------------------ startup and health


def test_startup_survives_an_unreachable_database(monkeypatch):
    def down(_):
        raise DatabaseUnavailableError("down")

    monkeypatch.setattr(db, "init_schema", down)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200


def test_startup_stops_on_any_other_database_error(monkeypatch):
    def wrong(_):
        raise db.SchemaMismatchError("other model")

    monkeypatch.setattr(db, "init_schema", wrong)
    with pytest.raises(db.SchemaMismatchError):
        with TestClient(app):
            pass


def test_schema_creation_can_be_disabled(monkeypatch):
    calls = []
    monkeypatch.setattr(db, "init_schema", lambda s: calls.append("init"))
    monkeypatch.setattr(db, "check_schema", lambda s: calls.append("check"))
    monkeypatch.setattr(main_module, "get_settings", lambda: Settings(db_auto_init=False))
    with TestClient(app):
        pass
    assert calls == ["check"]


def test_readiness_reports_the_database(client, monkeypatch):
    monkeypatch.setattr(db, "is_ready", lambda s: False)
    res = client.get("/health/ready")
    assert res.status_code == 503
    assert res.json() == {"status": "unavailable", "database": "unavailable"}
    assert client.get("/health").status_code == 200  # alive anyway


@pytest.mark.skipif(not DB_AVAILABLE, reason="Postgres unavailable")
def test_readiness_with_the_real_database(client):
    assert client.get("/health/ready").status_code == 200


# ------------------------------------------------------------ event loop


@pytest.mark.parametrize(
    "method,path,kwargs",
    [
        ("GET", "/search?q=x", {}),
        ("GET", "/documents/" + "a" * 32 + "/chunks", {}),
        ("POST", "/documents", {"files": {"file": ("a.pdf", b"%PDF-1.4 x", "application/pdf")}}),
    ],
)
def test_slow_requests_do_not_block_the_server(settings, monkeypatch, method, path, kwargs):
    """While one request does slow blocking work, /health must still answer."""
    slow_s = 0.6

    def slow(*_, **__):
        time.sleep(slow_s)
        raise DatabaseUnavailableError("enough")

    monkeypatch.setattr(search_router, "embed_query", slow)
    monkeypatch.setattr(db, "document_owned_by", lambda *_: True)
    monkeypatch.setattr(upload_router, "load_chunks", slow)
    monkeypatch.setattr(upload_router, "validate_and_store", slow)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[current_user] = lambda: FAKE_USER

    async def scenario() -> float:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            # Start the clock first: a blocked loop also delays our own sleep.
            start = time.perf_counter()
            work = asyncio.create_task(c.request(method, path, **kwargs))
            await asyncio.sleep(0.1)  # the slow request is now running
            assert (await c.get("/health")).status_code == 200
            elapsed = time.perf_counter() - start
            assert (await work).status_code == 503
            return elapsed

    try:
        assert asyncio.run(scenario()) < slow_s * 0.75
    finally:
        app.dependency_overrides.clear()
