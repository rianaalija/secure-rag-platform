"""Week 5 step 2: API-key authentication and per-user documents.

DB-backed: these tests use the REAL `current_user` dependency (no override), real
users in Postgres and the real embedding model. They are SKIPPED when the
database or the embedding backend is unavailable. Users, documents and chunks
created here are removed by the `make_user` fixture.
"""

import importlib
import io

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app

_BACKEND_MODULES = {"fastembed": "fastembed", "sentence-transformers": "sentence_transformers"}
try:
    importlib.import_module(_BACKEND_MODULES[Settings().embedding_backend])
    _EMBEDDINGS_OK = True
except Exception:
    _EMBEDDINGS_OK = False

pytest.importorskip("pgvector")
pymupdf = pytest.importorskip("pymupdf")
from app import db  # noqa: E402
from app.auth import hash_api_key  # noqa: E402
from app.services import llm, rag  # noqa: E402


def _db_available() -> bool:
    try:
        db.connect(Settings(), vectors=False).close()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _EMBEDDINGS_OK, reason="Embedding backend unavailable"),
    pytest.mark.skipif(not _db_available(), reason="Postgres/pgvector unavailable"),
]

PAGE_CATS = (
    "Cats are affectionate pets. "
    "They love to sleep, play, and their purring relaxes whoever pets them. "
) * 8


def _make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 500, 760), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def api(settings):
    """A client WITHOUT the fake user: authentication is the real one."""
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def _h(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


def _upload(api, key: str) -> str:
    files = {"file": ("cats.pdf", io.BytesIO(_make_pdf(PAGE_CATS)), "application/pdf")}
    resp = api.post("/documents", files=files, headers=_h(key))
    assert resp.status_code == 201, resp.text
    return resp.json()["document_id"]


# ------------------------------------------------------------ authentication

PROTECTED = [
    ("post", "/documents"),
    ("get", "/documents/" + "a" * 32 + "/chunks"),
    ("post", "/documents/" + "a" * 32 + "/index"),
    ("get", "/search?q=cats"),
    ("post", "/ask"),
]


@pytest.mark.parametrize("method,path", PROTECTED)
def test_missing_key_is_401(api, method, path):
    resp = getattr(api, method)(path)
    assert resp.status_code == 401
    assert resp.json()["error"] == "unauthorized"


@pytest.mark.parametrize("method,path", PROTECTED)
def test_wrong_key_is_401_with_same_message(api, method, path):
    missing = getattr(api, method)(path)
    wrong = getattr(api, method)(path, headers=_h("not-a-real-key"))
    assert wrong.status_code == 401
    assert wrong.json() == missing.json()  # cannot tell "no key" from "wrong key"


def test_health_needs_no_key(api):
    assert api.get("/health").status_code == 200


def test_valid_key_is_accepted(api, make_user):
    _, key = make_user()
    resp = api.get("/search", params={"q": "cats"}, headers=_h(key))
    assert resp.status_code == 200
    assert resp.json()["results"] == []  # a new user owns nothing


def test_database_stores_only_the_hash(settings, make_user):
    user, key = make_user()
    conn = db.connect(Settings(), vectors=False)
    try:
        stored = conn.run("SELECT api_key_hash FROM users WHERE id = :i", i=user.id)[0][0]
        raw_anywhere = conn.run(
            "SELECT count(*) FROM users WHERE api_key_hash = :k OR username = :k", k=key
        )[0][0]
    finally:
        conn.close()
    assert stored == hash_api_key(key)
    assert stored != key
    assert raw_anywhere == 0


# ------------------------------------------------------------ isolation


def test_other_user_gets_404_on_chunks_and_index(api, make_user):
    _, key_a = make_user("alice")
    _, key_b = make_user("bob")
    doc = _upload(api, key_a)

    # The owner sees it...
    assert api.get(f"/documents/{doc}/chunks", headers=_h(key_a)).status_code == 200
    # ...the other user gets exactly what a nonexistent document would get.
    ghost = api.get("/documents/" + "b" * 32 + "/chunks", headers=_h(key_b))
    for resp in (
        api.get(f"/documents/{doc}/chunks", headers=_h(key_b)),
        api.post(f"/documents/{doc}/index", headers=_h(key_b)),
    ):
        assert resp.status_code == 404
        assert resp.json()["error"] == "document_not_found"
    assert ghost.status_code == 404
    assert ghost.json()["error"] == "document_not_found"


def test_malformed_id_is_still_400(api, make_user):
    _, key = make_user()
    resp = api.get("/documents/not-valid/chunks", headers=_h(key))
    assert resp.status_code == 400


def test_search_never_returns_other_users_chunks(api, make_user):
    _, key_a = make_user("alice")
    _, key_b = make_user("bob")
    doc = _upload(api, key_a)
    params = {"q": "which animals purr?", "top_k": 20}

    own = api.get("/search", params=params, headers=_h(key_a)).json()["results"]
    assert any(r["document_id"] == doc for r in own)  # control: the owner finds it

    other = api.get("/search", params=params, headers=_h(key_b)).json()["results"]
    assert all(r["document_id"] != doc for r in other)
    assert other == []  # bob owns nothing


def test_ask_never_uses_other_users_documents(api, make_user, monkeypatch):
    _, key_a = make_user("alice")
    _, key_b = make_user("bob")
    doc = _upload(api, key_a)

    seen = []

    def fake_chat(messages, settings):
        seen.append(messages)
        return llm.LLMReply(text="They purr [1].", model="fake", output_tokens=1, seconds=0.1)

    monkeypatch.setattr(rag.llm, "chat", fake_chat)
    body = {"question": "which animals purr?"}

    mine = api.post("/ask", json=body, headers=_h(key_a)).json()
    assert mine["answered"] is True  # control: the owner gets an answer from the doc
    assert mine["citations"][0]["document_id"] == doc

    seen.clear()
    theirs = api.post("/ask", json=body, headers=_h(key_b)).json()
    assert theirs["answered"] is False
    assert theirs["citations"] == [] and theirs["sources_given"] == 0
    assert seen == []  # the LLM never saw a single chunk of Alice's


def test_unowned_legacy_chunks_are_invisible(api, make_user):
    """Chunks with no `documents` row (indexed before Week 5) match nobody."""
    _, key = make_user()
    legacy = "c" * 32
    pdf_doc = _upload(api, key)  # just to get a real vector from indexing
    conn = db.connect(Settings())
    try:
        conn.run(
            "INSERT INTO chunks (document_id, chunk_index, page_number, text, embedding) "
            "SELECT :d, 0, 1, text, embedding FROM chunks WHERE document_id = :src LIMIT 1",
            d=legacy,
            src=pdf_doc,
        )
        resp = api.get("/search", params={"q": "which animals purr?", "top_k": 20}, headers=_h(key))
        assert all(r["document_id"] != legacy for r in resp.json()["results"])
    finally:
        conn.run("DELETE FROM chunks WHERE document_id = :d", d=legacy)
        conn.close()
