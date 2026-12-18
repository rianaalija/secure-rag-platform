"""Tests for the upload endpoint.

They cover the happy path and the main error cases. These tests are the Week 1
"deliverable" put to the test: they show that the API accepts valid PDFs and
rejects everything else in a predictable way.
"""

import io

import pytest
from fastapi.testclient import TestClient

from app.auth import current_user
from app.config import get_settings
from app.errors import CorruptedFileError
from app.main import app
from app.routers import upload
from tests.conftest import FAKE_USER

# A minimal but valid PDF: it starts with the magic bytes "%PDF-".
MINIMAL_PDF = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"

FAKE_CHUNK_COUNT = 3


@pytest.fixture(autouse=True)
def fake_indexer(monkeypatch, memory_documents):
    """Upload now indexes automatically. Replace the indexer where the router
    imports it, so these tests need no database and no embedding model."""
    monkeypatch.setattr(upload, "index_stored_document", lambda document_id, settings: FAKE_CHUNK_COUNT)


def _stored_pdfs(settings):
    return list(settings.upload_path.glob("*.pdf"))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_upload_valid_pdf(client):
    files = {"file": ("doc.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")}
    resp = client.post("/documents", files=files)

    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["filename"] == "doc.pdf"
    assert body["size_bytes"] == len(MINIMAL_PDF)
    assert body["content_type"] == "application/pdf"
    assert body["document_id"]
    assert body["chunks_indexed"] == FAKE_CHUNK_COUNT


def test_upload_records_ownership(client, memory_documents):
    files = {"file": ("doc.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")}
    resp = client.post("/documents", files=files)
    assert resp.status_code == 201, resp.text
    assert memory_documents == {resp.json()["document_id"]: FAKE_USER.id}


def test_upload_rolls_back_file_on_indexing_domain_error(client, settings, monkeypatch, memory_documents):
    def failing_indexer(document_id, settings):
        raise CorruptedFileError("Unable to open the PDF.")

    monkeypatch.setattr(upload, "index_stored_document", failing_indexer)
    files = {"file": ("doc.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")}
    resp = client.post("/documents", files=files)

    assert resp.status_code == 422
    assert resp.json()["error"] == "corrupted_file"
    assert _stored_pdfs(settings) == []
    assert memory_documents == {}  # the ownership row is gone too


def test_upload_rolls_back_file_on_unexpected_error(settings, monkeypatch, memory_documents):
    def failing_indexer(document_id, settings):
        raise RuntimeError("database unreachable")

    monkeypatch.setattr(upload, "index_stored_document", failing_indexer)
    # The 500 handler sends the response and then Starlette re-raises the
    # exception: without this flag, TestClient would raise it in the test.
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[current_user] = lambda: FAKE_USER
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            files = {"file": ("doc.pdf", io.BytesIO(MINIMAL_PDF), "application/pdf")}
            resp = c.post("/documents", files=files)
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 500
    assert resp.json()["error"] == "internal_error"
    assert "database unreachable" not in resp.text  # no internal details leaked
    assert _stored_pdfs(settings) == []
    assert memory_documents == {}


def test_rejects_non_pdf(client):
    # .pdf extension but content that is NOT a PDF: must be rejected.
    files = {"file": ("fake.pdf", io.BytesIO(b"this is not a pdf"), "application/pdf")}
    resp = client.post("/documents", files=files)

    assert resp.status_code == 422
    assert resp.json()["error"] == "corrupted_file"


def test_rejects_empty_file(client):
    files = {"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")}
    resp = client.post("/documents", files=files)

    assert resp.status_code == 422
    assert resp.json()["error"] == "empty_file"


def test_rejects_file_too_large(client):
    # Limit in tests = 1 MB. Build a "PDF" of ~2 MB.
    big = MINIMAL_PDF + b"0" * (2 * 1024 * 1024)
    files = {"file": ("big.pdf", io.BytesIO(big), "application/pdf")}
    resp = client.post("/documents", files=files)

    assert resp.status_code == 413
    assert resp.json()["error"] == "file_too_large"


def test_missing_file_field(client):
    resp = client.post("/documents", data={})
    assert resp.status_code == 422
    assert resp.json()["error"] == "validation_error"
