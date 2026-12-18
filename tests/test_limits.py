"""Protection against hostile files and wrong configuration (no database needed)."""

import io

import pymupdf
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.errors import CorruptedFileError, DocumentTooComplexError, EmbeddingUnavailableError
from app.routers import upload
from app.services import embeddings
from app.services.extraction import extract_text
from app.services.storage import MAX_FILENAME_CHARS, sanitize_filename


def _pdf(*pages: str, **save_options) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(20, 20, 580, 820), text, fontsize=6)
    data = doc.tobytes(**save_options)
    doc.close()
    return data


@pytest.fixture
def pdf_file(tmp_path):
    def write(data: bytes):
        path = tmp_path / "file.pdf"
        path.write_bytes(data)
        return path

    return write


# ------------------------------------------------------------ PDF bombs


def test_too_many_pages_are_refused_before_reading_any(pdf_file, monkeypatch):
    path = pdf_file(_pdf(*[""] * 30))
    read = []
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a: read.append(1) or "")
    with pytest.raises(DocumentTooComplexError):
        extract_text(path, Settings(max_pdf_pages=10))
    assert read == []


def test_extraction_stops_as_soon_as_there_is_too_much_text(pdf_file, monkeypatch):
    path = pdf_file(_pdf(*["x"] * 20))
    read = []
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a: read.append(1) or "y" * 100)
    with pytest.raises(DocumentTooComplexError):
        extract_text(path, Settings(max_extracted_chars=250))
    assert len(read) == 3  # not all 20


def test_compressed_bomb_is_refused_by_the_api(client, settings, memory_documents):
    """A real bomb: the file is small, its text is not."""
    settings.max_extracted_chars = 5_000
    data = _pdf(*["boom " * 1_500] * 10, deflate=True)
    assert len(data) < 25_000  # small file, 75,000 characters of text
    files = {"file": ("bomb.pdf", io.BytesIO(data), "application/pdf")}
    res = client.post("/documents", files=files)
    assert res.status_code == 413, res.text
    assert res.json()["error"] == "document_too_complex"
    assert list(settings.upload_path.glob("*.pdf")) == []  # nothing left behind
    assert memory_documents == {}


def test_password_protected_pdf_is_refused(pdf_file):
    data = _pdf("secret", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(CorruptedFileError, match="password"):
        extract_text(pdf_file(data), Settings())


def test_unreadable_pdf_error_does_not_reveal_the_path(pdf_file):
    path = pdf_file(b"%PDF-1.4 garbage")
    with pytest.raises(CorruptedFileError) as err:
        extract_text(path, Settings())
    assert str(path.parent) not in err.value.detail


def test_characters_postgres_cannot_store_are_removed(pdf_file, monkeypatch):
    path = pdf_file(_pdf("x"))
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a: "a\x00b\ud800c")
    text = extract_text(path, Settings()).pages[0].text
    assert "\x00" not in text
    text.encode("utf-8")  # would raise on a lone surrogate


# ------------------------------------------------------------ file names


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("report.pdf", "report.pdf"),
        ("relazione è 漢字.pdf", "relazione è 漢字.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\thesis.pdf", "thesis.pdf"),
        ("a\r\nERROR fake log line.pdf", "aERROR fake log line.pdf"),
        ("invoice\u202efdp.exe", "invoicefdp.exe"),  # right-to-left override
        ("\x00\x01", "document.pdf"),
        ("folder/", "document.pdf"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_long_filename_is_cut_keeping_the_extension():
    name = sanitize_filename("a" * 5000 + ".pdf")
    assert len(name) == MAX_FILENAME_CHARS and name.endswith(".pdf")


def test_upload_returns_the_sanitized_name(client, memory_documents, monkeypatch):
    monkeypatch.setattr(upload, "index_stored_document", lambda document_id, settings: 0)
    files = {"file": ("../../evil.pdf", io.BytesIO(_pdf("x")), "application/pdf")}
    assert client.post("/documents", files=files).json()["filename"] == "evil.pdf"


# ------------------------------------------------------------ embeddings


class _FakeModel:
    def __init__(self):
        self.batch_sizes = []

    def embed(self, texts, batch_size):
        self.batch_sizes.append(batch_size)
        return [[1.0] * 384 for _ in texts]


def test_texts_are_embedded_in_batches(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(embeddings, "_load_fastembed", lambda *a: model)
    assert len(embeddings.embed_texts(["t"] * 100, Settings(embedding_batch_size=16))) == 100
    assert model.batch_sizes == [16]


def test_missing_backend_is_a_clean_503(client, monkeypatch):
    def missing(*_):
        raise ModuleNotFoundError("No module named 'sentence_transformers'")

    monkeypatch.setattr(embeddings, "_load_sentence_transformers", missing)
    with pytest.raises(EmbeddingUnavailableError):
        embeddings.embed_texts(["t"], Settings(embedding_backend="sentence-transformers"))

    monkeypatch.setattr(embeddings, "_load_fastembed", missing)
    res = client.get("/search", params={"q": "x"})
    assert res.status_code == 503
    assert res.json()["error"] == "embedding_unavailable"
    assert "sentence_transformers" not in res.text


# ------------------------------------------------------------ settings


@pytest.mark.parametrize(
    "bad",
    [
        {"max_upload_size_mb": 0},
        {"chunk_size_chars": 0},
        {"chunk_overlap_chars": -1},
        {"chunk_size_chars": 100, "chunk_overlap_chars": 100},
        {"ask_min_score": 1.5},
        {"ask_min_score": -0.1},
        {"environment": "staging"},
        {"max_pdf_pages": 0},
        {"llm_context_tokens": 2048, "llm_max_output_tokens": 2000},
        {"environment": "production", "database_url": "postgresql://postgres:ragpass@db/ragdb"},
    ],
)
def test_wrong_settings_stop_the_app_at_startup(bad):
    with pytest.raises(ValidationError):
        Settings(**bad)


def test_production_accepts_a_real_password():
    Settings(environment="production", database_url="postgresql://app:other@db/ragdb")
