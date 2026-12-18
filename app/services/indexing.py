"""Indexing of a stored document (Week 5).

Shared by `POST /documents` (automatic indexing on upload), `POST
/documents/{document_id}/index` (re-indexing) and `GET .../chunks` (preview):
text extraction -> chunking -> embeddings -> store in Postgres/pgvector.
"""

from __future__ import annotations

from app import db
from app.config import Settings
from app.services.chunking import Chunk, chunk_document
from app.services.embeddings import embed_texts
from app.services.extraction import ExtractedDocument, extract_text
from app.services.storage import resolve_document_path


def load_chunks(document_id: str, settings: Settings) -> tuple[ExtractedDocument, list[Chunk]]:
    """Extract and split an already-stored PDF, within the configured limits."""
    path = resolve_document_path(document_id, settings)
    extracted = extract_text(path, settings)
    chunks = chunk_document(
        document_id=document_id,
        extracted=extracted,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
        max_chunks=settings.max_chunks_per_document,
    )
    return extracted, chunks


def index_stored_document(document_id: str, settings: Settings) -> int:
    """Index an already-stored PDF and return the number of chunks saved.

    Re-indexing the same document replaces the previous chunks (idempotent).
    A PDF without text yields 0 chunks: that is not an error.
    """
    _, chunks = load_chunks(document_id, settings)
    vectors = embed_texts([c.text for c in chunks], settings)
    rows = [(c.index, c.page_number, c.text, vec) for c, vec in zip(chunks, vectors)]
    return db.replace_document_chunks(settings, document_id, rows)
