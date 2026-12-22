"""PDF upload and processing endpoints.

Every endpoint is a plain `def`: the work (disk, PDF parsing, embeddings,
database) is blocking, so FastAPI must run it in a worker thread. In an
`async def` it would freeze the event loop, i.e. the whole server.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status

from app import db
from app.auth import User, current_user
from app.config import Settings, get_settings
from app.errors import DocumentNotFoundError
from app.logging_config import audit
from app.rate_limit import rate_limit
from app.schemas import (
    ChunkingResponse,
    ChunkOut,
    ErrorResponse,
    IndexResponse,
    UploadResponse,
)
from app.services.indexing import index_stored_document, load_chunks
from app.services.pii import mask_pii
from app.services.storage import validate_and_store, validate_document_id

logger = logging.getLogger("secure_rag")

router = APIRouter(prefix="/documents", tags=["documents"])


def _require_owned(document_id: str, user: User, settings: Settings) -> None:
    """404 unless the document exists AND belongs to `user`.

    A document of someone else gets the same error as a nonexistent one, so ids
    of other users' documents cannot be probed. A malformed id keeps its 400.
    """
    validate_document_id(document_id)
    if not db.document_owned_by(settings, document_id, user.id):
        raise DocumentNotFoundError(f"No document with id '{document_id}'.")


@router.post(
    "",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF document and index it",
    dependencies=[Depends(rate_limit("indexing"))],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        413: {"model": ErrorResponse, "description": "File too large, or too many pages / characters"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Empty, corrupted or unreadable PDF"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
        503: {"model": ErrorResponse, "description": "Database or embedding model unavailable"},
    },
)
def upload_document(
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File(description="The PDF file to upload.")],
) -> UploadResponse:
    """Receive a PDF, validate it, store it and index it.

    Validation and storage live in the `storage` service, indexing in the
    `indexing` service; here the router only orchestrates and builds the
    response. On problems, the services raise domain exceptions handled
    centrally in `errors.py`.

    The upload is atomic: if indexing fails, the stored file is deleted, so a
    document is never left on disk without its chunks or its ownership row.
    """
    stored = validate_and_store(file, settings)
    try:
        db.insert_document(settings, stored.document_id, user.id, stored.original_filename)
        chunks_indexed = index_stored_document(stored.document_id, settings)
    except BaseException as exc:
        audit(
            "upload_failed",
            level=logging.WARNING,
            user_id=user.id,
            document_id=stored.document_id,
            error=type(exc).__name__,
        )
        stored.path.unlink(missing_ok=True)
        # Also drop the ownership row and any chunks. If this cleanup fails too
        # (e.g. the DB is down), keep the ORIGINAL error: it is the useful one.
        try:
            db.delete_document(settings, stored.document_id)
        except Exception:
            logger.exception("Rollback of document %s failed", stored.document_id)
        raise

    audit(
        "upload",
        user_id=user.id,
        document_id=stored.document_id,
        size_bytes=stored.size_bytes,
        chunks=chunks_indexed,
    )
    return UploadResponse(
        document_id=stored.document_id,
        filename=stored.original_filename,
        size_bytes=stored.size_bytes,
        content_type=stored.content_type,
        chunks_indexed=chunks_indexed,
    )


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkingResponse,
    summary="Extract a document's text and split it into chunks",
    # "indexing", not "read": it parses the whole PDF again at every call.
    dependencies=[Depends(rate_limit("indexing"))],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document_id"},
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        404: {"model": ErrorResponse, "description": "Document not found (or not yours)"},
        422: {"model": ErrorResponse, "description": "Corrupted or unreadable PDF"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
    },
)
def get_document_chunks(
    document_id: str,
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChunkingResponse:
    """Given an already-uploaded document, extract the text and split it into chunks.

    A preview of what indexing would store with the CURRENT chunking settings,
    so it is computed from the PDF and not read from the database (which does
    not keep the character offsets either).
    """
    _require_owned(document_id, user, settings)
    extracted, chunks = load_chunks(document_id, settings)
    audit("document_read", user_id=user.id, document_id=document_id)

    return ChunkingResponse(
        document_id=document_id,
        page_count=extracted.page_count,
        chunk_count=len(chunks),
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
        chunks=[
            ChunkOut(
                index=c.index,
                text=mask_pii(c.text, settings),
                page_number=c.page_number,
                char_start=c.char_start,
                char_end=c.char_end,
            )
            for c in chunks
        ],
    )


@router.post(
    "/{document_id}/index",
    response_model=IndexResponse,
    summary="Re-index a document: extract, split, compute embeddings and store in the DB",
    dependencies=[Depends(rate_limit("indexing"))],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document_id"},
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        404: {"model": ErrorResponse, "description": "Document not found (or not yours)"},
        422: {"model": ErrorResponse, "description": "Corrupted or unreadable PDF"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
    },
)
def index_document(
    document_id: str,
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IndexResponse:
    """Re-run the ingestion pipeline for an already-uploaded document:

    text extraction -> chunking -> embeddings -> store in Postgres/pgvector.
    Upload already indexes automatically; this endpoint is for re-indexing
    (e.g. after changing the chunking settings). Re-indexing the same document
    replaces the previous chunks (idempotent).
    """
    _require_owned(document_id, user, settings)
    count = index_stored_document(document_id, settings)
    audit("reindex", user_id=user.id, document_id=document_id, chunks=count)

    return IndexResponse(
        document_id=document_id,
        chunks_indexed=count,
        embedding_model=settings.embedding_model_name,
    )
