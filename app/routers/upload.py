"""PDF upload and processing endpoints."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app import db
from app.auth import User, current_user
from app.config import Settings, get_settings
from app.errors import DocumentNotFoundError
from app.rate_limit import rate_limit
from app.schemas import (
    ChunkingResponse,
    ChunkOut,
    ErrorResponse,
    IndexResponse,
    UploadResponse,
)
from app.services.chunking import chunk_document
from app.services.extraction import extract_text
from app.services.indexing import index_stored_document
from app.services.storage import resolve_document_path, validate_and_store, validate_document_id

logger = logging.getLogger("secure_rag")

router = APIRouter(prefix="/documents", tags=["documents"])


async def _require_owned(document_id: str, user: User, settings: Settings) -> None:
    """404 unless the document exists AND belongs to `user`.

    A document of someone else gets the same error as a nonexistent one, so ids
    of other users' documents cannot be probed. A malformed id keeps its 400.
    """
    validate_document_id(document_id)
    if not await run_in_threadpool(db.document_owned_by, settings, document_id, user.id):
        raise DocumentNotFoundError(f"No document with id '{document_id}'.")


@router.post(
    "",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF document and index it",
    dependencies=[Depends(rate_limit("indexing"))],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Empty, corrupted or unreadable PDF"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
        500: {"model": ErrorResponse, "description": "Indexing failed (database or embeddings)"},
    },
)
async def upload_document(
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
    stored = await validate_and_store(file, settings)
    try:
        await run_in_threadpool(
            db.insert_document, settings, stored.document_id, user.id, stored.original_filename
        )
        # Indexing is blocking work (embeddings, database): run it in a worker
        # thread so the event loop keeps serving other requests meanwhile.
        chunks_indexed = await run_in_threadpool(
            index_stored_document, stored.document_id, settings
        )
    except BaseException:
        stored.path.unlink(missing_ok=True)
        # Also drop the ownership row and any chunks. If this cleanup fails too
        # (e.g. the DB is down), keep the ORIGINAL error: it is the useful one.
        try:
            await run_in_threadpool(db.delete_document, settings, stored.document_id)
        except Exception:
            logger.exception("Rollback of document %s failed", stored.document_id)
        raise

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
    dependencies=[Depends(rate_limit("read"))],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document_id"},
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        404: {"model": ErrorResponse, "description": "Document not found (or not yours)"},
        422: {"model": ErrorResponse, "description": "Corrupted or unreadable PDF"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
    },
)
async def get_document_chunks(
    document_id: str,
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChunkingResponse:
    """Given an already-uploaded document, extract the text and split it into chunks.

    For now the computation is done "on the fly" (we do not store the chunks):
    in Week 3 we store them in the database together with their embeddings.
    """
    await _require_owned(document_id, user, settings)
    path = resolve_document_path(document_id, settings)
    extracted = extract_text(path)
    chunks = chunk_document(
        document_id=document_id,
        extracted=extracted,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
    )

    return ChunkingResponse(
        document_id=document_id,
        page_count=extracted.page_count,
        chunk_count=len(chunks),
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
        chunks=[
            ChunkOut(
                index=c.index,
                text=c.text,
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
async def index_document(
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
    await _require_owned(document_id, user, settings)
    count = await run_in_threadpool(index_stored_document, document_id, settings)

    return IndexResponse(
        document_id=document_id,
        chunks_indexed=count,
        embedding_model=settings.embedding_model_name,
    )
