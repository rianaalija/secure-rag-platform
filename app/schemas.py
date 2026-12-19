"""Pydantic models for the API responses.

Defining explicit schemas serves two purposes:
1. correct automatic documentation (OpenAPI / Swagger);
2. a stable contract towards the frontend / other services.
"""

from typing import Literal

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response after a successful upload."""

    document_id: str = Field(..., description="Unique identifier of the stored document.")
    filename: str = Field(..., description="Original name of the uploaded file.")
    size_bytes: int = Field(..., description="File size in bytes.")
    content_type: str = Field(..., description="Verified MIME type of the file.")
    chunks_indexed: int = Field(
        ..., description="Number of chunks indexed (0 for a PDF without text)."
    )
    message: str = Field(default="Upload completed successfully.")


class ErrorResponse(BaseModel):
    """Standard shape of every error returned by the API."""

    error: str = Field(..., description="Machine-readable error code, e.g. 'file_too_large'.")
    detail: str = Field(..., description="Human-readable message.")


class ChunkOut(BaseModel):
    """A single text block extracted from the document."""

    index: int = Field(..., description="Position of the chunk in the document (0, 1, 2, ...).")
    text: str = Field(..., description="The text of the block.")
    page_number: int = Field(..., description="PDF page it comes from (1-based).")
    char_start: int = Field(..., description="Start offset of the block within the page.")
    char_end: int = Field(..., description="End offset of the block within the page.")


class ChunkingResponse(BaseModel):
    """Result of splitting a document into chunks."""

    document_id: str
    page_count: int = Field(..., description="Number of pages in the PDF.")
    chunk_count: int = Field(..., description="Total number of chunks produced.")
    chunk_size_chars: int
    chunk_overlap_chars: int
    chunks: list[ChunkOut]


class IndexResponse(BaseModel):
    """Outcome of indexing a document (chunks + embeddings stored)."""

    document_id: str
    chunks_indexed: int = Field(..., description="Number of chunks saved in the DB.")
    embedding_model: str
    message: str = "Document indexed successfully."


class SearchHitOut(BaseModel):
    """A single semantic-search result."""

    document_id: str
    chunk_index: int
    page_number: int
    text: str
    score: float = Field(..., description="Cosine similarity (1 = most relevant).")


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHitOut]


class AskRequest(BaseModel):
    """A question for the RAG pipeline (Week 4)."""

    question: str = Field(..., min_length=1, max_length=1000, description="The question to answer.")
    top_k: int | None = Field(
        default=None, ge=1, le=20, description="How many chunks to give the LLM (default from config)."
    )


class CitationOut(BaseModel):
    """A source the answer cites, resolved from the database (not from the model's text)."""

    source: int = Field(..., description="The [n] marker used in the answer.")
    document_id: str
    page_number: int
    chunk_index: int
    score: float = Field(..., description="Retrieval similarity of this chunk.")
    snippet: str = Field(..., description="Beginning of the cited chunk.")


class AskResponse(BaseModel):
    question: str
    answer: str
    answered: bool = Field(..., description="True only when status is 'answered'.")
    status: Literal["answered", "unverified", "refused"] = Field(
        ...,
        description=(
            "answered: cites at least one real source. unverified: the model answered "
            "without citing any, do not trust it. refused: not in the documents."
        ),
    )
    citations: list[CitationOut]
    invalid_citations: list[int] = Field(
        ..., description="[n] markers in the answer that match no source (a warning sign)."
    )
    model: str | None = Field(..., description="LLM used; null if no LLM call was needed.")
    sources_given: int = Field(..., description="How many chunks the LLM received.")
    suspicious_sources: list[int] = Field(
        ...,
        description=(
            "Sources that contained instructions for the model. They were removed, "
            "but do not trust that document blindly."
        ),
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    environment: str


class ReadinessResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    database: Literal["ok", "unavailable"]
