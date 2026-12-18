"""Domain exceptions and centralized error handling.

Idea: the rest of the code raises *domain* exceptions (e.g. FileTooLargeError)
without worrying about HTTP. Here we translate them into consistent JSON
responses. This keeps the business logic clean and the error format uniform.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import ErrorResponse

logger = logging.getLogger("secure_rag")


class AppError(Exception):
    """Base application exception.

    `code` is a stable, machine-readable identifier (clients rely on it);
    `detail` is the human-readable message; `http_status` is the HTTP status to use.
    """

    code: str = "app_error"
    http_status: int = status.HTTP_400_BAD_REQUEST
    # Optional extra HTTP headers for the response (e.g. Retry-After).
    headers: dict[str, str] | None = None

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


class InvalidFileTypeError(AppError):
    code = "invalid_file_type"
    http_status = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE


class FileTooLargeError(AppError):
    code = "file_too_large"
    http_status = 413  # Content Too Large


class EmptyFileError(AppError):
    code = "empty_file"
    http_status = 422  # Unprocessable Content


class CorruptedFileError(AppError):
    code = "corrupted_file"
    http_status = 422  # Unprocessable Content


class DocumentNotFoundError(AppError):
    code = "document_not_found"
    http_status = status.HTTP_404_NOT_FOUND


class InvalidDocumentIdError(AppError):
    code = "invalid_document_id"
    http_status = status.HTTP_400_BAD_REQUEST


class AuthenticationError(AppError):
    """Missing or unknown API key. The same generic message is used in both
    cases, so a caller cannot tell "no key" from "wrong key"."""

    code = "unauthorized"
    http_status = status.HTTP_401_UNAUTHORIZED


class RateLimitedError(AppError):
    """The user exceeded their per-minute quota. `Retry-After` tells a
    well-behaved client how many seconds to wait."""

    code = "rate_limited"
    http_status = status.HTTP_429_TOO_MANY_REQUESTS

    def __init__(self, detail: str, retry_after: int):
        super().__init__(detail)
        self.headers = {"Retry-After": str(retry_after)}


class DocumentTooComplexError(AppError):
    """A small file that expands into too many pages, characters or chunks
    (a "PDF bomb"). The limits are in Settings."""

    code = "document_too_complex"
    http_status = 413  # Content Too Large


class DatabaseUnavailableError(AppError):
    """Postgres cannot be reached, or every pooled connection is busy."""

    code = "database_unavailable"
    http_status = status.HTTP_503_SERVICE_UNAVAILABLE


class EmbeddingUnavailableError(AppError):
    """The embedding model cannot be loaded (library missing or blocked,
    download failed)."""

    code = "embedding_unavailable"
    http_status = status.HTTP_503_SERVICE_UNAVAILABLE


class LLMUnavailableError(AppError):
    """The language model could not produce an answer (not running, missing
    model, timeout). 503 = a dependency of ours is temporarily unavailable."""

    code = "llm_unavailable"
    http_status = status.HTTP_503_SERVICE_UNAVAILABLE


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the exception handlers to the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        payload = ErrorResponse(error=exc.code, detail=exc.detail)
        return JSONResponse(
            status_code=exc.http_status, content=payload.model_dump(), headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # E.g. the `file` field is missing entirely from the form.
        # `loc` says WHICH field failed (e.g. "query.top_k"). We never echo
        # e["input"]: it is whatever the client sent.
        problems = (
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        payload = ErrorResponse(
            error="validation_error",
            detail="Invalid request: " + "; ".join(problems),
        )
        return JSONResponse(
            status_code=422,  # Unprocessable Content
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Safety net: any unexpected error becomes a clean 500, without exposing
        # the stack trace to the user. The full traceback goes to OUR log:
        # otherwise the error would be invisible to everybody.
        logger.error(
            "Unhandled error on %s %s", request.method, request.url.path, exc_info=exc
        )
        payload = ErrorResponse(
            error="internal_error",
            detail="An internal error occurred. Please try again later.",
        )
        return JSONResponse(status_code=500, content=payload.model_dump())
