"""Application entry point for the FastAPI app.

Here we wire the pieces together:
- create the app,
- on startup, prepare the database schema (table + pgvector extension),
- register the centralized error handlers,
- mount the routers,
- expose a health-check endpoint.

Run locally (start the DB first: `docker compose up -d`):
    uvicorn app.main:app --reload

Interactive docs once running:
    http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app import db
from app.auth import client_ip, ip_limiter
from app.config import get_settings
from app.errors import (
    DatabaseUnavailableError,
    EmbeddingUnavailableError,
    RateLimitedError,
    register_exception_handlers,
)
from app.logging_config import configure_logging
from app.routers import ask, search, upload
from app.schemas import HealthResponse, ReadinessResponse
from app.services import embeddings, llm

logger = logging.getLogger("secure_rag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code run at startup and shutdown.

    On startup we prepare the DB schema. If the database is unreachable (e.g. you
    forgot `docker compose up -d`), we do not crash the app: we log a warning and
    the endpoints that use the DB answer 503 until it is up.

    Any OTHER database error (wrong password, missing permissions, a different
    embedding model) will not fix itself: we let it stop the startup, where it is
    visible, instead of failing later on every request.
    """
    configure_logging()
    settings = get_settings()
    try:
        if settings.db_auto_init:
            db.init_schema(settings)
        else:
            db.check_schema(settings)
        logger.info("Database schema ready.")
    except DatabaseUnavailableError:
        logger.warning("Database unreachable at startup: is `docker compose up -d` running?")

    if settings.embedding_warmup:
        try:
            embeddings.embed_query("warmup", settings)
        except EmbeddingUnavailableError:
            pass  # already logged; the endpoints that need it will answer 503

    yield
    llm.close_client()
    db.close_pools()


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Secure RAG Intelligence Platform",
        description=(
            "API for PDF upload, chunking, embeddings, semantic search and "
            "question answering with a local LLM (Weeks 1-4)."
        ),
        version="0.4.0",
        lifespan=lifespan,
    )

    register_exception_handlers(app)
    app.include_router(upload.router)
    app.include_router(search.router)
    app.include_router(ask.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Liveness: the process is up. Says nothing about its dependencies, so
        an orchestrator does not restart the app because the DATABASE is down."""
        return HealthResponse(environment=settings.environment)

    @app.get(
        "/health/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse, "description": "Database unavailable"}},
        tags=["system"],
    )
    def ready(request: Request, response: Response) -> ReadinessResponse:
        """Readiness: can we serve requests? Checks the database."""
        # No key needed, but it costs a query: limited per IP.
        retry_after = ip_limiter.check(
            client_ip(request), "ready", settings.rate_limit_default_per_minute
        )
        if retry_after:
            raise RateLimitedError("Too many requests.", retry_after=retry_after)
        if db.is_ready(settings):
            return ReadinessResponse(status="ok", database="ok")
        response.status_code = 503
        return ReadinessResponse(status="unavailable", database="unavailable")

    return app


app = create_app()
