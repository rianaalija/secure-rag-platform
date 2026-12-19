"""Centralized application configuration.

Values are read from environment variables (or from a `.env` file).
Using pydantic-settings means the config is validated and typed: if you set
MAX_UPLOAD_SIZE_MB="abc" the app refuses to start instead of breaking at runtime.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Password of the development database in docker-compose.yml (public on GitHub).
_DEV_DB_PASSWORD = "ragpass"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Upload limits
    max_upload_size_mb: int = Field(default=25, ge=1)
    upload_dir: str = "uploads"
    environment: Literal["development", "test", "production"] = "development"

    # Limits on what a PDF may EXPAND to. A few compressed KB can contain
    # thousands of pages or many MB of text (a "PDF bomb").
    max_pdf_pages: int = Field(default=2000, ge=1)
    max_extracted_chars: int = Field(default=5_000_000, ge=1)
    max_chunks_per_document: int = Field(default=10_000, ge=1)

    # Chunking parameters (Week 2).
    # chunk_size = roughly how many characters per block.
    # chunk_overlap = how many characters are repeated between consecutive blocks,
    #   so a sentence sitting across two chunks is not lost during retrieval.
    chunk_size_chars: int = Field(default=1000, gt=0)
    chunk_overlap_chars: int = Field(default=200, ge=0)

    # Vector database and embeddings (Week 3).
    # Connection URL for Postgres+pgvector (see docker-compose.yml).
    database_url: str = "postgresql://postgres:ragpass@localhost:5433/ragdb"
    # Seconds to wait for the DB before giving up. Without a limit, an
    # unreachable DB makes startup (and every DB request) hang forever.
    db_connect_timeout_s: int = Field(default=5, ge=1)
    # Seconds a single query may run. Separate from the connect timeout: storing
    # a large document legitimately takes longer than opening a connection.
    db_query_timeout_s: int = Field(default=60, ge=1)
    # Connections kept open and shared between requests (per process).
    db_pool_size: int = Field(default=10, ge=1)
    # Create missing tables at startup. Disable it when the schema is managed
    # separately (scripts/init_db.py) with a more privileged database user.
    db_auto_init: bool = True
    # Which library runs the embedding model (see app/services/embeddings.py).
    # "fastembed" uses ONNX Runtime (no PyTorch); "sentence-transformers" uses PyTorch.
    embedding_backend: Literal["fastembed", "sentence-transformers"] = "fastembed"
    # Embedding model. all-MiniLM-L6-v2: small, fast, 384 dimensions.
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, ge=1)
    # How many texts the model processes at a time: bounds the memory needed.
    embedding_batch_size: int = Field(default=32, ge=1)
    # Load the model at startup instead of during the first request.
    embedding_warmup: bool = False
    # Where fastembed stores the downloaded model (git-ignored). Kept inside the
    # project so the OS does not wipe it like it can with the temp folder.
    embedding_cache_dir: str = ".cache/fastembed"
    # Default number of chunks returned by a search.
    search_top_k: int = Field(default=5, ge=1)

    # LLM that writes the answers (Week 4). Runs locally through Ollama.
    llm_backend: Literal["ollama"] = "ollama"
    # Any model pulled with `ollama pull <name>`; changing it needs no re-indexing.
    llm_model: str = "qwen3-vl:2b-instruct"
    ollama_base_url: str = "http://127.0.0.1:11434"
    # 0 = always pick the most likely word: steadier, less "creative" answers.
    llm_temperature: float = 0.0
    # Context window we ask Ollama for (question + sources + answer, in tokens).
    llm_context_tokens: int = Field(default=8192, ge=2048)
    # Part of the window reserved for the answer (also its maximum length).
    llm_max_output_tokens: int = Field(default=1024, ge=1)
    # Seconds to wait for an answer; a local model on CPU can be slow.
    llm_timeout_s: float = Field(default=120.0, gt=0)
    # How many chunks the /ask endpoint gives the LLM.
    ask_top_k: int = Field(default=5, ge=1)
    # Chunks scoring below this cosine similarity are not given to the LLM.
    # If none is left, /ask answers "I don't know" without calling the LLM.
    ask_min_score: float = Field(default=0.2, ge=0.0, le=1.0)
    # An answer that cites no valid source is always returned with
    # status="unverified" and answered=false. With this flag its text is also
    # replaced by the refusal (fail closed).
    ask_fail_closed: bool = False
    # IBANs, cards and tax codes are always hidden from the results. With this
    # flag, emails and phone numbers are too.
    pii_mask_contacts: bool = False

    # Rate limits, requests per user per minute (Week 5, see app/rate_limit.py).
    # "Heavy" = endpoints that run the LLM or the embedding model (/ask, upload,
    # re-index); "default" = the lighter read endpoints (search, chunks).
    rate_limit_heavy_per_minute: int = Field(default=10, ge=1)
    rate_limit_default_per_minute: int = Field(default=60, ge=1)
    # Failed authentications per IP address per minute, before the IP is refused
    # without even querying the database.
    rate_limit_auth_failures_per_minute: int = Field(default=20, ge=1)

    # Whitelist of allowed types. We do not trust the file extension:
    # we check both the declared content-type and the real "magic bytes".
    allowed_content_types: tuple[str, ...] = ("application/pdf",)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        """Rules that involve more than one value. Failing here stops the app at
        startup, instead of breaking on the first request."""
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_SIZE_CHARS")
        if self.llm_max_output_tokens > self.llm_context_tokens // 2:
            raise ValueError("LLM_MAX_OUTPUT_TOKENS must be at most half of LLM_CONTEXT_TOKENS")
        if (
            self.environment == "production"
            and urlparse(self.database_url).password == _DEV_DB_PASSWORD
        ):
            raise ValueError(
                "Refusing to start in production with the development database password: "
                "set DATABASE_URL"
            )
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    """Return a single (cached) Settings instance.

    Used as a FastAPI dependency, so tests can override it.
    """
    return Settings()
