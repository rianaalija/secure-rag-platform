"""Centralized application configuration.

Values are read from environment variables (or from a `.env` file).
Using pydantic-settings means the config is validated and typed: if you set
MAX_UPLOAD_SIZE_MB="abc" the app refuses to start instead of breaking at runtime.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Upload limits
    max_upload_size_mb: int = 25
    upload_dir: str = "uploads"
    environment: str = "development"

    # Chunking parameters (Week 2).
    # chunk_size = roughly how many characters per block.
    # chunk_overlap = how many characters are repeated between consecutive blocks,
    #   so a sentence sitting across two chunks is not lost during retrieval.
    chunk_size_chars: int = 1000
    chunk_overlap_chars: int = 200

    # Vector database and embeddings (Week 3).
    # Connection URL for Postgres+pgvector (see docker-compose.yml).
    database_url: str = "postgresql://postgres:ragpass@localhost:5433/ragdb"
    # Seconds to wait for the DB before giving up. Without a limit, an
    # unreachable DB makes startup (and every DB request) hang forever.
    db_connect_timeout_s: int = 5
    # Which library runs the embedding model (see app/services/embeddings.py).
    # "fastembed" uses ONNX Runtime (no PyTorch); "sentence-transformers" uses PyTorch.
    embedding_backend: Literal["fastembed", "sentence-transformers"] = "fastembed"
    # Embedding model. all-MiniLM-L6-v2: small, fast, 384 dimensions.
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    # Where fastembed stores the downloaded model (git-ignored). Kept inside the
    # project so the OS does not wipe it like it can with the temp folder.
    embedding_cache_dir: str = ".cache/fastembed"
    # Default number of chunks returned by a search.
    search_top_k: int = 5

    # LLM that writes the answers (Week 4). Runs locally through Ollama.
    llm_backend: Literal["ollama"] = "ollama"
    # Any model pulled with `ollama pull <name>`; changing it needs no re-indexing.
    llm_model: str = "qwen3-vl:2b-instruct"
    ollama_base_url: str = "http://127.0.0.1:11434"
    # 0 = always pick the most likely word: steadier, less "creative" answers.
    llm_temperature: float = 0.0
    # Context window we ask Ollama for (question + sources + answer, in tokens).
    llm_context_tokens: int = 8192
    # Seconds to wait for an answer; a local model on CPU can be slow.
    llm_timeout_s: float = 120.0
    # How many chunks the /ask endpoint gives the LLM.
    ask_top_k: int = 5
    # Chunks scoring below this cosine similarity are not given to the LLM.
    # If none is left, /ask answers "I don't know" without calling the LLM.
    ask_min_score: float = 0.2

    # Rate limits, requests per user per minute (Week 5, see app/rate_limit.py).
    # "Heavy" = endpoints that run the LLM or the embedding model (/ask, upload,
    # re-index); "default" = the lighter read endpoints (search, chunks).
    rate_limit_heavy_per_minute: int = Field(default=10, ge=1)
    rate_limit_default_per_minute: int = Field(default=60, ge=1)

    # Whitelist of allowed types. We do not trust the file extension:
    # we check both the declared content-type and the real "magic bytes".
    allowed_content_types: tuple[str, ...] = ("application/pdf",)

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
