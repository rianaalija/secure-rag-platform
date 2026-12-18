"""Generating embeddings (Week 3).

An *embedding* turns a text into a vector of numbers that captures its meaning:
texts with similar meaning produce nearby vectors. This is what makes "semantic"
search possible (by meaning, not by exact words).

We use the `all-MiniLM-L6-v2` model: small, fast, runs on CPU and produces
384-dimensional vectors.

Two interchangeable backends run the same model (chosen with EMBEDDING_BACKEND):
- "fastembed" (default): runs the model with ONNX Runtime. Light, no PyTorch,
  works on Windows machines where Smart App Control blocks PyTorch's DLLs.
- "sentence-transformers": runs the model with PyTorch.

The rest of the app only calls `embed_texts` / `embed_query`, so switching
backend never touches the routers or the database. Documents never leave the
machine with either backend.

Technical notes:
- the model is loaded ONCE (it is expensive) and reused;
- vectors are normalized to unit length, which makes the cosine distance
  stable and comparable;
- documents and questions MUST be embedded with the same model, otherwise
  their vectors are not comparable (changing model means re-indexing).
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from app.config import Settings
from app.errors import EmbeddingUnavailableError

logger = logging.getLogger("secure_rag")

SUPPORTED_BACKENDS = ("fastembed", "sentence-transformers")


@lru_cache(maxsize=2)
def _load_fastembed(model_name: str, cache_dir: str):
    # Local import: the app can be imported (and most tests run) without
    # loading the model library.
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


@lru_cache(maxsize=2)
def _load_sentence_transformers(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _load_model(settings: Settings):
    """Load (or reuse) the configured model.

    Loading can fail for reasons the client cannot fix: library not installed,
    DLL blocked by the OS, model download failed. That is a clean 503 with the
    cause in our log, not a generic 500.
    """
    backend = settings.embedding_backend
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown EMBEDDING_BACKEND {backend!r}; use one of {SUPPORTED_BACKENDS}"
        )
    try:
        if backend == "fastembed":
            return _load_fastembed(settings.embedding_model_name, settings.embedding_cache_dir)
        return _load_sentence_transformers(settings.embedding_model_name)
    except Exception as exc:
        logger.error("Cannot load the embedding model (backend %s)", backend, exc_info=exc)
        raise EmbeddingUnavailableError("The embedding model is not available.") from exc


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid division by zero on an all-zero vector
    return vectors / norms


def embed_texts(texts: list[str], settings: Settings) -> list[np.ndarray]:
    """Turn a list of texts into a list of unit-length float32 vectors."""
    texts = list(texts)
    if not texts:
        return []

    model = _load_model(settings)
    # Both libraries split the input into batches: only `batch` texts are in the
    # model at once, whatever the size of the document.
    batch = settings.embedding_batch_size
    if settings.embedding_backend == "fastembed":
        matrix = np.array(list(model.embed(texts, batch_size=batch)), dtype=np.float32)
    else:
        matrix = np.asarray(
            model.encode(texts, batch_size=batch, convert_to_numpy=True), dtype=np.float32
        )

    if matrix.shape[1] != settings.embedding_dim:
        # A model with a different size would not fit the vector(N) DB column.
        raise ValueError(
            f"Model produced {matrix.shape[1]}-dim vectors, "
            f"but EMBEDDING_DIM is {settings.embedding_dim}"
        )

    return list(_normalize(matrix))


def embed_query(text: str, settings: Settings) -> np.ndarray:
    """Convenience: embedding of a single text (the user's question)."""
    return embed_texts([text], settings)[0]
