"""Access to the Postgres + pgvector vector database (Week 3).

Everything related to the DB lives here: schema creation, insertion of chunks
with their embeddings, and similarity search.

Key pgvector concepts:
- the `vector(N)` type stores a vector of N numbers (N = 384 for us);
- the `<=>` operator computes the **cosine distance** between two vectors;
- `1 - (a <=> b)` is therefore the **cosine similarity** (1 = identical, 0 = orthogonal).

Driver: pg8000 (pure Python). It speaks the Postgres wire protocol without any
compiled DLL, so OS policies that block unsigned native code (e.g. Windows
Smart App Control blocking psycopg's binary build) cannot stop it.
We use its "native" API: named parameters (`:name`) and explicit transactions.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import unquote, urlparse

import numpy as np
from pg8000.native import Connection
from pgvector.pg8000 import register_vector

from app.config import Settings


@dataclass
class SearchHit:
    document_id: str
    chunk_index: int
    page_number: int
    text: str
    score: float  # cosine similarity (higher = more relevant)


def connection_params(database_url: str) -> dict:
    """Turn `postgresql://user:pass@host:port/db` into pg8000 keyword arguments.

    pg8000 does not accept a URL, so we parse it ourselves. `unquote` handles
    passwords with special characters written URL-encoded (e.g. `%40` for `@`).
    """
    url = urlparse(database_url)
    if url.scheme not in ("postgresql", "postgres"):
        raise ValueError(f"DATABASE_URL must start with postgresql://, got {url.scheme!r}")
    return {
        "user": unquote(url.username or "postgres"),
        "password": unquote(url.password) if url.password else None,
        "host": url.hostname or "localhost",
        "port": url.port or 5432,
        "database": url.path.lstrip("/") or None,
    }


def connect(settings: Settings, *, vectors: bool = True) -> Connection:
    """Open a connection; `timeout` bounds both connecting and every query.

    With `vectors=True` the `vector` type is registered, so numpy arrays can be
    sent as parameters. That needs the extension to exist (see `init_schema`).
    """
    conn = Connection(
        **connection_params(settings.database_url),
        timeout=settings.db_connect_timeout_s,
    )
    if vectors:
        register_vector(conn)
    return conn


@contextmanager
def _transaction(conn: Connection) -> Iterator[Connection]:
    """All statements inside succeed together or none does (atomicity).

    pg8000's native API is in autocommit mode: each `run` is its own
    transaction. Here we open one explicitly and commit or roll back.
    """
    conn.run("START TRANSACTION")
    try:
        yield conn
    except BaseException:
        conn.run("ROLLBACK")
        raise
    conn.run("COMMIT")


def init_schema(settings: Settings) -> None:
    """Create the extension, the users/documents/chunks tables and the similarity index.

    Idempotent: it can be called any number of times (IF NOT EXISTS).
    """
    conn = connect(settings, vectors=False)
    try:
        conn.run("CREATE EXTENSION IF NOT EXISTS vector")
        with _transaction(conn):
            # Week 5: who owns what. Only the SHA-256 hash of the API key is stored.
            conn.run(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id            BIGSERIAL PRIMARY KEY,
                    username      TEXT UNIQUE NOT NULL,
                    api_key_hash  TEXT UNIQUE NOT NULL,
                    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.run(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id  TEXT PRIMARY KEY,
                    owner_id     BIGINT NOT NULL REFERENCES users(id),
                    filename     TEXT NOT NULL,
                    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            # No foreign key from chunks to documents on purpose: chunks indexed
            # before Week 5 have no document row. Search joins on documents, so
            # those orphans are simply invisible (fail closed).
            conn.run(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id           BIGSERIAL PRIMARY KEY,
                    document_id  TEXT NOT NULL,
                    chunk_index  INT  NOT NULL,
                    page_number  INT  NOT NULL,
                    text         TEXT NOT NULL,
                    embedding    vector({int(settings.embedding_dim)}) NOT NULL,
                    UNIQUE (document_id, chunk_index)
                )
                """
            )
            # HNSW index for fast (approximate) similarity searches.
            conn.run(
                """
                CREATE INDEX IF NOT EXISTS chunks_embedding_idx
                ON chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
    finally:
        conn.close()


def replace_document_chunks(
    settings: Settings,
    document_id: str,
    rows: list[tuple[int, int, str, np.ndarray]],
) -> int:
    """Replace a document's chunks (delete first, then insert) in ONE transaction.

    `rows` = list of (chunk_index, page_number, text, embedding).
    Deleting first makes the operation repeatable without duplicates
    (idempotency); the transaction guarantees a failure halfway leaves the old
    chunks in place instead of a half-indexed document.
    """
    conn = connect(settings)
    try:
        with _transaction(conn):
            conn.run("DELETE FROM chunks WHERE document_id = :doc", doc=document_id)
            # Prepared statement: Postgres parses/plans the INSERT once and we
            # only send the values for each row.
            insert = conn.prepare(
                """
                INSERT INTO chunks (document_id, chunk_index, page_number, text, embedding)
                VALUES (:doc, :idx, :page, :text, CAST(:emb AS vector))
                """
            )
            try:
                for idx, page, text, emb in rows:
                    insert.run(doc=document_id, idx=idx, page=page, text=text, emb=emb)
            finally:
                insert.close()
        return len(rows)
    finally:
        conn.close()


def create_user(settings: Settings, username: str, api_key_hash: str) -> int:
    """Insert a user and return its id. Raises on a duplicate username."""
    conn = connect(settings, vectors=False)
    try:
        rows = conn.run(
            "INSERT INTO users (username, api_key_hash) VALUES (:u, :h) RETURNING id",
            u=username,
            h=api_key_hash,
        )
        return rows[0][0]
    finally:
        conn.close()


def get_user_by_key_hash(settings: Settings, api_key_hash: str) -> tuple[int, str] | None:
    """Return (id, username) of the user owning this key hash, or None."""
    conn = connect(settings, vectors=False)
    try:
        rows = conn.run(
            "SELECT id, username FROM users WHERE api_key_hash = :h", h=api_key_hash
        )
        return (rows[0][0], rows[0][1]) if rows else None
    finally:
        conn.close()


def insert_document(settings: Settings, document_id: str, owner_id: int, filename: str) -> None:
    """Record who owns a stored document."""
    conn = connect(settings, vectors=False)
    try:
        conn.run(
            "INSERT INTO documents (document_id, owner_id, filename) VALUES (:d, :o, :f)",
            d=document_id,
            o=owner_id,
            f=filename,
        )
    finally:
        conn.close()


def document_owned_by(settings: Settings, document_id: str, owner_id: int) -> bool:
    """True only if the document exists AND belongs to this user."""
    conn = connect(settings, vectors=False)
    try:
        rows = conn.run(
            "SELECT 1 FROM documents WHERE document_id = :d AND owner_id = :o",
            d=document_id,
            o=owner_id,
        )
        return bool(rows)
    finally:
        conn.close()


def delete_document(settings: Settings, document_id: str) -> None:
    """Remove a document's chunks and its ownership row (upload rollback, test cleanup)."""
    conn = connect(settings, vectors=False)
    try:
        with _transaction(conn):
            conn.run("DELETE FROM chunks WHERE document_id = :doc", doc=document_id)
            conn.run("DELETE FROM documents WHERE document_id = :doc", doc=document_id)
    finally:
        conn.close()


def search_similar(
    settings: Settings,
    query_embedding: np.ndarray,
    top_k: int,
    *,
    owner_id: int,
) -> list[SearchHit]:
    """Return the `top_k` chunks most similar to the question's vector,
    among the documents owned by `owner_id`.

    `owner_id` is keyword-only with no default, so a caller cannot forget it.
    The filter lives here (not in the routers) so every path to the data is
    covered. Documents without an owner row never match the JOIN.

    Limitation: the HNSW index is scanned first and the owner filter applied
    afterwards, so with many users a query can return fewer than `top_k` rows.
    """
    conn = connect(settings)
    try:
        rows = conn.run(
            """
            SELECT c.document_id, c.chunk_index, c.page_number, c.text,
                   1 - (c.embedding <=> CAST(:q AS vector)) AS score
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE d.owner_id = :owner
            ORDER BY c.embedding <=> CAST(:q AS vector)
            LIMIT :k
            """,
            q=query_embedding,
            k=top_k,
            owner=owner_id,
        )
        return [
            SearchHit(
                document_id=r[0],
                chunk_index=r[1],
                page_number=r[2],
                text=r[3],
                score=float(r[4]),
            )
            for r in rows
        ]
    finally:
        conn.close()
