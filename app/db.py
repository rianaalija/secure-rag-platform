"""Access to the Postgres + pgvector vector database (Week 3).

Everything related to the DB lives here: schema creation, insertion of chunks
with their embeddings, and similarity search.

Search is HYBRID: by meaning (pgvector) and by exact words (PostgreSQL full-text
search), see `search_similar`.

Key pgvector concepts:
- the `vector(N)` type stores a vector of N numbers (N = 384 for us);
- the `<=>` operator computes the **cosine distance** between two vectors;
- `1 - (a <=> b)` is therefore the **cosine similarity** (1 = identical, 0 = orthogonal).

Driver: pg8000 (pure Python). It speaks the Postgres wire protocol without any
compiled DLL, so OS policies that block unsigned native code (e.g. Windows
Smart App Control blocking psycopg's binary build) cannot stop it.
We use its "native" API: named parameters (`:name`) and explicit transactions.

Connections are POOLED: opening one costs a TCP handshake, a login and the
lookup of the `vector` type, so we open a few and reuse them. `connection()`
borrows one and gives it back.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import unquote, urlparse

import numpy as np
from pg8000.native import Connection, DatabaseError, InterfaceError
from pgvector.pg8000 import register_vector

from app.config import Settings
from app.errors import DatabaseUnavailableError
from app.logging_config import audit

logger = logging.getLogger("secure_rag")

# Key of the Postgres advisory lock that serializes schema creation.
_SCHEMA_LOCK = 727_001
# Candidates taken from EACH of the two searches before merging them.
_CANDIDATES = 40
# Constant of reciprocal rank fusion (see `search_similar`); 60 is the usual value.
_RRF_K = 60
# Chunks sent to Postgres per INSERT.
_INSERT_BATCH = 200
# SQLSTATEs meaning "try later", not "wrong configuration": too many
# connections, server shutting down or starting up.
_TEMPORARY_SQLSTATES = {"53300", "57P01", "57P02", "57P03"}


class SchemaMismatchError(RuntimeError):
    """The database was built with a different embedding model or vector size."""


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


def sqlstate(exc: DatabaseError) -> str | None:
    """The 5-character Postgres error code (pg8000 stores it under "C")."""
    info = exc.args[0] if exc.args else None
    return info.get("C") if isinstance(info, dict) else None


def _is_outage(exc: BaseException) -> bool:
    """Is the database unreachable, as opposed to refusing what we asked?"""
    if isinstance(exc, DatabaseError):
        return sqlstate(exc) in _TEMPORARY_SQLSTATES
    return isinstance(exc, (InterfaceError, OSError))


def _unavailable(exc: BaseException) -> DatabaseUnavailableError:
    audit("db_error", level=logging.ERROR, error=type(exc).__name__, detail=str(exc))
    return DatabaseUnavailableError("The database is unavailable. Please try again later.")


def connect(settings: Settings, *, vectors: bool = True) -> Connection:
    """Open a NEW connection (the pool calls this; so do schema setup and tests).

    Raises DatabaseUnavailableError when Postgres cannot be reached. Wrong
    credentials are a configuration mistake: they stay a DatabaseError.

    With `vectors=True` the `vector` type is registered, so numpy arrays can be
    sent as parameters. That needs the extension to exist (see `init_schema`).
    """
    params = connection_params(settings.database_url)
    sock = None
    try:
        # We open the socket ourselves to use two different timeouts: a short
        # one to connect, a long one for the queries.
        sock = socket.create_connection(
            (params["host"], params["port"]), settings.db_connect_timeout_s
        )
        # Postgres itself stops a query after statement_timeout. The socket waits
        # a little longer, so it only fires when the server stops responding.
        sock.settimeout(settings.db_query_timeout_s + 5)
        conn = Connection(
            **params,
            sock=sock,
            startup_params={"statement_timeout": str(settings.db_query_timeout_s * 1000)},
        )
        if vectors:
            register_vector(conn)
        return conn
    except BaseException as exc:
        if sock is not None:
            sock.close()
        if _is_outage(exc):
            raise _unavailable(exc) from exc
        raise


class ConnectionPool:
    """At most `db_pool_size` connections, shared between threads.

    A pg8000 connection must not be used by two threads at once: whoever borrows
    it has it exclusively until the `with` block ends.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._slots = threading.Semaphore(settings.db_pool_size)
        self._lock = threading.Lock()
        self._idle: list[Connection] = []
        self._closed = False

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        if not self._slots.acquire(timeout=self._settings.db_connect_timeout_s):
            raise _unavailable(TimeoutError("all pooled connections are busy"))
        try:
            conn = self._take()
            try:
                yield conn
            except BaseException as exc:
                # After an error we do not know the state of the connection
                # (broken? transaction still open?). Errors are rare and a new
                # connection is cheap: never reuse a doubtful one.
                _close_quietly(conn)
                if _is_outage(exc):
                    raise _unavailable(exc) from exc
                raise
            self._give_back(conn)
        finally:
            self._slots.release()

    def _take(self) -> Connection:
        while True:
            with self._lock:
                conn = self._idle.pop() if self._idle else None
            if conn is None:
                return connect(self._settings)
            try:
                conn.run("SELECT 1")  # dead if Postgres restarted meanwhile
                return conn
            except Exception:
                _close_quietly(conn)

    def _give_back(self, conn: Connection) -> None:
        with self._lock:
            if not self._closed:
                self._idle.append(conn)
                return
        _close_quietly(conn)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for conn in idle:
            _close_quietly(conn)


def _close_quietly(conn: Connection) -> None:
    try:
        conn.close()
    except Exception:
        pass  # already broken: nothing left to close


_pools: dict[tuple[str, int, int, int], ConnectionPool] = {}
_pools_lock = threading.Lock()


def connection(settings: Settings) -> AbstractContextManager[Connection]:
    """Borrow a pooled connection: `with connection(settings) as conn: ...`"""
    key = (
        settings.database_url,
        settings.db_pool_size,
        settings.db_connect_timeout_s,
        settings.db_query_timeout_s,
    )
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = _pools[key] = ConnectionPool(settings)
    return pool.connection()


def close_pools() -> None:
    """Close every pooled connection (application shutdown)."""
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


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
        try:
            conn.run("ROLLBACK")
        except Exception:
            # E.g. the connection dropped. Log it, but let the ORIGINAL error
            # out: it is the one that explains what happened.
            logger.exception("ROLLBACK failed")
        raise
    conn.run("COMMIT")


def init_schema(settings: Settings) -> None:
    """Create the extension, the users/documents/chunks tables and the similarity index.

    Idempotent: it can be called any number of times (IF NOT EXISTS).

    Raises SchemaMismatchError if the existing data was embedded with another
    model or vector size (see `_check_embedding_config`).
    """
    conn = connect(settings, vectors=False)
    try:
        with _transaction(conn):
            # IF NOT EXISTS is not safe when two processes run it at the same
            # instant (e.g. several uvicorn workers starting): both see "missing"
            # and the second fails. The lock makes them queue; it is released
            # automatically at the end of the transaction.
            conn.run("SELECT pg_advisory_xact_lock(:k)", k=_SCHEMA_LOCK)
            conn.run("CREATE EXTENSION IF NOT EXISTS vector")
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
            conn.run(
                "CREATE INDEX IF NOT EXISTS documents_owner_id_idx ON documents (owner_id)"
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
            # Week 6: the words of each chunk, for the search by exact words. A
            # generated column is always in step with `text`. "english" drops
            # words like "the" and reduces "hosted" and "hosts" to "host".
            # ADD COLUMN, not in CREATE TABLE: databases made before also get it.
            conn.run(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector "
                "GENERATED ALWAYS AS (to_tsvector('english', text)) STORED"
            )
            conn.run("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")
            # (No separate index on chunks.document_id: the UNIQUE constraint above
            # already creates one that starts with document_id.)
            # HNSW index for fast (approximate) similarity searches.
            conn.run(
                """
                CREATE INDEX IF NOT EXISTS chunks_embedding_idx
                ON chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            # Remember which model produced the vectors. While there are no chunks
            # the model can still change freely.
            conn.run(
                "CREATE TABLE IF NOT EXISTS index_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.run(
                """
                INSERT INTO index_metadata (key, value) VALUES ('embedding_model', :m)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                WHERE NOT EXISTS (SELECT 1 FROM chunks)
                """,
                m=settings.embedding_model_name,
            )
            _check_embedding_config(conn, settings)
    finally:
        _close_quietly(conn)


def check_schema(settings: Settings) -> None:
    """Verify an existing schema without changing it (DB_AUTO_INIT=false)."""
    with connection(settings) as conn:
        _check_embedding_config(conn, settings)


def _check_embedding_config(conn: Connection, settings: Settings) -> None:
    """Refuse to mix vectors of different models.

    A different size would fail at the first INSERT. A different model with the
    SAME size is worse: nothing fails, but the distances are meaningless.
    """
    # For a vector(N) column, atttypmod is N.
    dim = conn.run(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = CAST('chunks' AS regclass) AND attname = 'embedding'"
    )[0][0]
    if dim != settings.embedding_dim:
        raise SchemaMismatchError(
            f"The chunks table stores {dim}-dim vectors but EMBEDDING_DIM is "
            f"{settings.embedding_dim}. Restore the old value, or recreate the table "
            "and re-index the documents."
        )
    rows = conn.run("SELECT value FROM index_metadata WHERE key = 'embedding_model'")
    model = rows[0][0] if rows else None
    if model != settings.embedding_model_name:
        raise SchemaMismatchError(
            f"The stored chunks were embedded with {model!r} but EMBEDDING_MODEL_NAME is "
            f"{settings.embedding_model_name!r}. Restore the old value, or delete the "
            "chunks and re-index the documents."
        )


def is_ready(settings: Settings) -> bool:
    """True if Postgres answers and the schema exists."""
    try:
        with connection(settings) as conn:
            conn.run("SELECT 1 FROM users, documents, chunks LIMIT 1")
        return True
    except (DatabaseUnavailableError, DatabaseError, RuntimeError):
        # RuntimeError: pgvector's driver says so when the extension is missing.
        return False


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
    with connection(settings) as conn, _transaction(conn):
        # One re-index at a time PER DOCUMENT: two concurrent ones would both
        # delete the old chunks and then insert the same (document_id,
        # chunk_index) pairs. Other documents are not blocked.
        conn.run("SELECT pg_advisory_xact_lock(hashtextextended(:doc, 0))", doc=document_id)
        conn.run("DELETE FROM chunks WHERE document_id = :doc", doc=document_id)
        for start in range(0, len(rows), _INSERT_BATCH):
            # One INSERT per batch instead of one per chunk. The rows travel as a
            # single JSON parameter, which Postgres turns back into a table.
            batch = [
                {"idx": idx, "page": page, "text": text, "emb": emb.tolist()}
                for idx, page, text, emb in rows[start : start + _INSERT_BATCH]
            ]
            conn.run(
                """
                INSERT INTO chunks (document_id, chunk_index, page_number, text, embedding)
                SELECT :doc, r.idx, r.page, r.text, CAST(r.emb AS vector)
                FROM json_to_recordset(CAST(:batch AS json))
                     AS r(idx int, page int, text text, emb text)
                """,
                doc=document_id,
                batch=json.dumps(batch),
            )
    return len(rows)


def create_user(settings: Settings, username: str, api_key_hash: str) -> int:
    """Insert a user and return its id. Raises on a duplicate username."""
    with connection(settings) as conn:
        rows = conn.run(
            "INSERT INTO users (username, api_key_hash) VALUES (:u, :h) RETURNING id",
            u=username,
            h=api_key_hash,
        )
    return rows[0][0]


def get_user_by_key_hash(settings: Settings, api_key_hash: str) -> tuple[int, str] | None:
    """Return (id, username) of the user owning this key hash, or None."""
    with connection(settings) as conn:
        rows = conn.run(
            "SELECT id, username FROM users WHERE api_key_hash = :h", h=api_key_hash
        )
    return (rows[0][0], rows[0][1]) if rows else None


def insert_document(settings: Settings, document_id: str, owner_id: int, filename: str) -> None:
    """Record who owns a stored document."""
    with connection(settings) as conn:
        conn.run(
            "INSERT INTO documents (document_id, owner_id, filename) VALUES (:d, :o, :f)",
            d=document_id,
            o=owner_id,
            f=filename,
        )


def document_owned_by(settings: Settings, document_id: str, owner_id: int) -> bool:
    """True only if the document exists AND belongs to this user."""
    with connection(settings) as conn:
        rows = conn.run(
            "SELECT 1 FROM documents WHERE document_id = :d AND owner_id = :o",
            d=document_id,
            o=owner_id,
        )
    return bool(rows)


def delete_document(settings: Settings, document_id: str) -> None:
    """Remove a document's chunks and its ownership row (upload rollback, test cleanup)."""
    with connection(settings) as conn, _transaction(conn):
        conn.run("DELETE FROM chunks WHERE document_id = :doc", doc=document_id)
        conn.run("DELETE FROM documents WHERE document_id = :doc", doc=document_id)


# {exact} is "" or "+ 0", never user input: see search_similar.
_SEARCH_SQL = """
    SELECT c.document_id, c.chunk_index, c.page_number, c.text,
           1 - (c.embedding <=> CAST(:q AS vector)) AS score
    FROM chunks c
    JOIN documents d ON d.document_id = c.document_id
    WHERE d.owner_id = :owner
    ORDER BY (c.embedding <=> CAST(:q AS vector)) {exact}
    LIMIT :k
"""

# The question becomes "word1 | word2 | ...": any word may match, and chunks with
# more of them, and rarer ones, rank higher. Postgres extracts the words itself
# (quote_literal), so no character of the question can change the query.
_WORDS_SQL = """
    SELECT c.document_id, c.chunk_index, c.page_number, c.text,
           1 - (c.embedding <=> CAST(:q AS vector)) AS score
    FROM chunks c
    JOIN documents d ON d.document_id = c.document_id,
         to_tsquery('english', (
             SELECT coalesce(string_agg(quote_literal(lexeme), ' | '), '')
             FROM unnest(to_tsvector('english', :text))
         )) AS query
    WHERE d.owner_id = :owner AND c.tsv @@ query
    ORDER BY ts_rank(c.tsv, query) DESC
    LIMIT :k
"""


def search_similar(
    settings: Settings,
    query_embedding: np.ndarray,
    top_k: int,
    *,
    owner_id: int,
    text: str,
) -> list[SearchHit]:
    """Return the `top_k` chunks closest to the question, among the documents
    owned by `owner_id`.

    Two searches, merged. By meaning (`query_embedding`) finds paraphrases, but
    misses codes and names ("WIB56", "GitLab"); by exact words (`text`) is the
    opposite. Each gives its 40 best; a chunk then scores 1/(60 + its rank) in
    each list (reciprocal rank fusion). Ranks, not raw scores, because the two
    scores are not comparable. `score` stays the cosine similarity.

    `owner_id` is keyword-only with no default, so a caller cannot forget it.
    The filter lives here (not in the routers) so every path to the data is
    covered. Documents without an owner row never match the JOIN.

    The HNSW index knows nothing about owners: it returns its ~40 closest chunks
    and the filter is applied AFTER. If another user owns all 40, the result
    would be empty even though this user has good matches. Two measures:
    1. iterative scan (pgvector >= 0.8): keep reading the index until enough rows
       pass the filter, up to a maximum number of rows visited;
    2. if rows are still missing, repeat without the index. The result is exact,
       and cheap precisely here, because this user owns few of the chunks.
    """
    k = max(top_k, _CANDIDATES)
    params = {"q": query_embedding, "k": k, "owner": owner_id}
    # SET LOCAL only works inside a transaction, and ends with it: the pooled
    # connection goes back without leftovers.
    with connection(settings) as conn, _transaction(conn):
        conn.run("SET LOCAL hnsw.iterative_scan = strict_order")
        by_meaning = conn.run(_SEARCH_SQL.format(exact=""), **params)
        if len(by_meaning) < k:
            # An index can only serve "ORDER BY distance"; "+ 0" rules it out.
            by_meaning = conn.run(_SEARCH_SQL.format(exact="+ 0"), **params)
        by_words = conn.run(_WORDS_SQL, text=text, **params)

    fused: dict[tuple[str, int], float] = {}
    rows = {}
    for ranking in (by_meaning, by_words):
        for rank, r in enumerate(ranking, start=1):
            key = (r[0], r[1])  # document_id, chunk_index
            fused[key] = fused.get(key, 0.0) + 1 / (_RRF_K + rank)
            rows[key] = r
    best = sorted(fused, key=fused.__getitem__, reverse=True)[:top_k]
    return [
        SearchHit(
            document_id=r[0],
            chunk_index=r[1],
            page_number=r[2],
            text=r[3],
            score=float(r[4]),
        )
        for r in (rows[key] for key in best)
    ]
