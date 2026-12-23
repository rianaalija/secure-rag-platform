"""Database layer: pool, transactions, concurrency and multi-tenant search.

Needs Postgres (skipped otherwise). Everything runs in the test database.
"""

import secrets
import threading

import numpy as np
import pytest
from pg8000.native import DatabaseError

from app import db
from app.config import Settings
from app.errors import DatabaseUnavailableError
from tests.conftest import DB_AVAILABLE, TEST_DATABASE_URL

pytestmark = pytest.mark.skipif(not DB_AVAILABLE, reason="Postgres/pgvector unavailable")

DIM = Settings().embedding_dim


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


@pytest.fixture
def pool_settings():
    """Settings with a small pool of their own (the pool is keyed by settings)."""
    db.close_pools()
    yield Settings(db_pool_size=2, db_connect_timeout_s=1)
    db.close_pools()


@pytest.fixture
def document(make_user):
    """A document row without chunks; returns (document_id, owner_id)."""
    user, _ = make_user()
    document_id = secrets.token_hex(16)
    db.insert_document(Settings(), document_id, user.id, "doc.pdf")
    return document_id, user.id


def _run_together(n: int, work) -> list[BaseException]:
    """Run `work` in n threads released at the same instant; return the errors."""
    barrier = threading.Barrier(n)
    errors: list[BaseException] = []

    def target():
        barrier.wait()
        try:
            work()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=target) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


# ------------------------------------------------------------ pool


def _backend_pid(conn) -> int:
    return conn.run("SELECT pg_backend_pid()")[0][0]


def test_connections_are_reused(pool_settings):
    pids = set()
    for _ in range(5):
        with db.connection(pool_settings) as conn:
            pids.add(_backend_pid(conn))
    assert len(pids) == 1


def test_dead_connection_is_replaced(pool_settings):
    """E.g. Postgres restarted while the connection was idle in the pool."""
    with db.connection(pool_settings) as conn:
        first = _backend_pid(conn)
    killer = db.connect(Settings(), vectors=False)
    killer.run("SELECT pg_terminate_backend(:p, 2000)", p=first)
    killer.close()
    with db.connection(pool_settings) as conn:
        assert _backend_pid(conn) != first


def test_connection_is_not_reused_after_an_error(pool_settings):
    with pytest.raises(RuntimeError):
        with db.connection(pool_settings) as conn:
            first = _backend_pid(conn)
            conn.run("START TRANSACTION")  # left open on purpose
            raise RuntimeError("bug")
    with db.connection(pool_settings) as conn:
        assert _backend_pid(conn) != first


def test_busy_pool_gives_a_clean_error_and_recovers(pool_settings):
    with db.connection(pool_settings), db.connection(pool_settings):
        with pytest.raises(DatabaseUnavailableError):
            with db.connection(pool_settings):
                pass
    with db.connection(pool_settings) as conn:
        assert conn.run("SELECT 1") == [[1]]


def test_unreachable_database_gives_a_clean_error():
    settings = Settings(database_url="postgresql://u:secret@127.0.0.1:1/x", db_connect_timeout_s=1)
    with pytest.raises(DatabaseUnavailableError) as err:
        db.connect(settings)
    assert "secret" not in err.value.detail and "127.0.0.1" not in err.value.detail


def test_wrong_password_is_not_reported_as_an_outage():
    wrong = TEST_DATABASE_URL.replace("ragpass", "wrong")
    with pytest.raises(DatabaseError):
        db.connect(Settings(database_url=wrong))


def test_query_may_last_longer_than_the_connect_timeout():
    settings = Settings(db_connect_timeout_s=1, db_query_timeout_s=10)
    with db.connection(settings) as conn:
        conn.run("SELECT pg_sleep(1.5)")


def test_query_timeout_is_enforced():
    with pytest.raises(DatabaseError, match="statement timeout"):
        with db.connection(Settings(db_query_timeout_s=1)) as conn:
            conn.run("SELECT pg_sleep(5)")


# ------------------------------------------------------------ transactions


def test_failed_rollback_does_not_hide_the_original_error(caplog):
    class BrokenConnection:
        def run(self, sql):
            if sql == "ROLLBACK":
                raise OSError("connection lost")

    with pytest.raises(ValueError, match="the real problem"):
        with db._transaction(BrokenConnection()):
            raise ValueError("the real problem")
    assert "ROLLBACK failed" in caplog.text


def test_failed_reindex_keeps_the_old_chunks(document):
    document_id, owner = document
    vec = _unit(np.ones(DIM))
    db.replace_document_chunks(Settings(), document_id, [(0, 1, "old", vec)])
    with pytest.raises(DatabaseError):  # duplicate chunk_index
        db.replace_document_chunks(
            Settings(), document_id, [(0, 1, "new", vec), (0, 1, "new", vec)]
        )
    hits = db.search_similar(Settings(), vec, 5, owner_id=owner, text="old")
    assert [h.text for h in hits] == ["old"]


def test_batch_insert_stores_every_row_exactly(document):
    """More rows than one batch, with text that is hard to encode."""
    document_id, owner = document
    nasty = ['null', 'a "quoted" {x,y} \\ back', "line\nbreak\ttab", "è € 漢字 😀", "'; DROP TABLE chunks;--"]
    rng = np.random.default_rng(0)
    rows = [
        (i, i + 1, nasty[i % len(nasty)], _unit(rng.normal(size=DIM)))
        for i in range(db._INSERT_BATCH * 2 + 7)
    ]
    assert db.replace_document_chunks(Settings(), document_id, rows) == len(rows)
    conn = db.connect(Settings())
    try:
        stored = conn.run(
            "SELECT chunk_index, page_number, text, embedding FROM chunks "
            "WHERE document_id = :d ORDER BY chunk_index",
            d=document_id,
        )
    finally:
        conn.close()
    assert [tuple(r[:3]) for r in stored] == [r[:3] for r in rows]
    for got, sent in zip(stored, rows):
        np.testing.assert_allclose(got[3].to_numpy(), sent[3], rtol=1e-6)


# ------------------------------------------------------------ concurrency


def test_concurrent_reindex_of_the_same_document(document):
    """Without the per-document lock this raises unique violations (23505)."""
    document_id, owner = document
    vec = _unit(np.ones(DIM))
    rows = [(i, 1, "text", vec) for i in range(40)]
    for _ in range(5):
        errors = _run_together(
            4, lambda: db.replace_document_chunks(Settings(), document_id, rows)
        )
        assert errors == []
    assert len(db.search_similar(Settings(), vec, 100, owner_id=owner, text="text")) == 40


@pytest.fixture
def empty_database():
    """A brand new database without any table; returns Settings pointing to it."""
    name = f"ragdb_test_{secrets.token_hex(4)}"
    admin = db.connect(Settings(), vectors=False)
    admin.run(f"CREATE DATABASE {name}")
    yield Settings(database_url=TEST_DATABASE_URL.rsplit("/", 1)[0] + f"/{name}")
    db.close_pools()
    admin.run(f"DROP DATABASE {name} WITH (FORCE)")
    admin.close()


def test_several_workers_can_create_the_schema_together(empty_database):
    errors = _run_together(6, lambda: db.init_schema(empty_database))
    assert errors == []
    assert db.is_ready(empty_database)


# ------------------------------------------------------------ embedding model check


def test_different_vector_size_is_refused(empty_database):
    db.init_schema(empty_database)
    with pytest.raises(db.SchemaMismatchError, match="384-dim"):
        db.init_schema(empty_database.model_copy(update={"embedding_dim": 768}))


def test_different_model_is_refused_only_if_there_are_chunks(empty_database):
    other = empty_database.model_copy(update={"embedding_model_name": "other/model"})
    db.init_schema(empty_database)
    db.init_schema(other)  # no chunks yet: changing model is fine
    db.init_schema(empty_database)
    db.replace_document_chunks(empty_database, "x", [(0, 1, "t", _unit(np.ones(DIM)))])
    with pytest.raises(db.SchemaMismatchError, match="other/model"):
        db.init_schema(other)
    with pytest.raises(db.SchemaMismatchError):
        db.check_schema(other)
    db.check_schema(empty_database)  # the right one still works


def test_is_ready_is_false_without_schema_or_server(empty_database):
    assert db.is_ready(empty_database) is False
    down = Settings(database_url="postgresql://u:p@127.0.0.1:1/x", db_connect_timeout_s=1)
    assert db.is_ready(down) is False


# ------------------------------------------------------------ multi-tenant search


def test_small_tenant_is_found_next_to_a_dominant_one(empty_database):
    """The big tenant owns the chunks closest to the query, many more than the
    ~40 the HNSW index returns. Filtering afterwards used to leave 0 results."""
    s = empty_database
    db.init_schema(s)
    rng = np.random.default_rng(0)
    query = _unit(rng.normal(size=DIM))

    def near(noise: float) -> np.ndarray:
        return _unit(query + rng.normal(size=DIM) * noise)

    big = db.create_user(s, "big", "h1")
    small = db.create_user(s, "small", "h2")
    db.insert_document(s, "big", big, "big.pdf")
    db.insert_document(s, "small", small, "small.pdf")
    db.replace_document_chunks(s, "big", [(i, 1, "big", near(0.01)) for i in range(2000)])
    db.replace_document_chunks(s, "small", [(i, 1, "small", near(0.05)) for i in range(5)])
    with db.connection(s) as conn:
        conn.run("ANALYZE")
        # Control: with the index and no countermeasure the rows are lost.
        with db._transaction(conn):
            conn.run("SET LOCAL enable_seqscan = off")
            conn.run("SET LOCAL enable_sort = off")
            naive = conn.run(db._SEARCH_SQL.format(exact=""), q=query, k=5, owner=small)
    assert len(naive) < 5

    hits = db.search_similar(s, query, 5, owner_id=small, text="small")
    # (Order comes from merging two searches, not from the score alone.)
    assert [h.document_id for h in hits] == ["small"] * 5


# ------------------------------------------------------------ hybrid search


def test_exact_words_find_a_chunk_far_in_meaning(empty_database):
    """A code or a name: the vectors miss it, the words do not."""
    s = empty_database
    db.init_schema(s)
    rng = np.random.default_rng(1)
    query = _unit(rng.normal(size=DIM))
    owner = db.create_user(s, "u", "h")
    db.insert_document(s, "doc", owner, "doc.pdf")
    rows = [(i, 1, "unrelated words", _unit(query + rng.normal(size=DIM) * 0.1)) for i in range(30)]
    rows.append((30, 7, "Host your code on the GitLab server.", _unit(rng.normal(size=DIM))))
    db.replace_document_chunks(s, "doc", rows)

    vector_only = db.search_similar(s, query, 5, owner_id=owner, text="")
    assert 7 not in [h.page_number for h in vector_only]
    hits = db.search_similar(s, query, 5, owner_id=owner, text="Which server hosts the code?")
    assert hits[0].page_number == 7


def test_exact_words_never_cross_users(empty_database):
    s = empty_database
    db.init_schema(s)
    vec = _unit(np.ones(DIM))
    me, other = db.create_user(s, "me", "h1"), db.create_user(s, "other", "h2")
    db.insert_document(s, "mine", me, "a.pdf")
    db.insert_document(s, "theirs", other, "b.pdf")
    db.replace_document_chunks(s, "mine", [(0, 1, "nothing here", vec)])
    db.replace_document_chunks(s, "theirs", [(0, 1, "secret GitLab password", vec)])
    hits = db.search_similar(s, vec, 5, owner_id=me, text="GitLab password")
    assert [h.document_id for h in hits] == ["mine"]


@pytest.mark.parametrize("text", ["", "?!", "'; DROP TABLE chunks;--", "a & b | !c <-> d:*", "è 漢字 😀"])
def test_any_question_text_is_safe(document, text):
    document_id, owner = document
    vec = _unit(np.ones(DIM))
    db.replace_document_chunks(Settings(), document_id, [(0, 1, "drop table chunks", vec)])
    assert len(db.search_similar(Settings(), vec, 5, owner_id=owner, text=text)) == 1


def test_word_index_is_added_to_an_older_database(empty_database):
    db.init_schema(empty_database)
    with db.connection(empty_database) as conn:
        conn.run("ALTER TABLE chunks DROP COLUMN tsv")
    db.init_schema(empty_database)
    with db.connection(empty_database) as conn:
        assert conn.run("SELECT 1 FROM pg_attribute WHERE attrelid = CAST('chunks' AS regclass) AND attname = 'tsv'")
