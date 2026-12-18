# Secure RAG Intelligence Platform

A FastAPI backend for a secure Retrieval-Augmented Generation (RAG) system over
PDF documents. It is built incrementally; security is a first-class concern from
day one (hence *Secure* RAG).

**Status:** Weeks 1–4 complete and tested (upload, chunking, embeddings,
semantic search over Postgres/pgvector, and question answering with a local LLM
and verified page citations). Week 5, AI security, is in progress (steps 1-3 done:
upload indexes automatically; API-key authentication with per-user documents;
per-user rate limiting).

> Roadmap: upload & API (Week 1), text extraction & chunking (Week 2),
> embeddings + pgvector (Week 3), RAG pipeline (Week 4), then:
> - **Week 5, AI security:** auto-indexing upload (done), API-key
>   authentication with per-user documents (done), per-user rate limiting (429, done),
>   prompt-injection attack set + defences (indexing-time scan, output check,
>   stricter prompt), PII masking in answers and logs, security tests with
>   mutation checks.
> - **Week 6, evaluation:** a question set with expected answers.
> - **Week 7, Docker/production + user flow:** store the original filename in
>   the DB, `GET /documents`, `PATCH /documents/{id}` rename,
>   `DELETE /documents/{id}`.
> - **Week 8, frontend + portfolio:** plain HTML/JS page served by FastAPI.

## What it does

- `POST /documents` — upload a PDF; it is validated, stored and indexed
  automatically (ready for search and `/ask` right away).
- `GET /documents/{document_id}/chunks` — extract the PDF text and split it into
  *chunks* with overlap, keeping page number and offsets.
- `POST /documents/{document_id}/index` — **re-index** a document: extract,
  split, compute **embeddings** and store the chunks in Postgres/pgvector
  (upload already does this; use it e.g. after changing the chunking settings).
- `GET /search?q=...` — **semantic search**: returns the chunks closest to the
  question (by meaning, not by exact words).
- `POST /ask` — **answer a question** from the indexed documents with a local
  LLM, citing the pages it used; replies "I don't know" when the documents do
  not contain the answer.
- `GET /health` — health check.
- `GET /docs` — interactive documentation (Swagger UI).

## Architecture

```
Client ──▶ FastAPI ──▶ validation + storage (PDF on disk)
                   ──▶ extraction (PyMuPDF) ──▶ chunking (overlap)
                   ──▶ embeddings (fastembed / ONNX Runtime, local)
                   ──▶ Postgres + pgvector (vector search)
                   ──▶ local LLM via Ollama ──▶ answer + checked citations
```

## Project layout

```
secure-rag-platform/
├── app/
│   ├── main.py            # app factory, routers, error handlers, DB startup
│   ├── config.py          # typed configuration (environment variables)
│   ├── schemas.py         # Pydantic response models
│   ├── auth.py            # API-key authentication: `current_user` dependency (Week 5)
│   ├── rate_limit.py      # per-user sliding-window rate limiter (Week 5)
│   ├── errors.py          # domain exceptions + centralized handlers
│   ├── db.py              # Postgres/pgvector: schema, insert, search (Week 3)
│   ├── routers/
│   │   ├── upload.py      # POST /documents, GET .../chunks, POST .../index
│   │   ├── search.py      # GET /search (semantic search, Week 3)
│   │   └── ask.py         # POST /ask (question answering, Week 4)
│   └── services/
│       ├── storage.py     # PDF validation + storage
│       ├── indexing.py    # extract -> chunk -> embed -> store (Week 5)
│       ├── extraction.py  # text extraction with PyMuPDF (Week 2)
│       ├── chunking.py    # chunking with overlap (Week 2)
│       ├── embeddings.py  # embeddings, fastembed or sentence-transformers (Week 3)
│       ├── llm.py         # Ollama client (Week 4)
│       └── rag.py         # retrieval -> prompt -> answer -> citation check (Week 4)
├── scripts/
│   └── init_db.py         # create the DB schema manually
├── docker-compose.yml     # Postgres + pgvector (Week 3)
├── tests/
│   ├── test_upload.py     # happy path and error cases
│   ├── test_chunking.py   # unit tests for the chunking logic
│   ├── test_embeddings.py # unit tests for the embedding service
│   ├── test_processing.py # end-to-end: from upload to chunks
│   ├── test_auth.py       # API keys, 401s, per-user isolation (requires DB)
│   ├── test_rate_limit.py # limiter algorithm (fake clock), concurrency, 429s
│   ├── test_search.py     # end-to-end: indexing + search (requires DB)
│   └── test_rag.py        # RAG pipeline, citations, LLM client, /ask
├── uploads/               # uploaded files (git-ignored)
├── requirements.txt
├── .env.example
└── README.md
```

## Quickstart

1. Create a virtual environment and install dependencies:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. (Optional) Copy `.env.example` to `.env` and adjust the values.

3. Start the vector database (needed for indexing/search):
   ```bash
   docker compose up -d
   ```

4. Create your API key. Every endpoint except `/health` needs one:
   ```bash
   python -m scripts.create_api_key alice
   ```
   The key is printed **once**; only its SHA-256 hash is stored, so it cannot be
   shown again (create another user if you lose it).

5. (For `/ask`) Install [Ollama](https://ollama.com) and download the model:
   ```bash
   ollama pull qwen3-vl:2b-instruct
   ```

6. Run the server:
   ```bash
   uvicorn app.main:app --reload
   ```

7. Open the docs: <http://127.0.0.1:8000/docs>, click **Authorize**, paste your
   key (header `X-API-Key`) and try the endpoints from there.

### Example with curl

```bash
# upload (also indexes the document)
export API_KEY=<your key>   # PowerShell: $env:API_KEY = "<your key>"
curl -H "X-API-Key: $API_KEY" -F "file=@path/to/document.pdf" http://127.0.0.1:8000/documents
# inspect chunks
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/documents/<DOCUMENT_ID>/chunks
# search
curl -H "X-API-Key: $API_KEY" "http://127.0.0.1:8000/search?q=your+question"
# re-index (only needed after changing the chunking settings)
curl -X POST -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/documents/<DOCUMENT_ID>/index
# ask a question (answer + page citations)
curl -X POST http://127.0.0.1:8000/ask -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"question": "How can an order be cancelled?"}'
```

## Tests

```bash
pytest
```

Unit and integration tests cover upload validation, chunking and the embedding
service. The end-to-end semantic-search test (`test_search.py`) needs the
database (`docker compose up -d`); it is skipped when the database or the
embedding backend is unavailable, so the suite stays green.

The authentication tests (`test_auth.py`) use real users and the real embedding
model against the database (skipped when unavailable) and check that one user
cannot reach another's documents through `/search`, `/ask`, `/chunks` or `/index`.

The RAG tests (`test_rag.py`) replace the database, the embedding model and the
LLM with fakes, so they run in milliseconds without Ollama. One optional
end-to-end test runs the real pipeline when Ollama, the database and an indexed
document are all available.

The first run downloads the embedding model (~90 MB) into `.cache/fastembed`.

## Security decisions (from Week 1)

| Risk | Mitigation |
|---|---|
| Forged extension / Content-Type | Check the real **magic bytes** (`%PDF-`) + MIME via `python-magic` |
| Huge file exhausting RAM (DoS) | **Streaming** read that stops as soon as the limit is exceeded |
| Path traversal via file name | **Generated** on-disk name (UUID), never derived from user input |
| Exposed stack traces | Generic `500` handler that leaks no internal details |
| Inconsistent errors | **Single** error format (`{error, detail}`) across the API |

## Week 2 — Document processing

Given an uploaded PDF, we extract its text (PyMuPDF), split it into overlapping
*chunks* and keep the page and offsets.

Design notes:
- **per-page chunks**: each block belongs to exactly one page, so citations
  ("page 7") will be accurate;
- **overlap** (`chunk_overlap_chars`): a sentence sitting across two blocks
  stays intact in at least one of them and is not lost during retrieval;
- **cut on spaces**: we avoid splitting words in half.

## Week 3 — Embeddings and semantic search

Flow: upload a PDF, **index** it (`POST .../index`), then run **semantic
search** (`GET /search`). Since Week 5 the upload indexes automatically.

Key concepts:
- **embedding**: a text becomes a 384-number vector capturing its meaning
  (`all-MiniLM-L6-v2` model);
- **pgvector**: Postgres stores the vectors and compares them with the `<=>`
  operator (cosine distance); `1 - distance` = similarity;
- search finds chunks **by meaning**, even when they do not contain the same
  words as the question.

Design notes:
- **local embeddings**: the model runs on the machine with
  [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime), so document
  text is never sent to a third-party API, and no PyTorch is needed;
- **swappable backend**: `EMBEDDING_BACKEND=fastembed | sentence-transformers`
  runs the same model with either library. Routers and database only call
  `embed_texts` / `embed_query`, so the choice is isolated in one module;
- **fail fast on mismatch**: if the model's vector size differs from
  `EMBEDDING_DIM` (the `vector(N)` column), indexing stops with a clear error;
- **bounded DB waits**: connections use `DB_CONNECT_TIMEOUT_S`, so an
  unreachable database produces an error instead of a hung server;
- **pure-Python DB driver**: [pg8000](https://github.com/tlocke/pg8000) speaks
  the Postgres protocol without compiled code, so OS policies that block
  unsigned DLLs (Windows Smart App Control) cannot break the database layer;
- **atomic re-indexing**: deleting a document's old chunks and inserting the
  new ones happen in one transaction, so a failure never leaves a
  half-indexed document.

## Week 4 — Question answering with a local LLM

`POST /ask` runs the RAG pipeline:

1. **retrieval** — embed the question and fetch the closest chunks;
2. **threshold** — drop chunks below `ASK_MIN_SCORE`; if none is left, reply
   "I don't know" **without calling the LLM** (fast, and unrelated or
   manipulative questions never reach the model);
3. **prompt** — the chunks become numbered sources `[1]..[n]` inside `<source>`
   tags, with strict rules: use only the sources, cite them, refuse otherwise,
   treat sources as data and not as instructions;
4. **generation** — a local model served by [Ollama](https://ollama.com);
5. **citation check** — the code reads the `[n]` markers and maps them to the
   real chunks. Page numbers come from the database, never from the model's
   text; numbers that match no source are returned in `invalid_citations`.

Design notes:
- **local model**: the documents and the questions never leave the machine
  (default `qwen3-vl:2b-instruct`, ~30 tokens/s on CPU; any Ollama model works
  via `LLM_MODEL`);
- **temperature 0**: stable, repeatable answers;
- **clear failure**: if Ollama is off, too slow or missing the model, `/ask`
  returns **503** with a message that says how to fix it;
- **refusing is a feature**: on the reference PDF the system refuses a question
  whose answer is only a placeholder in the document, instead of guessing.

## Authentication and per-user documents (Week 5, step 2)

- Each user has one API key (`secrets.token_urlsafe(32)`, 256 random bits) sent
  in the `X-API-Key` header. Only its SHA-256 hash is stored. A slow salted
  hash (bcrypt/argon2) protects guessable passwords; a random 256-bit key
  cannot be guessed, so a fast hash is enough and keeps the lookup cheap.
- Missing and wrong keys get the same `401 {"error": "unauthorized"}`.
- Every document belongs to the user who uploaded it. The owner filter is part
  of the SQL in `db.search_similar` (`owner_id` is a required argument), so
  `/search` and `/ask` can only ever see the caller's own chunks.
- `/documents/{id}/chunks` and `/index` answer `404` both for a nonexistent
  document and for one owned by someone else, so ids cannot be probed.
- **Documents uploaded before this step have no owner** and are invisible to
  everyone (fail closed). Re-upload them with your key.
- No signup endpoint, roles, expiry or key rotation: users are created with
  `scripts/create_api_key.py`.
- Known limitation: the HNSW index is scanned first and the owner filter is
  applied afterwards, so with many users a query can return fewer than `top_k`
  results.

## Rate limiting (Week 5, step 3)

Each user (by API key, not by IP) can make a limited number of requests per
minute. Beyond that the API answers `429 {"error": "rate_limited"}` with a
`Retry-After` header (seconds to wait). Unauthenticated requests get `401`
first and are never counted. `/health` is not limited.

| Bucket | Endpoints | Setting (default per minute) |
|---|---|---|
| `ask` | `POST /ask` | `RATE_LIMIT_HEAVY_PER_MINUTE` (10) |
| `indexing` | `POST /documents`, `POST /documents/{id}/index` (shared) | `RATE_LIMIT_HEAVY_PER_MINUTE` (10) |
| `read` | `GET /search`, `GET /documents/{id}/chunks` (shared) | `RATE_LIMIT_DEFAULT_PER_MINUTE` (60) |

Design notes:
- **sliding window**, not fixed window: a fixed counter allows a double burst
  across the minute boundary; the sliding log always looks at the last 60 s;
- only **allowed** requests are recorded, so a client that keeps retrying while
  blocked is unblocked on schedule;
- the check is a dependency, so a refused request is rejected **before** any
  embedding, LLM or upload work.

Known limitations:
- the counters live in the memory of one process: a restart resets them, and
  with N workers or replicas the real limit is N times higher (the real fix is
  a shared store such as Redis or Postgres);
- the limit is per user: it does not cap the total load of all users together.

## Next step (Week 5, in progress)

Steps 1-3 are done: uploads are indexed automatically, every endpoint (except
`/health`) needs an API key, and each user is rate limited. Still to do: prompt
injection hidden inside documents, and protection of sensitive data in answers
and logs.
