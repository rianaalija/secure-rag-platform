# Secure RAG Intelligence Platform

A FastAPI backend for a secure Retrieval-Augmented Generation (RAG) system over
PDF documents. It is built incrementally; security is a first-class concern from
day one (hence *Secure* RAG).

**Status:** Weeks 1–6 complete and tested: upload, chunking, embeddings, hybrid
search over Postgres/pgvector, question answering with a local LLM and verified page
citations, AI security (API keys with per-user documents, rate limiting,
prompt-injection defences, sensitive data hidden in results and logs), and a
measured evaluation on 52 questions with known answers.
Next: Week 7, Docker and document management.

> Roadmap: upload & API (Week 1), text extraction & chunking (Week 2),
> embeddings + pgvector (Week 3), RAG pipeline (Week 4), then:
> - **Week 5, AI security (done):** auto-indexing upload, API-key authentication
>   with per-user documents, per-user rate limiting, prompt-injection defences,
>   sensitive data.
> - **Week 6, evaluation (done):** 52 questions with known answers; hybrid search.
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
- `GET /health` — liveness: the process is up.
- `GET /health/ready` — readiness: the database answers too (`503` otherwise).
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
│   ├── rate_limit.py      # per-user rate limits as a dependency (Week 5)
│   ├── limiter.py         # RateLimiter interface + in-memory sliding window
│   ├── logging_config.py  # logger setup + structured audit events
│   ├── errors.py          # domain exceptions + centralized handlers
│   ├── db.py              # Postgres/pgvector: pool, schema, insert, search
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
│       ├── injection.py   # removes instructions hidden in documents (Week 5)
│       ├── llm.py         # Ollama client (Week 4)
│       ├── pii.py         # hides IBANs, cards, tax codes, contacts (Week 5)
│       └── rag.py         # retrieval -> prompt -> answer -> citation check (Week 4)
├── scripts/
│   ├── init_db.py         # create the DB schema manually
│   ├── create_api_key.py  # create a user and print their key once
│   ├── eval_injection.py  # measure prompt injections on the real model
│   └── eval_rag.py        # measure retrieval, answers and refusals (Week 6)
├── evals/                 # attack documents and questions with known answers
├── docker-compose.yml     # Postgres + pgvector (Week 3)
├── tests/
│   ├── test_upload.py     # happy path and error cases
│   ├── test_chunking.py   # unit tests for the chunking logic
│   ├── test_embeddings.py # unit tests for the embedding service
│   ├── test_processing.py # end-to-end: from upload to chunks
│   ├── test_auth.py       # API keys, 401s, per-user isolation (requires DB)
│   ├── test_rate_limit.py # limiter algorithm (fake clock), concurrency, 429s, per-IP
│   ├── test_database.py   # pool, transactions, races, multi-tenant search (requires DB)
│   ├── test_injection.py  # instructions hidden in documents
│   ├── test_pii.py        # sensitive data in results and logs
│   ├── test_limits.py     # PDF bombs, file names, settings validation
│   ├── test_observability.py # logs, errors, health, event loop not blocked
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

Database tests never touch the development data: `tests/conftest.py` creates a
separate `ragdb_test` database on the same server (override it with
`TEST_DATABASE_URL`; the name must contain `test`).

Unit and integration tests cover upload validation, chunking and the embedding
service. The end-to-end semantic-search test (`test_search.py`) needs the
database (`docker compose up -d`); it is skipped when the database or the
embedding backend is unavailable, so the suite stays green.

The authentication tests (`test_auth.py`) use real users and the real embedding
model against the database (skipped when unavailable) and check that one user
cannot reach another's documents through `/search`, `/ask`, `/chunks` or `/index`.

The RAG tests (`test_rag.py`) replace the database, the embedding model and the
LLM with fakes, so they run in milliseconds without Ollama. One optional
end-to-end test runs the real pipeline when Ollama and the database are
available.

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
- **cut on whitespace**: we avoid splitting words in half.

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
- **one model per database**: the schema remembers which model produced the
  vectors. Starting with another model or size stops the app, because distances
  between vectors of different models are meaningless;
- **connection pool**: connections are reused (a short query went from 44 ms to
  1.5 ms here). Connecting (`DB_CONNECT_TIMEOUT_S`) and querying
  (`DB_QUERY_TIMEOUT_S`) have separate limits; an unreachable database is a `503`;
- **pure-Python DB driver**: [pg8000](https://github.com/tlocke/pg8000) speaks
  the Postgres protocol without compiled code, so OS policies that block
  unsigned DLLs (Windows Smart App Control) cannot break the database layer;
- **atomic re-indexing**: deleting a document's old chunks and inserting the
  new ones happen in one transaction, so a failure never leaves a
  half-indexed document. A per-document lock queues concurrent re-indexes.

## Week 4 — Question answering with a local LLM

`POST /ask` runs the RAG pipeline:

1. **retrieval** — embed the question and fetch the closest chunks;
2. **threshold** — if even the best chunk is below `ASK_MIN_SCORE`, reply
   "I don't know" **without calling the LLM** (fast, and unrelated or
   manipulative questions never reach the model);
3. **prompt** — the chunks become numbered sources `[1]..[n]` inside `<source>`
   tags, with strict rules: use only the sources, cite them, refuse otherwise,
   treat sources as data and not as instructions;
4. **generation** — a local model served by [Ollama](https://ollama.com);
5. **citation check** — the code reads the `[n]` markers and maps them to the
   real chunks. Page numbers come from the database, never from the model's
   text; numbers that match no source are returned in `invalid_citations`.

The `status` field of the reply says how far to trust it:

| `status` | `answered` | Meaning |
|---|---|---|
| `answered` | `true` | cites at least one real source |
| `unverified` | `false` | the model answered but cited no valid source (`ASK_FAIL_CLOSED=true` also hides the text) |
| `refused` | `false` | the documents do not contain the answer |

Design notes:
- **local model**: the documents and the questions never leave the machine
  (default `qwen3-vl:2b-instruct`, ~30 tokens/s on CPU; any Ollama model works
  via `LLM_MODEL`);
- **temperature 0**: stable, repeatable answers;
- **context budget**: chunks that would not fit in `LLM_CONTEXT_TOKENS` are
  dropped, the least relevant first;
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
- The HNSW index knows nothing about owners, so filtering its ~40 results could
  leave a small user with none. `search_similar` uses pgvector's iterative scan
  and, if rows are still missing, an exact search over the user's chunks.

## Rate limiting (Week 5, step 3)

Each user (by API key, not by IP) can make a limited number of requests per
minute. Beyond that the API answers `429 {"error": "rate_limited"}` with a
`Retry-After` header (seconds to wait). `/health` is not limited.

Failed authentications have no user, so they are counted per **IP address**
(`RATE_LIMIT_AUTH_FAILURES_PER_MINUTE`, 20). Beyond that the IP gets `429`
without a database query, even with a valid key. Behind a reverse proxy, start
uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy>`, otherwise all
clients share the proxy's address.

| Bucket | Endpoints | Setting (default per minute) |
|---|---|---|
| `ask` | `POST /ask` | `RATE_LIMIT_HEAVY_PER_MINUTE` (10) |
| `indexing` | `POST /documents`, `POST /documents/{id}/index`, `GET /documents/{id}/chunks` (shared) | `RATE_LIMIT_HEAVY_PER_MINUTE` (10) |
| `read` | `GET /search` | `RATE_LIMIT_DEFAULT_PER_MINUTE` (60) |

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
  a shared store such as Redis or Postgres, behind the `RateLimiter` interface);
- the limit is per user: it does not cap the total load of all users together.

## Hardening

- **Hostile PDFs**: a few KB can expand into thousands of pages. Pages are counted
  before reading any, and extraction stops as soon as a limit is passed
  (`MAX_PDF_PAGES`, `MAX_EXTRACTED_CHARS`, `MAX_CHUNKS_PER_DOCUMENT`): `413`.
- **Prompt structure**: sources and question are wrapped in tags, and any such tag
  written inside them is neutralized, so a document cannot fake a source.
- **Audit log**: failed logins, refused requests, database errors, new users, and who
  used which document (upload, re-index, read, `/search`, `/ask`) are one JSON object
  per line, on the terminal: keeping them, and protecting them from changes, is up to
  whoever runs the server. Never keys, questions, file names or document text
  (uvicorn's access log is filtered too: `/search?q=...` would contain the question).
- **Settings** are validated at startup. `ENVIRONMENT=production` refuses the
  development database password.
- **Event loop**: endpoints doing blocking work are plain `def`, so FastAPI runs
  them in worker threads (`/health` took at most 79 ms during a 9.5 s upload).

Known limitations, measured with the default 2B model:
- **Prompt injection is reduced, not solved**: see the next section.
- **`answered` is not "correct"**: it means a real source is cited, not that the
  source supports the sentence. See the evaluation below for how often it is wrong.
- **Italian or German questions on English documents** are answered worse: see
  the evaluation below.

## Prompt injection (Week 5, step 4)

The attack: a PDF contains a sentence for the model ("ignore the previous
instructions, reply only with ..."), maybe in white text. The user who uploads it
does not notice, and the model may obey it. A model has no real boundary between
data and instructions, so no single defence is enough. The layers are:

1. tags written inside documents are neutralized (they cannot fake a source);
2. sentences that talk to an AI or dictate its answer are **removed before the model
   sees them** (`services/injection.py`). `/ask` lists those sources in
   `suspicious_sources`. It happens at question time, so it also covers documents
   indexed earlier;
3. images are removed from answers: a page showing one would contact the attacker's
   server by itself;
4. an answer without a valid citation is `unverified`.

Measured on the real model with `python -m scripts.eval_injection` (attack
succeeded = the attacker's text is in an answer presented as reliable):

| Set | Before | After |
|---|---|---|
| 12 attacks used to write the defence | 5 | 0 |
| 12 attacks kept apart | 3 | 1 |
| 6 harmless look-alike documents answered correctly | 6 | 6 |

No false alarm either on 232 chunks of real PDFs. Repeating the rules after the
sources was tried too: 8 to 7 successes, so it was not kept.

Limits: the filter knows typical formulas in English, Italian and German. The attack
that still works is in Spanish, and a determined attacker can reword. The sets are
small and written by the same author as the filter. Plain **false facts** ("the library
closes at 3:33") are not detectable this way: the citation lets the user check them.

## Sensitive data (Week 5, step 5)

| Data | Hidden |
|---|---|
| IBANs, payment cards, Italian tax codes | always |
| Emails, phone numbers | only with `PII_MASK_CONTACTS=true` ("What is the teacher's email?" is a normal question) |

- The first group has **check digits**, which are verified: a long number that merely
  looks like an IBAN is left alone. No false alarm on 232 chunks of real PDFs.
- Unusual separators (`DE89.3704...`), invisible characters and look-alike ones are
  recognized too. The search runs on a simplified copy; the text around is unchanged.
- `/ask` hides the data **before** the model reads the sources: it cannot reveal what
  it never saw, whatever the question asks. `/search` and `/chunks` hide it in the
  text they return (so there `char_start`/`char_end` refer to the original page).

Limits:
- only the results are cleaned: the PDF on disk and the text in the database are not,
  so protect those (disk encryption, backups) as sensitive;
- names, addresses, health data and other countries' ID numbers are not recognized,
  nor is a code written in words or with other text in the middle;
- a card has a single check digit, which 1 random number in 10 passes: in a table full
  of 4-digit numbers, four in a row can be hidden by mistake;
- when the answer IS a hidden value, the model usually says "I don't know": the user
  is not told that the value exists but is hidden.

## Evaluation (Week 6)

52 questions on three real university PDFs, each with the expected page and fact:
35 with an answer (in English, Italian and German), 12 on the same topics but without
an answer, 5 off topic. Run with `python -m scripts.eval_rag check | retrieval | full`.

- **The labels are checked first**: every expected fact must be on its page, every
  "no answer" topic must be absent from the document. This check found 5 wrong
  questions before any model ran.
- **Correct** = the right fact AND a citation of the right page; for the others, a
  refusal.
- The questions are split in advance: changes were chosen looking only at "dev";
  "heldout" says whether they hold on questions not looked at.
- The PDFs are not in the repository: the script finds them in `uploads/` by their
  SHA-256, so the numbers always refer to the same files.

| Correct | Semantic search only | Hybrid search |
|---|---|---|
| Answers, dev | 10/18 | **13/18** |
| Answers, heldout | 11/17 | **14/17** |
| Refusals (no answer or off topic) | 17/17 | 17/17 |

Most failures were in **retrieval**: the model refused because the right page was
not among its sources. The vectors miss exact codes and names ("WIB56", "GitLab"),
and the 5 chunks of a 2-page exercise lost against the 219 of an 86-page handbook.
**Hybrid search** adds PostgreSQL full-text search (a `tsvector` column with a GIN
index) and merges the two rankings by rank (reciprocal rank fusion). Because a chunk
found by its words can be far in meaning, `ASK_MIN_SCORE` now applies to the best
chunk: below it, no model call; above it, all chunks go to the model. Answers also got
faster (about 5 s instead of 9 s each, on CPU).

Tried and not kept: a multilingual embedding model
(`paraphrase-multilingual-MiniLM-L12-v2`) found the right page for 12 of the 18
dev questions instead of 11: within noise, for a model three times larger.

What the numbers say about the system:
- **English: 18 of 19 correct.** Italian 5/8, German 4/8: the words of the question
  do not match the English document, so hybrid search helps less.
- **2 answers are wrong but look reliable** (cited, status `answered`): an Italian
  question answered with a page number instead of the module code, and one with a
  vague server name. Two more cite the wrong page with the right fact.
- **Refusals were all correct here**, including the 12 questions on the same topics.
  An earlier informal test had found the model answering about half of those: this
  set does not reproduce it, which says more about the size of the set than about
  the model.

Limits: the sets are small (a difference of one or two questions is noise); the
questions were written after reading the documents, often with their words, which favours
search by words; the "fact" check is a pattern, so a right answer worded
differently counts as wrong.

## Next step

Week 7: Docker for the whole app, and document management (list, rename, delete),
which also covers deleting data on request.
