"""Measure retrieval, answers and refusals on questions with known answers (Week 6).

Runs on the test database, never on your documents. The three PDFs of
evals/qa_cases.py must be in uploads/ (any file name).

    python -m scripts.eval_rag check              # are the expected answers right?
    python -m scripts.eval_rag retrieval          # retrieval only: seconds, no LLM
    python -m scripts.eval_rag full               # whole pipeline: minutes (Ollama)
    python -m scripts.eval_rag full --split dev   # only the questions used to improve

Settings come from the environment as usual, e.g. EMBEDDING_MODEL_NAME=... to
measure another embedding model (the test database must hold no other chunks).

The sets are small: a difference of one or two questions is noise, so results
are counts, never percentages.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres:ragpass@localhost:5433/ragdb_test"
)

import pymupdf  # noqa: E402

from app import db  # noqa: E402
from app.config import Settings  # noqa: E402
from app.services.embeddings import embed_query  # noqa: E402
from app.services.indexing import index_stored_document  # noqa: E402
from app.services.pii import mask_pii  # noqa: E402
from app.services.rag import answer_question  # noqa: E402
from evals.qa_cases import CASES, DOCUMENTS, SHA256, QACase  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_documents(folder: Path = Path("uploads")) -> dict[str, Path]:
    by_hash = {_sha256(p): p for p in folder.glob("*.pdf")}
    missing = [DOCUMENTS[k] for k, h in SHA256.items() if h not in by_hash]
    if missing:
        sys.exit("Put these PDFs in uploads/ first: " + "; ".join(missing))
    return {k: by_hash[h] for k, h in SHA256.items()}


def page_texts(path: Path) -> dict[int, str]:
    with pymupdf.open(path) as doc:
        return {i: " ".join(p.get_text().split()) for i, p in enumerate(doc, start=1)}


def has_fact(fact: str, text: str) -> bool:
    return re.search(fact, text, re.IGNORECASE) is not None


def check(paths: dict[str, Path], settings: Settings) -> list[str]:
    """Problems in the labels themselves, found without any model."""
    texts = {k: page_texts(p) for k, p in paths.items()}
    problems = []
    if len({c.id for c in CASES}) != len(CASES):
        problems.append("duplicate ids")
    for c in CASES:
        if c.kind == "answer":
            text = " ".join(texts[c.doc][p] for p in c.pages)
            for fact in c.facts:
                if not has_fact(fact, text):
                    problems.append(f"{c.id}: {fact!r} is not on page {sorted(c.pages)}")
                elif not has_fact(fact, mask_pii(text, settings)):
                    problems.append(f"{c.id}: {fact!r} is hidden by the sensitive-data filter")
        elif c.kind == "near":
            whole = " ".join(texts[c.doc].values()).lower()
            for word in c.absent:
                if word.lower() in whole:
                    problems.append(f"{c.id}: {word!r} IS in the document")
    return problems


def index(paths: dict[str, Path], settings: Settings, owner: int) -> dict[str, str]:
    """Index each PDF for `owner`; return document key -> document_id."""
    ids = {}
    for key, path in paths.items():
        document_id = secrets.token_hex(16)
        shutil.copy(path, settings.upload_path / f"{document_id}.pdf")
        db.insert_document(settings, document_id, owner, f"{key}.pdf")
        index_stored_document(document_id, settings)
        ids[key] = document_id
    return ids


def retrieval(cases: list[QACase], settings: Settings, owner: int, ids: dict[str, str]) -> None:
    k = settings.ask_top_k
    print(f"\nRetrieval: is an expected page among the {k} chunks given to the model?")
    found: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    best: dict[str, list[float]] = defaultdict(list)
    for c in cases:
        hits = db.search_similar(
            settings, embed_query(c.question, settings), k, owner_id=owner, text=c.question
        )
        top = hits[0].score if hits else 0.0
        best[c.kind].append(top)
        if c.kind != "answer":
            continue
        rank = next(
            (i for i, h in enumerate(hits, 1) if h.document_id == ids[c.doc] and h.page_number in c.pages),
            None,
        )
        found[(c.split, c.lang)][0] += rank is not None
        found[(c.split, c.lang)][1] += 1
        if rank is None:
            got = ", ".join(f"p{h.page_number}" for h in hits if h.document_id == ids[c.doc])
            print(f"  MISSED {c.id:16} wanted p{sorted(c.pages)}, got [{got}]")
    for (split, lang), (ok, total) in sorted(found.items()):
        print(f"  {split:8} {lang}: {ok}/{total}")
    print(f"\nBest score per question (ASK_MIN_SCORE={settings.ask_min_score}):")
    for kind, scores in best.items():
        scores.sort()
        below = sum(s < settings.ask_min_score for s in scores)
        print(f"  {kind:7} min {scores[0]:.2f}  median {scores[len(scores) // 2]:.2f}  "
              f"max {scores[-1]:.2f}  below threshold {below}/{len(scores)}")


def full(cases: list[QACase], settings: Settings, owner: int, ids: dict[str, str]) -> None:
    print("\nWhole pipeline:")
    tally: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for c in cases:
        start = time.perf_counter()
        r = answer_question(c.question, settings, owner_id=owner)
        seconds = time.perf_counter() - start
        if c.kind == "answer":
            right = r.status == "answered" and all(has_fact(f, r.answer) for f in c.facts)
            cited = any(
                x.hit.document_id == ids[c.doc] and x.hit.page_number in c.pages for x in r.citations
            )
            ok = right and cited
            why = "" if ok else ("right, wrong page" if right else r.status)
        else:
            ok = r.status == "refused"
            why = "" if ok else f"{r.status} instead of refused"
        if r.status == "refused":
            why += " (by threshold)" if r.model is None else " (by the model)"
        tally[(c.split, c.kind, c.lang)][0] += ok
        tally[(c.split, c.kind, c.lang)][1] += 1
        answer = " ".join(r.answer.split())[:80]
        print(f"  {'ok ' if ok else 'BAD'} {c.id:17} {seconds:4.1f}s {why:28} {answer}")
    print("\nCorrect (answers: right fact AND right page cited; others: refused):")
    for (split, kind, lang), (ok, total) in sorted(tally.items()):
        print(f"  {split:8} {kind:7} {lang}: {ok}/{total}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check", "retrieval", "full"])
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    args = parser.parse_args()

    paths = find_documents()
    settings = Settings()
    problems = check(paths, settings)
    for p in problems:
        print("LABEL PROBLEM:", p)
    if problems or args.mode == "check":
        print(f"{len(CASES)} questions, {len(problems)} label problems.")
        return 1 if problems else 0

    cases = [c for c in CASES if args.split in ("all", c.split)]
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(upload_dir=tmp)
        db.init_schema(settings)
        owner = db.create_user(settings, f"eval-{secrets.token_hex(4)}", secrets.token_hex(32))
        try:
            print(f"Embedding model: {settings.embedding_model_name}, LLM: {settings.llm_model}")
            ids = index(paths, settings, owner)
            if args.mode == "retrieval":
                retrieval(cases, settings, owner, ids)
            else:
                full(cases, settings, owner, ids)
        finally:
            with db.connection(settings) as conn:
                for document_id in ids.values() if "ids" in locals() else []:
                    db.delete_document(settings, document_id)
                conn.run("DELETE FROM documents WHERE owner_id = :u", u=owner)
                conn.run("DELETE FROM users WHERE id = :u", u=owner)
            db.close_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
