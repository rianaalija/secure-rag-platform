"""Question answering endpoint (Week 4).

POST /ask runs the full RAG pipeline (see app/services/rag.py) and returns the
answer with citations resolved to document + page.

Note: this is a plain `def` (not `async def`). The work inside is blocking
(database, embedding model, a local LLM that may take seconds), so FastAPI runs
it in a worker thread and the server keeps serving other requests meanwhile.
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.auth import User, current_user
from app.config import Settings, get_settings
from app.logging_config import audit
from app.rate_limit import rate_limit
from app.schemas import AskRequest, AskResponse, CitationOut, ErrorResponse
from app.services.rag import answer_question

router = APIRouter(tags=["ask"])

SNIPPET_CHARS = 200


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Answer a question from the indexed documents, with page citations",
    dependencies=[Depends(rate_limit("ask"))],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
        503: {"model": ErrorResponse, "description": "Language model, embedding model or database unavailable"},
    },
)
def ask(
    body: AskRequest,
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponse:
    result = answer_question(body.question, settings, body.top_k, owner_id=user.id)
    audit(
        "ask",
        user_id=user.id,
        status=result.status,
        sources_given=result.sources_given,
        documents=result.documents_given,
    )
    return AskResponse(
        question=result.question,
        answer=result.answer,
        answered=result.answered,
        status=result.status,
        citations=[
            CitationOut(
                source=c.source,
                document_id=c.hit.document_id,
                page_number=c.hit.page_number,
                chunk_index=c.hit.chunk_index,
                score=c.hit.score,
                snippet=" ".join(c.hit.text.split())[:SNIPPET_CHARS],
            )
            for c in result.citations
        ],
        invalid_citations=result.invalid_citations,
        model=result.model,
        sources_given=result.sources_given,
        suspicious_sources=result.suspicious_sources,
    )
