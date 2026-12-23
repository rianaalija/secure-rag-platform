"""Semantic search endpoint (Week 3).

Given a natural-language question, we compute its embedding and look in the DB
for the chunks whose vector is closest (cosine similarity). This is the
"retrieval" step that, in Week 4, will feed the LLM.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.auth import User, current_user
from app.config import Settings, get_settings
from app.logging_config import audit
from app.rate_limit import rate_limit
from app.schemas import ErrorResponse, SearchHitOut, SearchResponse
from app.services.embeddings import embed_query
from app.services.pii import mask_pii
from app import db

router = APIRouter(tags=["search"])


@router.get(
    "/search",
    response_model=SearchResponse,
    summary="Semantic search over the indexed chunks",
    dependencies=[Depends(rate_limit("read"))],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After)"},
    },
)
def search(  # plain `def`: embedding and database work is blocking (see ask.py)
    user: Annotated[User, Depends(current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    q: Annotated[str, Query(min_length=1, max_length=1000, description="The question / text to search for.")],
    top_k: Annotated[int | None, Query(ge=1, le=50, description="How many results.")] = None,
) -> SearchResponse:
    k = settings.search_top_k if top_k is None else top_k
    query_vec = embed_query(q, settings)
    hits = db.search_similar(settings, query_vec, k, owner_id=user.id, text=q)
    audit(
        "search",
        user_id=user.id,
        results=len(hits),
        documents=sorted({h.document_id for h in hits}),
    )

    return SearchResponse(
        query=q,
        results=[
            SearchHitOut(
                document_id=h.document_id,
                chunk_index=h.chunk_index,
                page_number=h.page_number,
                text=mask_pii(h.text, settings),
                score=h.score,
            )
            for h in hits
        ],
    )
