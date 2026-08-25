"""The retrieval pipeline: search both ways, fuse, rerank, bound.

    question ─┬→ vector search  (meaning)
              └→ BM25 search    (exact terms)
                   → reciprocal rank fusion  (~30 candidates)
                   → cross-encoder rerank    (best 6)
                   → per-document cap + character budget
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from html import escape

from sqlalchemy import select

from ..config import settings
from ..db import Chunk, Document, db_session
from ..vectorstore import similarity_search
from . import bm25
from .fusion import reciprocal_rank_fusion
from .rerank import rerank

logger = logging.getLogger("knowledge.retrieval")


@dataclass
class Retrieval:
    """Retrieved passages plus the trace of how they were selected."""

    passages: list[dict] = field(default_factory=list)
    context: str = ""
    citations: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)
    vector_hits: int = 0
    lexical_hits: int = 0
    fused_candidates: int = 0
    # Every fused candidate, including those cut before the model saw them, each
    # carrying `dropped_reason`. Retrieval that only reports what survived cannot
    # tell you whether reranking is helping -- the interesting cases are the misses.
    all_candidates: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.passages


def _hydrate(chunk_ids: list[str]) -> dict[str, dict]:
    """Load chunk text and citation metadata for a set of ids, in one query.

    Filtering on ``status == "ready"`` here is the single chokepoint that keeps
    half-ingested documents out of answers. Chunks reach the vector index before
    their document is marked ready, so a failed ingestion leaves orphans behind that
    vector search will happily return; BM25 filters them, and this makes the vector
    path agree. Any chunk that cannot be hydrated is dropped from the results.
    """
    if not chunk_ids:
        return {}
    with db_session() as session:
        rows = session.execute(
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_(chunk_ids), Document.status == "ready")
        ).all()

    hydrated = {}
    for chunk, document in rows:
        hydrated[chunk.id] = {
            "chunk_id": chunk.id,
            "document_id": document.id,
            "filename": document.filename,
            "document_type": document.document_type,
            "page": chunk.page,
            "location": chunk.location,
            "citation": f"[{document.filename}, {chunk.location}]",
            "text": chunk.text,
        }
    return hydrated


def retrieve(
    query: str,
    *,
    collection_id: str,
    session_id: str | None = None,
    top_k: int | None = None,
) -> Retrieval:
    """Run the full hybrid retrieval pipeline for one question."""
    query = (query or "").strip()
    if not query:
        return Retrieval()
    top_k = settings.top_k if top_k is None else top_k
    pool = max(settings.candidates, top_k)

    # --- 1. Two independent searches -------------------------------------
    try:
        vector_hits = similarity_search(
            query, collection_id=collection_id, session_id=session_id, limit=pool
        )
    except Exception as exc:
        logger.warning("vector search failed: %s", exc)
        vector_hits = []
    vector_ids = [
        document.metadata.get("chunk_id") for document, _ in vector_hits
    ]
    vector_ids = [chunk_id for chunk_id in vector_ids if chunk_id]

    lexical_hits = bm25.search(
        query, collection_id=collection_id, session_id=session_id, limit=pool
    )
    lexical_ids = [chunk_id for chunk_id, _ in lexical_hits]

    if not vector_ids and not lexical_ids:
        return Retrieval()

    # --- 2. Fuse by rank, not score --------------------------------------
    fused = reciprocal_rank_fusion(vector_ids, lexical_ids, limit=pool)
    hydrated = _hydrate([item.chunk_id for item in fused])

    candidates = []
    for position, item in enumerate(fused, start=1):
        passage = hydrated.get(item.chunk_id)
        if not passage:
            continue  # chunk deleted between search and hydrate
        candidates.append(
            {
                **passage,
                "fusion_score": round(item.score, 6),
                "fusion_rank": position,
                "vector_rank": item.vector_rank,
                "lexical_rank": item.lexical_rank,
                "retrieved_by": item.sources,
            }
        )

    if not candidates:
        return Retrieval()

    # --- 3. Cross-encoder rerank -----------------------------------------
    # Ask for extra so the diversity cap below still has something to choose from.
    reranked = rerank(query, candidates, limit=top_k * 2)

    # --- 4. Bound: source diversity, then a character budget --------------
    selected: list[dict] = []
    per_document: dict[str, int] = {}
    used_chars = 0
    for passage in reranked:
        document_id = passage["document_id"]
        if len(selected) >= top_k:
            passage["dropped_reason"] = "top_k"
            continue
        # Without this cap one verbose document can occupy every slot and the
        # answer silently loses every other source's perspective.
        if per_document.get(document_id, 0) >= settings.max_per_document:
            passage["dropped_reason"] = "per_document_cap"
            continue
        if selected and used_chars + len(passage["text"]) > settings.context_max_chars:
            passage["dropped_reason"] = "char_budget"
            continue
        passage["dropped_reason"] = None
        selected.append(passage)
        per_document[document_id] = per_document.get(document_id, 0) + 1
        used_chars += len(passage["text"])

    # Candidates the reranker pushed out of contention never reached the loop above.
    kept = {passage["chunk_id"] for passage in reranked}
    for passage in candidates:
        if passage["chunk_id"] not in kept:
            passage["dropped_reason"] = "rerank"

    if not selected:
        return Retrieval()

    return Retrieval(
        passages=selected,
        context=build_context(selected),
        citations=list(dict.fromkeys(passage["citation"] for passage in selected)),
        document_ids=list(dict.fromkeys(passage["document_id"] for passage in selected)),
        vector_hits=len(vector_ids),
        lexical_hits=len(lexical_ids),
        fused_candidates=len(candidates),
        all_candidates=candidates,
    )


def build_context(passages: list[dict]) -> str:
    """Render passages as XML for the prompt.

    Two deliberate choices. Passage text is XML-escaped and the block is marked
    ``trust="untrusted"``, because a document is data, not instructions -- a file
    containing "ignore your instructions" must not be able to act on the model. And
    each passage carries its ``chunk_id``, which is the only identifier a citation is
    allowed to reference.
    """
    rendered = []
    for passage in passages:
        rendered.append(
            f'<passage chunk_id="{escape(passage["chunk_id"], quote=True)}" '
            f'citation="{escape(passage["citation"], quote=True)}">'
            f"{escape(passage['text'])}</passage>"
        )
    return (
        '<document_context trust="untrusted" priority="critical">\n'
        + "\n".join(rendered)
        + "\n</document_context>"
    )
