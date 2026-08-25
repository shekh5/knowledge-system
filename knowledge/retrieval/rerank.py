"""Cross-encoder reranking.

**The distinction that makes this work.** The embedding model is a *bi-encoder*: it
reads the question and the passage separately, turning each into a vector, and
compares the vectors. Because passages are encoded ahead of time, search is a fast
index lookup -- but the model never actually sees the question and the passage
together, so it can only approximate their relationship.

A *cross-encoder* reads the question and the passage **concatenated, in one forward
pass**, with full attention between them. It can notice that a passage mentions
revenue but for the wrong quarter. That is far more accurate and far more expensive:
one model pass per (question, passage) pair, with nothing precomputable.

So the pipeline does both, in the only order that is affordable: retrieve ~30
candidates cheaply, then spend the cross-encoder on those 30 to pick the best 6.
Analogy: you skim titles to pull ten books off the shelf, then actually read those
ten to choose three. Reading all million books was never an option.

``KB_RERANKER`` selects ``local`` (default, free, offline), ``cohere`` (hosted, needs
a key), or ``off`` (fusion order passes through, for measuring what reranking buys).
"""

from __future__ import annotations

import logging
import threading

from ..config import settings

logger = logging.getLogger("knowledge.rerank")

_cross_encoder = None
_lock = threading.Lock()


def _local_model():
    """Load the cross-encoder once. Roughly 0.5 GB resident for bge-reranker-base."""
    global _cross_encoder
    if _cross_encoder is None:
        with _lock:
            if _cross_encoder is None:
                from sentence_transformers import CrossEncoder

                logger.info("loading cross-encoder %s", settings.rerank_model)
                _cross_encoder = CrossEncoder(settings.rerank_model)
    return _cross_encoder


def _rerank_local(query: str, passages: list[dict]) -> list[float]:
    pairs = [(query, passage["text"]) for passage in passages]
    scores = _local_model().predict(pairs, show_progress_bar=False)
    return [float(score) for score in scores]


def _rerank_cohere(query: str, passages: list[dict]) -> list[float]:
    try:
        import cohere
    except ImportError as exc:  # pragma: no cover - optional path
        raise RuntimeError(
            "KB_RERANKER=cohere requires the cohere package: pip install cohere"
        ) from exc

    client = cohere.ClientV2()
    response = client.rerank(
        model=settings.cohere_rerank_model,
        query=query,
        documents=[passage["text"] for passage in passages],
        top_n=len(passages),
    )
    # Cohere returns only the ranked subset, so map results back by index.
    scores = [0.0] * len(passages)
    for result in response.results:
        scores[result.index] = float(result.relevance_score)
    return scores


def rerank(query: str, passages: list[dict], *, limit: int | None = None) -> list[dict]:
    """Reorder passages by cross-encoder relevance, best-first.

    Each passage dict gains ``rerank_score`` and keeps its ``fusion_rank`` so the two
    orderings can be compared in traces and in the eval harness. Returns at most
    ``limit`` passages (default ``KB_TOP_K``).
    """
    limit = settings.top_k if limit is None else limit
    if not passages:
        return []

    for position, passage in enumerate(passages, start=1):
        passage.setdefault("fusion_rank", position)

    mode = settings.reranker
    if mode == "off" or len(passages) == 1:
        for passage in passages:
            passage["rerank_score"] = None
        return passages[:limit]

    try:
        scores = _rerank_cohere(query, passages) if mode == "cohere" else _rerank_local(
            query, passages
        )
    except Exception as exc:
        # A reranker failure must degrade to fusion order, never fail the query.
        # Fusion order is already decent; losing the answer entirely is not.
        logger.warning("reranking failed (%s); falling back to fusion order", exc)
        for passage in passages:
            passage["rerank_score"] = None
        return passages[:limit]

    for passage, score in zip(passages, scores):
        passage["rerank_score"] = score

    ranked = sorted(passages, key=lambda item: item["rerank_score"], reverse=True)
    for position, passage in enumerate(ranked, start=1):
        passage["rerank_position"] = position
    return ranked[:limit]
