"""Reciprocal Rank Fusion.

The problem RRF solves: BM25 returns scores like 14.7 and pgvector returns cosine
*distances* like 0.23. They have different units, different directions (higher-better
vs lower-better), and different distributions that shift with every query. Any attempt
to normalize them into a common scale requires picking a conversion with no principled
justification, and the choice quietly decides your results.

RRF sidesteps the whole problem by throwing the scores away and keeping only
*positions*. A document ranked 1st by either method contributes ``weight / (k + 1)``.
That is comparable across any two rankers, forever.

    score(d) = sum over rankers of  weight_r / (k + rank_r(d))

``k`` (default 60, from the original paper) damps the difference between the top ranks
so that one ranker's confident first place cannot single-handedly beat broad agreement
across both. Being 2nd and 3rd usually beats being 1st and absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import settings


@dataclass
class Fused:
    chunk_id: str
    score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None
    sources: list[str] = field(default_factory=list)

    @property
    def found_by_both(self) -> bool:
        return self.vector_rank is not None and self.lexical_rank is not None


def reciprocal_rank_fusion(
    vector_ids: list[str],
    lexical_ids: list[str],
    *,
    limit: int,
    k: int | None = None,
    semantic_weight: float | None = None,
    lexical_weight: float | None = None,
) -> list[Fused]:
    """Fuse two ranked id lists into one, best-first.

    Both inputs must already be ordered best-first. Only order is used; any scores
    the callers held are deliberately discarded.
    """
    k = settings.rrf_k if k is None else k
    w_vec = settings.semantic_weight if semantic_weight is None else semantic_weight
    w_lex = settings.lexical_weight if lexical_weight is None else lexical_weight

    merged: dict[str, Fused] = {}

    for rank, chunk_id in enumerate(vector_ids, start=1):
        entry = merged.setdefault(chunk_id, Fused(chunk_id=chunk_id, score=0.0))
        entry.score += w_vec / (k + rank)
        entry.vector_rank = rank
        entry.sources.append("vector")

    for rank, chunk_id in enumerate(lexical_ids, start=1):
        entry = merged.setdefault(chunk_id, Fused(chunk_id=chunk_id, score=0.0))
        entry.score += w_lex / (k + rank)
        entry.lexical_rank = rank
        entry.sources.append("bm25")

    ordered = sorted(
        merged.values(),
        # Ties break toward chunks both rankers found: agreement between two
        # independent methods is real evidence, not a coincidence.
        key=lambda item: (item.score, item.found_by_both),
        reverse=True,
    )
    return ordered[:limit]
