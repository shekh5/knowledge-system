"""BM25 keyword search over a collection.

This is *actual* BM25 (Okapi BM25, via ``rank_bm25``), which matters. Postgres's
``ts_rank_cd`` is a different ranking function -- it has no document-length
normalization and no term-saturation curve, so a term repeated twenty times keeps
adding score. BM25 saturates, which is why it handles long chunks sensibly.

**Why keyword search at all, when we have embeddings?** Vectors are good at meaning
and bad at exact rare strings. Ask for invoice ``INV-2024-8871`` and an embedding
model returns things that look vaguely invoice-ish, because that token was never in
its training vocabulary and gets shredded into meaningless subwords. BM25 finds it
instantly. The two methods fail in opposite directions, which is the whole argument
for running both.

**Scaling.** The index is built in memory per collection and rebuilt when the corpus
changes. Measured on this project's scale that is fast; expect roughly a second per
100k chunks. Past a few hundred thousand chunks, move to a persistent index -- the
``search`` signature here is what you would keep.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy import select

from ..db import Chunk, Document, db_session

logger = logging.getLogger("knowledge.bm25")

# Tokens shorter than 2 characters carry no signal; \w keeps digits and unicode
# letters, so identifiers like "INV-2024-8871" survive as ["inv", "2024", "8871"].
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

# Stopwords are removed from both the corpus and the query, which must stay
# consistent or the corpus statistics stop describing what is actually searched.
#
# This is not cosmetic. Without it, "how did the topline grow?" matches any chunk
# containing "the", BM25 ranks that chunk first, and fusion then *rewards* it for
# being found by both rankers -- promoting an irrelevant passage to the top on the
# strength of a stopword. Measured on this project's own test corpus.
#
# Hindi/romanized terms are included because this project's users write Hinglish
# ("iska matlab kya hai", "isko samjhao").
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can did do does for from had has have how
    if in into is it its of on or that the their then there these they this to
    was were what when where which who why will with would you your
    aur bhi hai hain ho hona iska iske isko ismein ka ke ki kya kyu mein nahi
    par se tha the ye yeh
    """.split()
)


def tokenize(value: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = [token for token in _TOKEN.findall(value.lower()) if len(token) > 1]
    if keep_stopwords:
        return tokens
    return [token for token in tokens if token not in STOPWORDS]


@dataclass
class _Index:
    chunk_ids: list[str]
    session_ids: list[str]
    bm25: BM25Okapi


_indexes: dict[str, _Index] = {}
_lock = threading.Lock()


def invalidate(collection_id: str) -> None:
    """Drop the cached index for a collection after its corpus changes."""
    with _lock:
        _indexes.pop(collection_id, None)


def invalidate_all_collections() -> None:
    """Drop every cached index. Used after a reindex rewrites the whole corpus."""
    with _lock:
        _indexes.clear()


def _build(collection_id: str) -> _Index | None:
    """Read every ready chunk in the collection and build the BM25 index."""
    with db_session() as session:
        rows = session.execute(
            select(Chunk.id, Chunk.text, Document.session_id)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Chunk.collection_id == collection_id,
                Document.status == "ready",
            )
            .order_by(Chunk.document_id, Chunk.ordinal)
        ).all()

    if not rows:
        return None

    corpus = [tokenize(text) for _, text, _ in rows]
    # rank_bm25 divides by average document length; an all-empty corpus would
    # produce a zero denominator.
    if not any(corpus):
        return None

    logger.info("built BM25 index for %s over %d chunks", collection_id, len(rows))
    return _Index(
        chunk_ids=[row[0] for row in rows],
        session_ids=[row[2] or "" for row in rows],
        bm25=BM25Okapi(corpus),
    )


def _get_index(collection_id: str) -> _Index | None:
    index = _indexes.get(collection_id)
    if index is not None:
        return index
    with _lock:
        if collection_id not in _indexes:
            built = _build(collection_id)
            if built is None:
                return None
            _indexes[collection_id] = built
        return _indexes[collection_id]


def search(
    query: str,
    *,
    collection_id: str,
    session_id: str | None = None,
    limit: int,
) -> list[tuple[str, float]]:
    """Return ``(chunk_id, score)`` ranked best-first. Higher scores are better."""
    terms = tokenize(query)
    if not terms:
        return []
    index = _get_index(collection_id)
    if index is None:
        return []

    scores = index.bm25.get_scores(terms)
    ranked: list[tuple[str, float]] = []
    for chunk_id, chunk_session, score in zip(index.chunk_ids, index.session_ids, scores):
        if score <= 0:
            continue
        # Session-scoped uploads stay inside their conversation; permanent library
        # documents (empty session) are always visible.
        if session_id is not None and chunk_session and chunk_session != session_id:
            continue
        ranked.append((chunk_id, float(score)))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:limit]
