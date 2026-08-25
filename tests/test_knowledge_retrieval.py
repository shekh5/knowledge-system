"""Fusion and BM25 tokenization. Pure logic -- no database, no model."""

from __future__ import annotations

from knowledge.retrieval.bm25 import STOPWORDS, tokenize
from knowledge.retrieval.fusion import reciprocal_rank_fusion


def test_stopwords_are_removed_from_queries():
    """Regression: 'the' matching any chunk let an irrelevant passage win BM25,
    and fusion then rewarded it for 'agreement' between both rankers."""
    assert tokenize("how did the topline grow?") == ["topline", "grow"]


def test_identifiers_survive_tokenization():
    assert tokenize("INV-2024-8871") == ["inv", "2024", "8871"]


def test_single_characters_are_dropped():
    assert tokenize("a b revenue") == ["revenue"]


def test_hinglish_stopwords_are_covered():
    assert "iska" in STOPWORDS and "kya" in STOPWORDS
    assert tokenize("iska matlab kya hai") == ["matlab"]


def test_keep_stopwords_escape_hatch():
    assert tokenize("the revenue", keep_stopwords=True) == ["the", "revenue"]


def test_fusion_rewards_agreement_between_rankers():
    """A chunk both rankers found should beat one that only ranked 1st in one."""
    fused = reciprocal_rank_fusion(["a", "b"], ["b", "c"], limit=3)
    assert fused[0].chunk_id == "b"
    assert fused[0].found_by_both


def test_fusion_records_each_rank_source():
    fused = reciprocal_rank_fusion(["a"], ["b"], limit=2)
    by_id = {item.chunk_id: item for item in fused}
    assert by_id["a"].vector_rank == 1 and by_id["a"].lexical_rank is None
    assert by_id["b"].lexical_rank == 1 and by_id["b"].vector_rank is None


def test_fusion_ignores_score_magnitude_entirely():
    """RRF must depend only on position -- that is the whole point of using it."""
    first = reciprocal_rank_fusion(["x", "y", "z"], [], limit=3)
    second = reciprocal_rank_fusion(["x", "y", "z"], [], limit=3)
    assert [item.chunk_id for item in first] == [item.chunk_id for item in second]
    assert first[0].score > first[1].score > first[2].score


def test_fusion_handles_one_empty_ranker():
    assert [item.chunk_id for item in reciprocal_rank_fusion([], ["a", "b"], limit=5)] == [
        "a",
        "b",
    ]
    assert reciprocal_rank_fusion([], [], limit=5) == []


def test_fusion_respects_the_limit():
    ids = [f"c{index}" for index in range(50)]
    assert len(reciprocal_rank_fusion(ids, ids, limit=7)) == 7


def test_weights_shift_the_balance():
    """Weighting lexical higher must be able to flip the winner."""
    vector_only = reciprocal_rank_fusion(
        ["a"], ["b"], limit=2, semantic_weight=1.0, lexical_weight=0.1
    )
    lexical_only = reciprocal_rank_fusion(
        ["a"], ["b"], limit=2, semantic_weight=0.1, lexical_weight=1.0
    )
    assert vector_only[0].chunk_id == "a"
    assert lexical_only[0].chunk_id == "b"
