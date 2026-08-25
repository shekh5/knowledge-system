"""Citation enforcement.

These are the tests that matter most: they encode the promise that a citation
cannot be fabricated. Embeddings are stubbed so the logic is tested deterministically
rather than against a model's mood.
"""

from __future__ import annotations

import pytest

from knowledge import citations
from knowledge.schemas import Answer, Claim


class StubEmbeddings:
    """Maps text to a fixed vector by keyword, so similarity is predictable.

    'revenue' texts sit on one axis, 'deploy' texts on another, so a revenue claim
    matches the revenue passage exactly (1.0) and the deploy passage not at all (0.0).
    """

    @staticmethod
    def _vector(text: str) -> list[float]:
        lowered = text.lower()
        if "revenue" in lowered:
            return [1.0, 0.0, 0.0]
        if "deploy" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_queries(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(autouse=True)
def stub_embeddings(monkeypatch):
    monkeypatch.setattr(citations, "get_embeddings", lambda: StubEmbeddings())


def _passages():
    return [
        {
            "chunk_id": "doc1:c1",
            "document_id": "doc1",
            "filename": "report.pdf",
            "document_type": "pdf",
            "location": "page 2",
            "page": 2,
            "citation": "[report.pdf, page 2]",
            "text": "Q3 revenue was 4.2 million USD.",
        },
        {
            "chunk_id": "doc1:c2",
            "document_id": "doc1",
            "filename": "report.pdf",
            "document_type": "pdf",
            "location": "page 5",
            "page": 5,
            "citation": "[report.pdf, page 5]",
            "text": "We deploy through GitHub Actions.",
        },
    ]


def test_valid_model_supplied_id_is_accepted():
    answer = Answer(
        answer="Revenue was 4.2M.",
        claims=[Claim(text="Q3 revenue was 4.2 million.", evidence_chunk_ids=["doc1:c1"])],
    )
    claims, evidence = citations.verify(answer, _passages())
    assert claims[0].status == "supported"
    assert claims[0].evidence_source == "model"
    assert claims[0].citations == ["[report.pdf, page 2]"]
    assert [item.chunk_id for item in evidence] == ["doc1:c1"]


def test_fabricated_chunk_id_cannot_survive():
    """The central guarantee. An id that was never retrieved must be discarded --
    and the claim then re-grounded by the server, not silently trusted."""
    answer = Answer(
        answer="Revenue was 4.2M.",
        claims=[
            Claim(
                text="Q3 revenue was 4.2 million.",
                evidence_chunk_ids=["doc9:c99", "totally-made-up"],
            )
        ],
    )
    claims, _ = citations.verify(answer, _passages())
    assert "doc9:c99" not in claims[0].evidence_chunk_ids
    assert "totally-made-up" not in claims[0].evidence_chunk_ids
    # The server found the right passage on its own.
    assert claims[0].status == "supported"
    assert claims[0].evidence_source == "assigned"
    assert claims[0].evidence_chunk_ids == ["doc1:c1"]


def test_missing_ids_are_assigned_by_the_server():
    """A small local model often omits ids entirely. That must still cite correctly."""
    answer = Answer(
        answer="Revenue was 4.2M.",
        claims=[Claim(text="Q3 revenue was 4.2 million.", evidence_chunk_ids=[])],
    )
    claims, _ = citations.verify(answer, _passages())
    assert claims[0].evidence_source == "assigned"
    assert claims[0].evidence_chunk_ids == ["doc1:c1"]


def test_unsupported_claim_is_marked_not_cited():
    """A claim nothing supports must never come back with a citation attached."""
    answer = Answer(
        answer="The CEO lives in Paris.",
        claims=[Claim(text="The CEO lives in Paris.", evidence_chunk_ids=["doc1:c1"])],
    )
    claims, evidence = citations.verify(answer, _passages(), threshold=0.9)
    assert claims[0].status == "unsupported"
    assert claims[0].evidence_chunk_ids == []
    assert claims[0].citations == []
    assert claims[0].evidence_source == "none"
    assert evidence == []


def test_model_pointing_at_the_wrong_passage_is_corrected_by_threshold():
    """Model cites the deploy passage for a revenue claim. Similarity rejects it."""
    answer = Answer(
        answer="Revenue was 4.2M.",
        claims=[Claim(text="Q3 revenue was 4.2 million.", evidence_chunk_ids=["doc1:c2"])],
    )
    claims, _ = citations.verify(answer, _passages(), threshold=0.7)
    assert claims[0].status == "unsupported"


def test_no_passages_yields_no_claims():
    answer = Answer(answer="x", claims=[Claim(text="y", evidence_chunk_ids=[])])
    assert citations.verify(answer, []) == ([], [])


def test_empty_claim_text_is_ignored():
    answer = Answer(answer="x", claims=[Claim(text="   ", evidence_chunk_ids=["doc1:c1"])])
    claims, _ = citations.verify(answer, _passages())
    assert claims == []


def test_evidence_is_deduplicated_across_claims():
    answer = Answer(
        answer="Revenue grew.",
        claims=[
            Claim(text="Q3 revenue was 4.2 million.", evidence_chunk_ids=["doc1:c1"]),
            Claim(text="Revenue reached 4.2 million.", evidence_chunk_ids=["doc1:c1"]),
        ],
    )
    _, evidence = citations.verify(answer, _passages())
    assert len(evidence) == 1


def test_failure_description_lists_the_unsupported_claims():
    answer = Answer(
        answer="x",
        claims=[Claim(text="The CEO lives in Paris.", evidence_chunk_ids=[])],
    )
    claims, _ = citations.verify(answer, _passages(), threshold=0.99)
    problem = citations.describe_failure(claims)
    assert "could not be matched" in problem
    assert "Paris" in problem


def test_no_failure_description_when_everything_is_supported():
    answer = Answer(
        answer="x",
        claims=[Claim(text="Q3 revenue was 4.2 million.", evidence_chunk_ids=["doc1:c1"])],
    )
    claims, _ = citations.verify(answer, _passages())
    assert citations.describe_failure(claims) == ""


# --- the fact guard -------------------------------------------------------
#
# Regression tests for a real measured failure. qwen3:8b answered "What was Q5
# revenue?" with "Q5 revenue was 4.9 million USD", citing the passage that says
# Q4. Cosine similarity scored it 0.875 -- well above the 0.70 threshold -- because
# the two sentences differ by one character. Embeddings cannot catch this class of
# error, so a deterministic token check runs after the similarity check.


def _revenue_passages():
    return [
        {
            "chunk_id": "fin:c1",
            "document_id": "fin",
            "filename": "finance.md",
            "document_type": "markdown",
            "location": "Revenue",
            "page": None,
            "citation": "[finance.md, Revenue]",
            "text": (
                "Q1 revenue was 2.8 million USD. Q3 revenue was 4.2 million USD. "
                "Q4 revenue was 4.9 million USD."
            ),
        }
    ]


def test_invented_quarter_is_rejected_despite_high_similarity():
    from knowledge.citations import _invented_facts

    assert _invented_facts(
        "Q5 revenue was 4.9 million USD.", _revenue_passages()
    ) == {"q5"}


def test_real_quarters_pass_the_fact_guard():
    from knowledge.citations import _invented_facts

    assert _invented_facts("Q4 revenue was 4.9 million USD.", _revenue_passages()) == set()
    assert _invented_facts("Q3 revenue was 4.2 million USD.", _revenue_passages()) == set()


def test_fact_guard_ignores_pure_prose():
    """Wording is the similarity score's job; the guard only checks discrete tokens."""
    from knowledge.citations import _invented_facts

    assert _invented_facts("Revenue grew strongly.", _revenue_passages()) == set()


def test_altered_number_is_rejected():
    from knowledge.citations import _invented_facts

    assert "9.9" in _invented_facts("Q4 revenue was 9.9 million USD.", _revenue_passages())


def test_verify_marks_an_invented_identifier_unsupported(monkeypatch):
    """End to end: a claim that passes similarity but fails the fact guard must not
    come back cited."""

    class HighSimilarity:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_queries(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(citations, "get_embeddings", lambda: HighSimilarity())

    answer = Answer(
        answer="Q5 revenue was 4.9 million USD.",
        claims=[
            Claim(text="Q5 revenue was 4.9 million USD.", evidence_chunk_ids=["fin:c1"])
        ],
    )
    claims, evidence = citations.verify(answer, _revenue_passages())
    assert claims[0].status == "unsupported"
    assert claims[0].evidence_source == "contradicted"
    assert claims[0].citations == []
    assert evidence == []


def test_verify_still_accepts_a_truthful_numeric_claim(monkeypatch):
    class HighSimilarity:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_queries(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(citations, "get_embeddings", lambda: HighSimilarity())

    answer = Answer(
        answer="Q4 revenue was 4.9 million USD.",
        claims=[
            Claim(text="Q4 revenue was 4.9 million USD.", evidence_chunk_ids=["fin:c1"])
        ],
    )
    claims, _ = citations.verify(answer, _revenue_passages())
    assert claims[0].status == "supported"


# --- template echo --------------------------------------------------------
#
# Measured failure: asked about a large numeric spreadsheet, qwen3:4b returned the
# prompt's own output skeleton -- answer "..." with the claim "one atomic fact".
# The deterministic assigner then matched that filler to a table passage at 0.787
# similarity, cleared the 0.70 threshold, and the API reported grounded: True with a
# citation. A confidently cited meaningless answer is the exact failure citations
# exist to prevent, so echoes are rejected before scoring.


def test_placeholder_claims_are_recognised():
    from knowledge.citations import is_template_echo

    for placeholder in ["one atomic fact", "...", "…", "", "   ", '"..."', "N/A", "text"]:
        assert is_template_echo(placeholder), placeholder


def test_real_claims_are_not_flagged():
    from knowledge.citations import is_template_echo

    for real in [
        "Q3 revenue was 4.2 million USD",
        "On-call rotates weekly.",
        "The ANANTAPUR rate is 0.17169426603950372",
    ]:
        assert not is_template_echo(real), real


def test_template_claims_never_reach_verification():
    answer = Answer(
        answer="...",
        claims=[Claim(text="one atomic fact", evidence_chunk_ids=["doc1:c1"])],
    )
    claims, evidence = citations.verify(answer, _passages())
    assert claims == []
    assert evidence == []


def test_echoed_answer_prose_triggers_a_repair():
    """The prose can be an echo even when claims look plausible; the graph must not
    finalise it as an answer."""
    from knowledge.graph.build import enforce_node

    state = {
        "answer": Answer(answer="...", claims=[Claim(text="Q3 revenue was 4.2 million")]),
        "passages": _passages(),
    }
    result = enforce_node(state)
    assert result["claims"] == []
    assert "repeated the instructions" in result["problem"]
