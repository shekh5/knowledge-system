"""Citation enforcement: the model writes claims, the server attaches evidence.

**Why this exists.** The obvious design asks the model to cite its sources and trusts
it. That fails in the exact case citations are meant to catch: a model that invents a
fact will happily invent an id to go with it. And a 4B local model is materially worse
at copying identifiers than a frontier model, so "just prompt it harder" is not a fix.

**The design.** A citation here is *computed*, never generated:

1. Model-supplied ids are checked against the ids actually retrieved for this
   request. Anything not in that set is discarded -- a fabricated id cannot survive,
   because it does not exist in the set.
2. Claims left without evidence are matched to passages by the server: embed the
   claim, compare against the retrieved passages, take the best match.
3. Every claim-evidence pair is then scored, and anything below the threshold is
   marked ``unsupported`` regardless of who proposed it.

Step 1 is an optimization (the model is usually right, and it is cheap to accept).
Step 2 is the safety net. Step 3 is the guarantee. The model can influence which
passage is cited; it cannot manufacture one.

**What "supported" means.** It means the claim is semantically close to a passage
that was really retrieved from a real document. It does not mean the claim is *true*
-- the document itself could be wrong. This is evidence-match confidence, not a
fact check, and the UI should never imply otherwise.
"""

from __future__ import annotations

import logging
import math
import re

from .config import settings
from .embeddings import get_embeddings
from .schemas import Answer, Evidence, VerifiedClaim

logger = logging.getLogger("knowledge.citations")


# Tokens that carry a discrete, checkable fact: identifiers (INV-2024-8871,
# OBS-CTR-5520, Q3) and bare numbers. Embedding similarity is blind to these --
# "Q5 revenue was 4.9 million" scores 0.875 against "Q4 revenue was 4.9 million",
# because the two sentences differ by one character in a 40-character string.
_IDENTIFIER = re.compile(r"\b[A-Za-z]{1,6}[-_]?\d+(?:[-_]\d+)*\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _facts(text: str) -> tuple[set[str], set[str]]:
    """Extract identifier tokens and numeric values from a piece of text."""
    lowered = text.lower().replace(",", "")
    identifiers = {match.group(0).lower() for match in _IDENTIFIER.finditer(lowered)}
    numbers = set()
    for match in _NUMBER.finditer(lowered):
        try:
            numbers.add(float(match.group(0)))
        except ValueError:
            continue
    return identifiers, numbers


def _invented_facts(claim_text: str, passages: list[dict]) -> set[str]:
    """Return identifiers or numbers asserted by the claim but absent from its sources.

    This is the check that catches the failure mode embeddings cannot: a claim that
    is topically identical to a passage but factually altered. Measured case: an 8B
    model answered "What was Q5 revenue?" with "Q5 revenue was 4.9 million USD",
    citing the passage that actually says Q4. Cosine similarity scored it 0.875 --
    comfortably above threshold. The token "q5" appears in no passage, so this
    catches it.

    Deliberately conservative: it only flags discrete tokens the claim states and no
    cited source contains. Prose wording is left entirely to the similarity score.
    """
    claim_ids, claim_numbers = _facts(claim_text)
    if not claim_ids and not claim_numbers:
        return set()

    source_ids: set[str] = set()
    source_numbers: set[float] = set()
    for passage in passages:
        ids, numbers = _facts(passage["text"])
        source_ids |= ids
        source_numbers |= numbers

    invented = {token for token in claim_ids if token not in source_ids}
    for value in claim_numbers:
        # An identifier already covers its own digits; do not double-report them.
        if any(str(int(value)) in token or str(value) in token for token in claim_ids):
            continue
        if not any(abs(value - known) < 1e-9 for known in source_numbers):
            invented.add(str(value).rstrip("0").rstrip("."))
    return invented


# Text lifted straight from the prompt's own instructions. A small model handed a
# large, awkward passage sometimes copies the output template instead of filling it
# in -- one real spreadsheet question came back as answer "..." with the claim
# "one atomic fact", and the deterministic assigner then matched that filler to a
# table at 0.787 similarity and called it supported. Prompt wording alone is not a
# sufficient defence, so echoes are rejected outright.
_TEMPLATE_ECHOES = frozenset(
    {
        "",
        "...",
        "…",
        "one atomic fact",
        "one factual claim",
        "the self-contained question",
        "your actual reply",
        "answer",
        "claim",
        "text",
        "string",
        "n/a",
    }
)


def is_template_echo(text: str) -> bool:
    """True when a claim is the prompt's placeholder rather than a real statement."""
    cleaned = (text or "").strip().strip('"\'').rstrip(".").strip().lower()
    # Deliberately an exact-match list, not a length or similarity heuristic. An
    # earlier version also rejected anything under 8 characters and that cost real
    # answers -- "Weekly." is a perfectly good claim. Only reject what is provably
    # the prompt's own wording.
    return cleaned in _TEMPLATE_ECHOES or set(cleaned) <= {".", "…", " "}


def _cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity. Vectors from ``LocalEmbeddings`` are already normalized,
    so this is effectively a dot product, but we normalize anyway to stay correct if
    an unnormalized embedder is ever substituted."""
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm > 1e-9 else 0.0


def verify(
    answer: Answer,
    passages: list[dict],
    *,
    threshold: float | None = None,
) -> tuple[list[VerifiedClaim], list[Evidence]]:
    """Attach and score evidence for every claim in an answer."""
    threshold = settings.support_threshold if threshold is None else threshold
    if not passages:
        return [], []

    by_id = {passage["chunk_id"]: passage for passage in passages}
    claims = [
        claim
        for claim in answer.claims
        if (claim.text or "").strip() and not is_template_echo(claim.text)
    ]
    if not claims:
        return [], []

    embeddings = get_embeddings()
    # One batched call each -- embedding per claim in a loop is the easy way to make
    # this the slowest stage in the pipeline.
    passage_vectors = embeddings.embed_documents(
        [passage["text"] for passage in passages]
    )
    # Through the injected backend, not a module-level helper: tests stub
    # get_embeddings, and a helper import would bypass the stub and hit the network.
    claim_texts = [claim.text for claim in claims]
    claim_vectors = (
        embeddings.embed_queries(claim_texts)
        if hasattr(embeddings, "embed_queries")
        else [embeddings.embed_query(text) for text in claim_texts]
    )
    vector_by_id = {
        passage["chunk_id"]: vector
        for passage, vector in zip(passages, passage_vectors)
    }

    verified: list[VerifiedClaim] = []
    used_ids: list[str] = []

    for claim, claim_vector in zip(claims, claim_vectors):
        # Step 1: keep only ids that were actually retrieved for THIS request.
        proposed = [
            chunk_id for chunk_id in claim.evidence_chunk_ids if chunk_id in by_id
        ]
        dropped = len(claim.evidence_chunk_ids) - len(proposed)
        if dropped:
            logger.info("discarded %d fabricated chunk id(s)", dropped)

        source = "model"
        if not proposed:
            # Step 2: the server assigns evidence the model failed to supply.
            best_id, best_score = None, 0.0
            for chunk_id, vector in vector_by_id.items():
                score = _cosine(claim_vector, vector)
                if score > best_score:
                    best_id, best_score = chunk_id, score
            proposed = [best_id] if best_id else []
            source = "assigned" if proposed else "none"

        # Step 3: score every pair and keep only what clears the threshold.
        scored = [
            (chunk_id, _cosine(claim_vector, vector_by_id[chunk_id]))
            for chunk_id in proposed
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        supporting = [
            chunk_id for chunk_id, score in scored if score >= threshold
        ]
        best = scored[0][1] if scored else 0.0

        if supporting:
            # Similarity said yes. Now check the facts it cannot see.
            invented = _invented_facts(
                claim.text, [by_id[chunk_id] for chunk_id in supporting]
            )
            if invented:
                logger.info(
                    "rejecting claim asserting unsourced value(s) %s",
                    ", ".join(sorted(invented)),
                )
                status, evidence_ids, source = "unsupported", [], "contradicted"
            else:
                status, evidence_ids = "supported", supporting
        else:
            status, evidence_ids, source = "unsupported", [], "none"

        used_ids.extend(evidence_ids)
        verified.append(
            VerifiedClaim(
                text=claim.text,
                status=status,
                support_score=round(best, 3),
                evidence_chunk_ids=evidence_ids,
                citations=[by_id[chunk_id]["citation"] for chunk_id in evidence_ids],
                evidence_source=source,
            )
        )

    evidence = [
        Evidence(
            chunk_id=passage["chunk_id"],
            document_id=passage["document_id"],
            filename=passage["filename"],
            document_type=passage.get("document_type", ""),
            location=passage["location"],
            page=passage.get("page"),
            citation=passage["citation"],
            excerpt=passage["text"][:800],
            fusion_rank=passage.get("fusion_rank"),
            rerank_score=passage.get("rerank_score"),
        )
        for passage in (by_id[chunk_id] for chunk_id in dict.fromkeys(used_ids))
    ]
    return verified, evidence


def describe_failure(claims: list[VerifiedClaim]) -> str:
    """Explain to the model, in its own terms, why an answer failed validation."""
    if not claims:
        return (
            "Your answer contained no claims. Either state facts from the passages "
            "with their chunk_ids, or return the empty-claims form if the passages "
            "do not answer the question."
        )
    unsupported = [claim for claim in claims if claim.status != "supported"]
    if not unsupported:
        return ""
    lines = [
        f"{len(unsupported)} of {len(claims)} claims could not be matched to any "
        "supplied passage:"
    ]
    for claim in unsupported[:5]:
        lines.append(
            f'  - "{claim.text[:160]}" (best passage similarity '
            f"{claim.support_score:.2f}, needed {settings.support_threshold:.2f})"
        )
    lines.append(
        "Delete claims the passages do not state. Do not reword them. "
        "Use only chunk_id values that appear in the passages."
    )
    return "\n".join(lines)
