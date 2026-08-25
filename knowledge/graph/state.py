"""Graph state.

LangGraph passes one dict between nodes; each node returns only the keys it changed
and LangGraph merges them. Keeping the whole pipeline's state in a single declared
shape is the main practical benefit over a hand-written loop -- at any point you can
inspect exactly what the pipeline knows.
"""

from __future__ import annotations

from typing import TypedDict

from ..schemas import Answer, Evidence, VerifiedClaim


class GraphState(TypedDict, total=False):
    # --- input ---
    question: str
    collection_id: str
    session_id: str | None
    top_k: int
    # Prior turns as [{"role": "user"|"assistant", "content": str}], oldest first.
    history: list[dict]

    # --- condense ---
    # The follow-up rewritten to stand alone. Retrieval uses this; the answer prompt
    # keeps the user's original wording.
    condensed_question: str

    # --- retrieve ---
    passages: list[dict]
    context: str
    retrieval_stats: dict

    # --- generate ---
    raw_response: str
    answer: Answer | None
    generation_error: str

    # --- enforce ---
    claims: list[VerifiedClaim]
    evidence: list[Evidence]
    problem: str
    repair_attempts: int

    # --- finalize ---
    final_answer: str
    grounded: bool
    prompt_name: str
    prompt_version: str
    prompt_sha256: str
    prompt_git_commit: str
