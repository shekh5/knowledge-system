"""The answering state machine.

    retrieve ──> generate ──> enforce ──┬── grounded ──> finalize
                    ^                   │
                    └──── repair <──────┘  (bounded)

This is a graph rather than a chain because of the loop. ``enforce`` can send work
*back* to ``generate`` with a description of what was wrong, up to
``KB_MAX_REPAIR_ATTEMPTS`` times. A linear chain cannot express that; a hand-written
loop can, but then the retry policy is tangled through the business logic instead of
being one declared edge.

Failure is always an answer, never an exception: if retrieval finds nothing, or the
model cannot produce supported claims, the pipeline returns an honest "the documents
do not contain this" rather than an error or a guess.
"""

from __future__ import annotations

import logging
import time
import uuid

from langgraph.graph import END, StateGraph

from ..citations import describe_failure, verify
from ..config import settings
from ..llm import generate_answer
from ..prompts import load_prompt
from ..retrieval.hybrid import build_context, retrieve
from ..schemas import Answer, AnswerResult
from .state import GraphState

logger = logging.getLogger("knowledge.graph")

NO_ANSWER = "The documents provided do not contain this information."


def retrieve_node(state: GraphState) -> dict:
    result = retrieve(
        state["question"],
        collection_id=state["collection_id"],
        session_id=state.get("session_id"),
        top_k=state.get("top_k") or settings.top_k,
    )
    return {
        "passages": result.passages,
        "context": result.context,
        "retrieval_stats": {
            "vector_hits": result.vector_hits,
            "lexical_hits": result.lexical_hits,
            "fused_candidates": result.fused_candidates,
            "selected": len(result.passages),
            "reranker": settings.reranker,
        },
        "repair_attempts": 0,
    }


def generate_node(state: GraphState) -> dict:
    passages = state.get("passages") or []
    if not passages:
        return {"answer": None, "generation_error": "no passages retrieved"}

    problem = state.get("problem") or ""
    if problem:
        prompt_spec = load_prompt("repair", settings.repair_prompt_version)
        prompt = prompt_spec.render(
            problem=problem,
            previous=(state.get("raw_response") or "")[:2000],
            question=state["question"],
            context=state["context"],
        )
    else:
        prompt_spec = load_prompt("answer", settings.answer_prompt_version)
        prompt = prompt_spec.render(
            question=state["question"],
            context=state["context"],
        )

    try:
        answer, raw = generate_answer(prompt)
        return {
            "answer": answer,
            "raw_response": raw,
            "generation_error": "",
            "prompt_name": prompt_spec.name,
            "prompt_version": prompt_spec.version,
            "prompt_sha256": prompt_spec.sha256,
            "prompt_git_commit": prompt_spec.git_commit,
        }
    except Exception as exc:
        logger.warning("generation failed: %s", exc)
        return {
            "answer": None,
            "raw_response": "",
            "generation_error": str(exc)[:500],
            "prompt_name": prompt_spec.name,
            "prompt_version": prompt_spec.version,
            "prompt_sha256": prompt_spec.sha256,
            "prompt_git_commit": prompt_spec.git_commit,
        }


def enforce_node(state: GraphState) -> dict:
    answer: Answer | None = state.get("answer")
    passages = state.get("passages") or []

    if answer is None:
        return {
            "claims": [],
            "evidence": [],
            "problem": state.get("generation_error")
            or "the model did not return a usable JSON object",
        }

    # An explicit "not in the documents" reply is a correct outcome, not a failure.
    # Retrying it would only pressure the model into inventing something.
    if not answer.claims:
        return {"claims": [], "evidence": [], "problem": ""}

    claims, evidence = verify(answer, passages)
    return {
        "claims": claims,
        "evidence": evidence,
        "problem": describe_failure(claims),
    }


def repair_node(state: GraphState) -> dict:
    return {"repair_attempts": state.get("repair_attempts", 0) + 1}


def finalize_node(state: GraphState) -> dict:
    answer: Answer | None = state.get("answer")
    claims = state.get("claims") or []
    supported = [claim for claim in claims if claim.status == "supported"]

    if answer is None:
        return {"final_answer": NO_ANSWER, "grounded": False}

    # The model said it found nothing, and we believe it.
    if not claims:
        return {"final_answer": answer.answer or NO_ANSWER, "grounded": False}

    if not supported:
        # Every claim failed verification. Returning the prose anyway would present
        # unverified assertions as if they were sourced.
        return {
            "final_answer": (
                "I found related passages but could not verify any specific claim "
                "against them, so I will not assert an answer."
            ),
            "grounded": False,
        }

    return {"final_answer": answer.answer, "grounded": True}


def _route_after_enforce(state: GraphState) -> str:
    """Repair only when there is a stated problem and attempts remain."""
    if not state.get("problem"):
        return "finalize"
    if state.get("repair_attempts", 0) >= settings.max_repair_attempts:
        return "finalize"
    return "repair"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("enforce", enforce_node)
    graph.add_node("repair", repair_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "enforce")
    graph.add_conditional_edges(
        "enforce",
        _route_after_enforce,
        {"repair": "repair", "finalize": "finalize"},
    )
    graph.add_edge("repair", "generate")
    graph.add_edge("finalize", END)
    return graph.compile()


_compiled = None


def get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled


def answer_question(
    question: str,
    *,
    collection_id: str,
    session_id: str | None = None,
    top_k: int | None = None,
    record: bool = True,
) -> AnswerResult:
    """Run one question through the graph and return the verified result."""
    started = time.perf_counter()
    request_id = str(uuid.uuid4())

    final = get_graph().invoke(
        {
            "question": question,
            "collection_id": collection_id,
            "session_id": session_id,
            "top_k": top_k or settings.top_k,
        }
    )

    claims = final.get("claims") or []
    latency_ms = (time.perf_counter() - started) * 1000
    result = AnswerResult(
        request_id=request_id,
        question=question,
        answer=final.get("final_answer") or NO_ANSWER,
        grounded=bool(final.get("grounded")),
        claims=claims,
        evidence=final.get("evidence") or [],
        citations=list(
            dict.fromkeys(
                citation for claim in claims for citation in claim.citations
            )
        ),
        prompt_name=final.get("prompt_name", ""),
        prompt_version=final.get("prompt_version", ""),
        prompt_sha256=final.get("prompt_sha256", ""),
        prompt_git_commit=final.get("prompt_git_commit", ""),
        llm_model=settings.llm_model,
        repair_attempts=final.get("repair_attempts", 0),
        retrieval=final.get("retrieval_stats") or {},
        latency_ms=round(latency_ms, 1),
    )

    if record:
        _record(result)
    return result


def _record(result: AnswerResult) -> None:
    """Persist which prompt version produced this answer. Never fails the request."""
    try:
        from ..db import PromptRun, db_session

        with db_session() as session:
            session.add(
                PromptRun(
                    request_id=result.request_id,
                    prompt_name=result.prompt_name,
                    prompt_version=result.prompt_version,
                    content_sha256=result.prompt_sha256,
                    git_commit=result.prompt_git_commit,
                    llm_model=result.llm_model,
                    question=result.question[:4000],
                    answer=result.answer[:4000],
                    claim_count=len(result.claims),
                    supported_count=sum(
                        1 for claim in result.claims if claim.status == "supported"
                    ),
                    repair_attempts=result.repair_attempts,
                    latency_ms=result.latency_ms,
                )
            )
    except Exception as exc:
        logger.warning("could not record prompt run: %s", exc)


__all__ = ["answer_question", "build_graph", "build_context", "get_graph", "NO_ANSWER"]
