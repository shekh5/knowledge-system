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
import queue
import threading
import time
import uuid

from langgraph.graph import END, StateGraph

from ..citations import describe_failure, is_template_echo, verify
from ..config import settings
from ..llm import condense_question, generate_answer
from ..prompts import load_prompt
from ..retrieval.hybrid import build_context, retrieve
from ..schemas import Answer, AnswerResult
from .state import GraphState

logger = logging.getLogger("knowledge.graph")

NO_ANSWER = "The documents provided do not contain this information."


def condense_node(state: GraphState) -> dict:
    """Rewrite a follow-up so it can be searched for.

    Passing history to the *answer* prompt is not enough. Retrieval runs first, and
    BM25 and vector search on the literal string "and what about Q4?" match nothing
    useful -- the words that carry the meaning are in the previous turn, not this one.
    So the question is made standalone here, before any search happens.

    Only reached when history is non-empty, so single-turn asks pay nothing.
    """
    history = state.get("history") or []
    question = state["question"]
    rendered = "\n".join(
        f"{turn.get('role', 'user')}: {turn.get('content', '')}" for turn in history[-6:]
    )
    try:
        spec = load_prompt("condense", settings.condense_prompt_version)
        rewritten = condense_question(spec.render(history=rendered, question=question))
    except Exception as exc:
        logger.warning("condense failed (%s); searching with the raw question", exc)
        return {"condensed_question": question}

    # A model that returns nothing, or rambles, is worse than no rewriting at all.
    if not rewritten or len(rewritten) > 500:
        return {"condensed_question": question}
    logger.info("condensed %r -> %r", question, rewritten)
    return {"condensed_question": rewritten}


def retrieve_node(state: GraphState) -> dict:
    result = retrieve(
        state.get("condensed_question") or state["question"],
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
            "search_query": state.get("condensed_question") or state["question"],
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

    # The model copied the output template instead of filling it in. Repairing is
    # right here: the passages may well contain the answer, it just did not write one.
    if is_template_echo(answer.answer):
        return {
            "claims": [],
            "evidence": [],
            "problem": (
                "Your reply repeated the instructions instead of answering. Write the "
                "actual answer in `answer`, and state each fact in full in `claims`."
            ),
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


def _needs_condensing(state: GraphState) -> str:
    """Only rewrite when there is a prior turn to resolve references against."""
    return "condense" if state.get("history") else "retrieve"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("condense", condense_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("enforce", enforce_node)
    graph.add_node("repair", repair_node)
    graph.add_node("finalize", finalize_node)

    graph.set_conditional_entry_point(
        _needs_condensing, {"condense": "condense", "retrieve": "retrieve"}
    )
    graph.add_edge("condense", "retrieve")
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
    history: list[dict] | None = None,
    record: bool = True,
) -> AnswerResult:
    """Run one question through the graph and return the verified result.

    ``history`` defaults to None, so every existing single-turn caller -- the plain
    /kb/ask endpoint and eval/run_eval.py -- skips the condense step entirely and
    behaves exactly as before.
    """
    started = time.perf_counter()
    final = get_graph().invoke(initial_state(question, collection_id, session_id, top_k, history))

    latency_ms = (time.perf_counter() - started) * 1000
    result = build_result(question, final, latency_ms)
    if record:
        _record(result)
    return result


def initial_state(
    question: str,
    collection_id: str,
    session_id: str | None,
    top_k: int | None,
    history: list[dict] | None,
) -> dict:
    return {
        "question": question,
        "collection_id": collection_id,
        "session_id": session_id,
        "top_k": top_k or settings.top_k,
        "history": (history or [])[-settings.history_turns :],
    }


def build_result(question: str, final: dict, latency_ms: float) -> AnswerResult:
    """Assemble the API response from the graph's final state."""
    claims = final.get("claims") or []
    return AnswerResult(
        request_id=str(uuid.uuid4()),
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


# Node name -> what the user sees while it runs.
STAGE_LABELS = {
    "condense": "understanding the follow-up",
    "retrieve": "searching documents",
    "generate": "reading sources",
    "enforce": "verifying citations",
    "repair": "correcting unsupported claims",
    "finalize": "finishing",
}


def stream_answer(
    question: str,
    *,
    collection_id: str,
    session_id: str | None = None,
    top_k: int | None = None,
    history: list[dict] | None = None,
    record: bool = True,
):
    """Yield ``(kind, payload)`` events as the pipeline runs.

    Kinds: ``stage`` (a node started), ``draft`` (readable answer text as the model
    writes it), ``result`` (the verified AnswerResult), ``error``.

    The graph runs on a worker thread feeding a queue, rather than the generator
    driving it directly, because token deltas arrive *during* the generate node -- a
    plain ``graph.stream()`` loop could only flush them after that node finished, which
    is precisely when streaming stops being useful.

    ``draft`` text is provisional. Citations are enforced after generation and the
    repair loop can rewrite an answer completely, so the caller must present drafts as
    unverified and replace them with the ``result`` payload.
    """
    from ..llm import AnswerTextStream, token_sink

    events: queue.Queue = queue.Queue()
    started = time.perf_counter()

    def run() -> None:
        extractor = AnswerTextStream()

        def on_token(delta: str) -> None:
            text = extractor.feed(delta)
            if text:
                events.put(("draft", text))

        reset = token_sink.set(on_token)
        try:
            state = initial_state(question, collection_id, session_id, top_k, history)
            final: dict = {}
            for update in get_graph().stream(state, stream_mode="updates"):
                for node, payload in update.items():
                    events.put(("stage", {"node": node, "label": STAGE_LABELS.get(node, node)}))
                    if isinstance(payload, dict):
                        final.update(payload)
                    # A repair rewrites the answer, so the draft so far is now stale.
                    if node == "repair":
                        extractor = AnswerTextStream()
                        events.put(("draft_reset", None))
            result = build_result(question, final, (time.perf_counter() - started) * 1000)
            if record:
                _record(result)
            events.put(("result", result))
        except Exception as exc:  # pragma: no cover - surfaced to the client
            logger.exception("streaming answer failed")
            events.put(("error", str(exc)[:300]))
        finally:
            token_sink.reset(reset)
            events.put((None, None))

    threading.Thread(target=run, daemon=True).start()

    while True:
        kind, payload = events.get()
        if kind is None:
            return
        yield kind, payload
