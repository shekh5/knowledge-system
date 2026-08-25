"""Streaming, condensing, and retrieval-trace logic.

All pure: no database, no model, no network.
"""

from __future__ import annotations

from knowledge.llm import AnswerTextStream


def _run(chunks: list[str]) -> str:
    stream = AnswerTextStream()
    return "".join(stream.feed(chunk) for chunk in chunks)


# --- the JSON answer extractor -------------------------------------------
#
# The model streams JSON, not prose. Showing raw tokens would put
# '{"answer": "Q3 rev' on screen, so the readable value has to be pulled out of
# partial JSON -- which never parses, hence a character state machine.


def test_extracts_answer_from_a_single_chunk():
    assert _run(['{"answer": "Q3 revenue was 4.2M", "claims": []}']) == "Q3 revenue was 4.2M"


def test_survives_a_split_inside_the_key():
    assert _run(['{"ans', 'wer": "hello", "claims": []}']) == "hello"


def test_survives_a_split_inside_the_value():
    assert _run(['{"answer": "Q3 rev', "enue was ", '4.2M"}']) == "Q3 revenue was 4.2M"


def test_split_between_backslash_and_escaped_character():
    """The nastiest boundary: escape state must survive across feed() calls."""
    assert _run(['{"answer": "He said \\', '"hi\\" there"}']) == 'He said "hi" there'


def test_unicode_escape_split_across_chunks():
    assert _run(['{"answer": "caf\\u00', 'e9 open"}']) == "café open"


def test_newline_and_tab_escapes():
    assert _run(['{"answer": "line1\\nline2\\ttabbed"}']) == "line1\nline2\ttabbed"


def test_stops_at_the_closing_quote():
    """Claims follow the answer; none of that text may leak into the draft."""
    out = _run(['{"answer": "done", "claims": [{"text": "leaked", "evidence_chunk_ids": []}]}'])
    assert out == "done"
    assert "leaked" not in out


def test_ignores_everything_before_the_answer_key():
    assert _run(['{"claims": [], "answer": "after"}']) == "after"


def test_reports_finished_once_the_string_closes():
    stream = AnswerTextStream()
    stream.feed('{"answer": "x"}')
    assert stream.finished is True
    assert stream.feed('more') == ""


def test_empty_and_partial_input_is_safe():
    stream = AnswerTextStream()
    assert stream.feed("") == ""
    assert stream.feed('{"ans') == ""
    assert stream.finished is False


def test_character_by_character_matches_whole_string():
    payload = '{"answer": "streamed one char at a time", "claims": []}'
    assert _run(list(payload)) == "streamed one char at a time"


# --- condense routing -----------------------------------------------------


def test_condense_is_skipped_without_history():
    """Single-turn asks and eval/run_eval.py must pay no extra model call."""
    from knowledge.graph.build import _needs_condensing

    assert _needs_condensing({"question": "q"}) == "retrieve"
    assert _needs_condensing({"question": "q", "history": []}) == "retrieve"


def test_condense_runs_when_history_exists():
    from knowledge.graph.build import _needs_condensing

    state = {"question": "and Q4?", "history": [{"role": "user", "content": "Q3?"}]}
    assert _needs_condensing(state) == "condense"


def test_condense_falls_back_to_the_raw_question_when_the_model_fails(monkeypatch):
    """A failed rewrite must not fail the request -- search the raw question instead."""
    from knowledge.graph import build

    def boom(_prompt):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(build, "condense_question", boom)
    state = {"question": "and what about Q4?", "history": [{"role": "user", "content": "Q3?"}]}
    assert build.condense_node(state) == {"condensed_question": "and what about Q4?"}


def test_condense_rejects_a_rambling_rewrite(monkeypatch):
    """Small models sometimes explain instead of answering; a 600-char 'question'
    would poison retrieval, so the original is kept."""
    from knowledge.graph import build

    monkeypatch.setattr(build, "condense_question", lambda _p: "x" * 600)
    state = {"question": "and Q4?", "history": [{"role": "user", "content": "Q3?"}]}
    assert build.condense_node(state)["condensed_question"] == "and Q4?"


def test_condense_uses_the_rewrite_when_it_is_sane(monkeypatch):
    from knowledge.graph import build

    monkeypatch.setattr(build, "condense_question", lambda _p: "What was Q4 revenue?")
    state = {"question": "and Q4?", "history": [{"role": "user", "content": "Q3 revenue?"}]}
    assert build.condense_node(state)["condensed_question"] == "What was Q4 revenue?"
