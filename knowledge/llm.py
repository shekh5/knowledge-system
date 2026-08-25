"""The local generation model, via Ollama.

Two things here exist specifically because the model is small and local:

**Thinking is disabled.** Qwen3 emits ``<think>...</think>`` reasoning by default.
That is wasted tokens and a common source of malformed JSON when the model tries to
reason inside a structured-output constraint.

**Structured output is host-dependent, and that is measured, not assumed.** A local
Ollama honours ``format=<json schema>``; **Ollama Cloud ignores it** -- both the schema
form and plain ``format="json"``, verified with the raw ``ollama`` client so it is the
API and not LangChain. So the schema is sent only where it does something.

That is survivable because the need for it scales inversely with model size.
``qwen3:4b`` without a schema narrates -- *"We are given a question... Let us look for
the answer..."* -- and never emits JSON. ``gpt-oss:120b`` returned valid, correctly
shaped JSON on 3 of 3 attempts from the prompt's example alone. The prompt example is
doing real work on the cloud path, and ``parse_answer`` plus the repair loop remain the
safety net for the occasional miss.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from contextvars import ContextVar

from langchain_ollama import ChatOllama

from .config import settings
from .schemas import Answer, CondensedQuestion

logger = logging.getLogger("knowledge.llm")

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def answer_format() -> dict | None:
    """The JSON schema to constrain generation with, or None if the host ignores it.

    Ollama Cloud silently drops ``format``; sending it anyway would put a constraint in
    the trace that never applied.
    """
    return None if settings.is_cloud_llm else Answer.model_json_schema()


def build_llm(**overrides) -> ChatOllama:
    """Create a ChatOllama client for the configured host.

    Cloud and local are the same client and the same ``format=`` schema mechanism --
    only the base URL and an Authorization header differ. That is why switching
    hosts needs no other change anywhere in the pipeline.
    """
    client_kwargs: dict = {"timeout": settings.llm_timeout_seconds}
    if settings.is_cloud_llm and settings.ollama_api_key:
        client_kwargs["headers"] = {
            "Authorization": f"Bearer {settings.ollama_api_key}"
        }
    kwargs = {
        "model": settings.llm_model,
        "base_url": settings.ollama_base_url,
        "temperature": settings.llm_temperature,
        "client_kwargs": client_kwargs,
        **overrides,
    }
    # num_ctx is a local-runtime knob; the cloud decides its own context handling
    # and rejects the option on some models.
    if not settings.is_cloud_llm:
        kwargs.setdefault("num_ctx", settings.llm_num_ctx)
    try:
        # Supported by langchain-ollama >= 0.3; older versions reject the kwarg.
        return ChatOllama(reasoning=False, **kwargs)
    except TypeError:
        return ChatOllama(**kwargs)


def health() -> dict:
    """Check that the configured Ollama host is reachable and answering."""
    import httpx

    cloud = settings.is_cloud_llm
    wanted = settings.llm_model

    if cloud and not settings.ollama_api_key:
        return {
            "ok": False,
            "model": wanted,
            "host": settings.ollama_base_url,
            "error": "OLLAMA_API_KEY is not set",
            "hint": "run `ollama signin` or create a key at ollama.com/settings/keys",
        }

    headers = (
        {"Authorization": f"Bearer {settings.ollama_api_key}"}
        if cloud and settings.ollama_api_key
        else {}
    )
    try:
        response = httpx.get(
            f"{settings.ollama_base_url.rstrip('/')}/api/tags",
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()
        models = [entry.get("name", "") for entry in response.json().get("models", [])]
    except Exception as exc:
        return {
            "ok": False,
            "model": wanted,
            "host": settings.ollama_base_url,
            "error": f"cannot reach {settings.ollama_base_url}: {exc}",
            "hint": (
                "check OLLAMA_API_KEY and your connection"
                if cloud
                else "run `ollama serve`"
            ),
        }

    # The cloud catalogue is not always enumerated by /api/tags, so an empty or
    # non-matching list there is not proof the model is unavailable.
    present = any(name == wanted or name.split(":")[0] == wanted.split(":")[0] for name in models)
    ok = present or (cloud and not models)
    return {
        "ok": ok,
        "model": wanted,
        "host": settings.ollama_base_url,
        "cloud": cloud,
        "available": models,
        "error": "" if ok else f"model {wanted!r} is not available",
        "hint": "" if ok else (
            "check the model name at ollama.com/search?c=cloud"
            if cloud
            else f"run `ollama pull {wanted}`"
        ),
    }


def strip_reasoning(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def parse_answer(raw: str) -> Answer:
    """Parse a model reply into an ``Answer``, tolerating fences and stray prose.

    Raises ``ValueError`` when nothing usable is present -- the graph turns that into
    a repair attempt rather than a failed request.
    """
    text = strip_reasoning(raw)
    if not text:
        raise ValueError("model returned an empty response")

    candidates = [text]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    # Last resort: the outermost {...} span.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return Answer.model_validate(payload)

    raise ValueError(f"no JSON object found in model response: {text[:200]!r}")


class AnswerTextStream:
    """Pull readable prose out of a JSON token stream, incrementally.

    The answer prompt asks for ``{"answer": "...", "claims": [...]}``, so what the model
    streams is JSON, not prose. Showing raw tokens would put ``{"answer": "Q3 rev`` on
    screen. This walks the stream and emits only the contents of the top-level ``answer``
    string.

    It is a state machine rather than repeated ``json.loads`` attempts because partial
    JSON never parses -- there is nothing to retry until the object closes, which is
    exactly when streaming stops being useful.

    Chunk boundaries fall anywhere, including between a backslash and the character it
    escapes, or midway through a ``\\uXXXX`` sequence, so escape state persists across
    ``feed`` calls. Pure and I/O-free: feed it strings, get strings back.
    """

    _ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}

    def __init__(self) -> None:
        self._buffer = ""            # unconsumed input
        self._in_answer = False      # inside the answer string value
        self._done = False           # answer string closed; ignore everything after
        self._escape = False         # previous character was a backslash
        self._unicode: str | None = None  # hex digits collected so far, or None

    @property
    def finished(self) -> bool:
        return self._done

    def feed(self, chunk: str) -> str:
        """Consume a token chunk and return any newly readable answer text."""
        if self._done or not chunk:
            return ""
        self._buffer += chunk
        out: list[str] = []

        while self._buffer:
            if not self._in_answer:
                start = self._find_answer_start()
                if start is None:
                    # Keep a tail long enough to match a key split across chunks.
                    self._buffer = self._buffer[-32:]
                    break
                self._buffer = self._buffer[start:]
                self._in_answer = True
                continue

            char = self._buffer[0]
            self._buffer = self._buffer[1:]

            if self._unicode is not None:
                self._unicode += char
                if len(self._unicode) == 4:
                    try:
                        out.append(chr(int(self._unicode, 16)))
                    except ValueError:
                        out.append("\ufffd")
                    self._unicode = None
                continue

            if self._escape:
                self._escape = False
                if char == "u":
                    self._unicode = ""
                else:
                    out.append(self._ESCAPES.get(char, char))
                continue

            if char == "\\":
                self._escape = True
                continue
            if char == '"':
                self._done = True
                break
            out.append(char)

        return "".join(out)

    def _find_answer_start(self) -> int | None:
        """Index just past the opening quote of the ``answer`` value, if present."""
        key = self._buffer.find('"answer"')
        if key == -1:
            return None
        colon = self._buffer.find(":", key + len('"answer"'))
        if colon == -1:
            return None
        quote = self._buffer.find('"', colon + 1)
        if quote == -1:
            return None
        return quote + 1


def condense_question(prompt: str) -> str:
    """Rewrite a follow-up into a standalone question.

    Schema-constrained for the same measured reason the answer path is: left free-form,
    qwen3:4b replies "We are given the conversation so far and the follow-up question."
    rather than the rewritten question, and that string then goes to the search index
    and matches nothing.
    """
    schema = None if settings.is_cloud_llm else CondensedQuestion.model_json_schema()
    raw = (build_llm(format=schema) if schema else build_llm()).invoke(prompt)
    content = raw.content if hasattr(raw, "content") else str(raw)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    try:
        payload = json.loads(strip_reasoning(content))
        return str(payload.get("question", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        logger.info("condense returned unparseable output; keeping the raw question")
        return ""


# Set by the streaming endpoint to receive raw token deltas as they arrive.
#
# A ContextVar rather than a parameter because the token producer sits three layers
# below the SSE generator (endpoint -> LangGraph -> generate_node -> here), and
# threading a callback through LangGraph state would mean putting a function object
# into what is otherwise plain serializable data.
token_sink: ContextVar[Callable[[str], None] | None] = ContextVar(
    "token_sink", default=None
)


def generate_answer(prompt: str) -> tuple[Answer, str]:
    """Ask the model for a structured answer. Returns ``(answer, raw_text)``."""
    llm = build_llm()

    sink = token_sink.get()
    if sink is not None:
        # Streaming path: schema-constrained *and* streamed.
        #
        # The obvious approach -- drop structured output so tokens can be streamed --
        # was measured and is much worse. Left free-form, qwen3:4b reasons out loud
        # ("We are given a question... Let us look for the answer...") and never emits
        # JSON at all, so parsing fails, the repair loop burns two attempts, and a
        # question the non-streaming path answers correctly comes back as "the
        # documents do not contain this information".
        #
        # Passing the JSON schema straight to Ollama as `format` keeps generation
        # constrained while still yielding token deltas, so streaming costs no quality.
        collected = []
        schema = answer_format()
        streamer = build_llm(format=schema) if schema else build_llm()
        for chunk in streamer.stream(prompt):
            delta = getattr(chunk, "content", "") or ""
            if isinstance(delta, list):
                delta = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in delta
                )
            if delta:
                collected.append(delta)
                sink(delta)
        text = "".join(collected)
        return parse_answer(text), text

    if settings.is_cloud_llm:
        # The cloud ignores the schema, so with_structured_output would add a parser
        # around an unconstrained reply. Generate plainly and parse defensively.
        raw = llm.invoke(prompt)
        content = raw.content if hasattr(raw, "content") else str(raw)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return parse_answer(content), content

    try:
        structured = llm.with_structured_output(Answer)
        result = structured.invoke(prompt)
        if isinstance(result, Answer):
            return result, result.model_dump_json()
        if isinstance(result, dict):
            return Answer.model_validate(result), json.dumps(result)
    except Exception as exc:
        # Fall through to free-form parsing: a schema-mode failure is recoverable,
        # and small models sometimes do better with plain generation anyway.
        logger.info("structured output failed (%s); retrying free-form", exc)

    raw = llm.invoke(prompt)
    content = raw.content if hasattr(raw, "content") else str(raw)
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return parse_answer(content), content
