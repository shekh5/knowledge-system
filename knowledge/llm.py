"""The local generation model, via Ollama.

Two things here exist specifically because the model is small and local:

**Thinking is disabled.** Qwen3 emits ``<think>...</think>`` reasoning by default.
That is wasted tokens and a common source of malformed JSON when the model tries to
reason inside a structured-output constraint.

**JSON is extracted defensively.** Ollama supports true structured output (a JSON
schema passed as ``format``), and we use it. But small models still occasionally wrap
the object in prose or a markdown fence, so ``parse_answer`` recovers from that
rather than discarding an otherwise good answer.
"""

from __future__ import annotations

import json
import logging
import re

from langchain_ollama import ChatOllama

from .config import settings
from .schemas import Answer

logger = logging.getLogger("knowledge.llm")

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def build_llm(**overrides) -> ChatOllama:
    """Create a ChatOllama client bound to the configured local model."""
    kwargs = {
        "model": settings.llm_model,
        "base_url": settings.ollama_base_url,
        "temperature": settings.llm_temperature,
        "num_ctx": settings.llm_num_ctx,
        "client_kwargs": {"timeout": settings.llm_timeout_seconds},
        **overrides,
    }
    try:
        # Supported by langchain-ollama >= 0.3; older versions reject the kwarg.
        return ChatOllama(reasoning=False, **kwargs)
    except TypeError:
        return ChatOllama(**kwargs)


def health() -> dict:
    """Check that Ollama is up and the configured model is present."""
    import httpx

    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5.0)
        response.raise_for_status()
        models = [entry.get("name", "") for entry in response.json().get("models", [])]
    except Exception as exc:
        return {
            "ok": False,
            "error": f"cannot reach Ollama at {settings.ollama_base_url}: {exc}",
            "hint": "run `ollama serve`",
        }

    wanted = settings.llm_model
    # Ollama reports "qwen3:4b"; tolerate a configured bare "qwen3".
    present = any(name == wanted or name.split(":")[0] == wanted for name in models)
    return {
        "ok": present,
        "model": wanted,
        "available": models,
        "error": "" if present else f"model {wanted!r} is not pulled",
        "hint": "" if present else f"run `ollama pull {wanted}`",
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


def generate_answer(prompt: str) -> tuple[Answer, str]:
    """Ask the model for a structured answer. Returns ``(answer, raw_text)``."""
    llm = build_llm()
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
