"""Prompt versioning.

The first test is the one that makes versioning real: edit a prompt's text without
bumping its version and the build fails.
"""

from __future__ import annotations

import pytest

from knowledge.prompts.registry import (
    PromptError,
    list_prompts,
    load_prompt,
    verify_lock,
)


def test_every_prompt_matches_its_lock():
    """Guards against a prompt being edited in place. If this fails, either revert
    the edit or add <name>.v<N+1>.md and re-run `--relock`."""
    assert verify_lock() == []


def test_expected_prompts_exist():
    available = list_prompts()
    assert "answer" in available
    assert "repair" in available


def test_load_returns_hash_and_version():
    prompt = load_prompt("answer")
    assert prompt.version.startswith("v")
    assert len(prompt.sha256) == 64
    assert "{{question}}" in prompt.text


def test_render_substitutes_placeholders():
    prompt = load_prompt("answer")
    rendered = prompt.render(question="What is X?", context="<passages/>")
    assert "What is X?" in rendered
    assert "{{question}}" not in rendered


def test_render_rejects_unfilled_placeholders():
    """A prompt sent with a literal {{context}} in it would silently produce
    a confidently wrong answer, so this must be an error."""
    prompt = load_prompt("answer")
    with pytest.raises(PromptError, match="unfilled placeholders"):
        prompt.render(question="only one of the two")


def test_render_does_not_break_on_json_braces():
    """Prompts contain JSON examples; str.format would choke on them."""
    prompt = load_prompt("answer")
    rendered = prompt.render(question="q", context="c")
    assert '{"answer"' in rendered


def test_unknown_prompt_is_an_error():
    with pytest.raises(PromptError, match="unknown prompt"):
        load_prompt("does-not-exist")


def test_unknown_version_is_an_error():
    with pytest.raises(PromptError, match="no version"):
        load_prompt("answer", "v999")


def test_drift_is_detected(tmp_path, monkeypatch):
    """Simulate someone editing prompt text in place."""
    from knowledge.prompts import registry

    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "demo.v1.md").write_text("original text")
    lock = tmp_path / "prompts.lock.json"

    monkeypatch.setattr(registry, "VERSIONS_DIR", versions)
    monkeypatch.setattr(registry, "LOCK_PATH", lock)
    registry.write_lock()
    assert registry.verify_lock() == []

    (versions / "demo.v1.md").write_text("edited without bumping the version")
    problems = registry.verify_lock()
    assert len(problems) == 1
    assert "without a version bump" in problems[0]
    with pytest.raises(PromptError, match="has changed since it was locked"):
        registry.load_prompt("demo")


def test_adding_a_new_version_is_the_supported_path(tmp_path, monkeypatch):
    from knowledge.prompts import registry

    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "demo.v1.md").write_text("original")
    monkeypatch.setattr(registry, "VERSIONS_DIR", versions)
    monkeypatch.setattr(registry, "LOCK_PATH", tmp_path / "lock.json")
    registry.write_lock()

    (versions / "demo.v2.md").write_text("revised wording")
    registry.write_lock()
    assert registry.verify_lock() == []
    # Default resolves to the newest version.
    assert registry.load_prompt("demo").version == "v2"
    assert registry.load_prompt("demo", "v1").text == "original"


def test_badly_named_prompt_file_is_rejected(tmp_path, monkeypatch):
    from knowledge.prompts import registry

    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "no_version.md").write_text("x")
    monkeypatch.setattr(registry, "VERSIONS_DIR", versions)
    with pytest.raises(PromptError, match="must be named"):
        registry.list_prompts()
