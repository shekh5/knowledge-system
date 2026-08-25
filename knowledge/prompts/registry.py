"""Prompts as versioned, git-tracked files.

A version string in a Python constant is decoration: nothing stops someone editing
the prompt text and leaving ``v3`` in place, and then every stored trace claiming
"v3" is a lie -- you can no longer tell which text produced which answer.

This registry makes the version load-bearing:

* Each prompt is a file named ``<name>.v<N>.md``. Editing text means adding a file.
* Its sha256 is recorded in ``prompts.lock.json`` and checked on load.
* ``verify_lock()`` fails if any file's content no longer matches its recorded hash,
  and ``tests/test_knowledge_prompts.py`` runs it -- so changing a prompt without
  bumping its version breaks the build.
* Every answer stores name, version, sha256, and the git commit that last touched
  the file, so any past answer can be traced to exact text.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

VERSIONS_DIR = Path(__file__).parent / "versions"
LOCK_PATH = Path(__file__).parent / "prompts.lock.json"
_FILENAME = re.compile(r"^(?P<name>[a-z0-9_\-]+)\.v(?P<version>\d+)\.md$")


class PromptError(RuntimeError):
    """A prompt is missing, malformed, or has drifted from its recorded hash."""


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str
    sha256: str
    git_commit: str
    path: Path

    def render(self, **values: str) -> str:
        """Substitute ``{{placeholder}}`` markers.

        Deliberately not ``str.format``: prompts contain JSON braces, and format
        would try to interpret every one of them.
        """
        rendered = self.text
        for key, value in values.items():
            rendered = rendered.replace("{{" + key + "}}", value)
        leftover = re.findall(r"\{\{([a-z0-9_]+)\}\}", rendered)
        if leftover:
            raise PromptError(
                f"prompt {self.name}.{self.version} has unfilled placeholders: "
                + ", ".join(sorted(set(leftover)))
            )
        return rendered


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=64)
def _git_commit(path_str: str) -> str:
    """Last commit that touched this file. Empty when unavailable (not a repo yet)."""
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", path_str],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(VERSIONS_DIR),
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _discover() -> dict[str, dict[int, Path]]:
    found: dict[str, dict[int, Path]] = {}
    if not VERSIONS_DIR.exists():
        return found
    for path in sorted(VERSIONS_DIR.glob("*.md")):
        match = _FILENAME.match(path.name)
        if not match:
            raise PromptError(
                f"prompt file {path.name!r} must be named <name>.v<N>.md"
            )
        found.setdefault(match.group("name"), {})[int(match.group("version"))] = path
    return found


def list_prompts() -> dict[str, list[str]]:
    return {
        name: [f"v{number}" for number in sorted(versions)]
        for name, versions in _discover().items()
    }


def _read_lock() -> dict:
    if not LOCK_PATH.exists():
        return {}
    try:
        return json.loads(LOCK_PATH.read_text())
    except json.JSONDecodeError as exc:
        raise PromptError(f"prompts.lock.json is not valid JSON: {exc}") from exc


def load_prompt(name: str, version: str | None = None) -> Prompt:
    """Load a prompt by name, defaulting to its highest version.

    Raises if the file's content no longer matches the hash recorded in the lock
    file -- which means the text was edited without a version bump.
    """
    catalog = _discover()
    if name not in catalog:
        available = ", ".join(sorted(catalog)) or "none"
        raise PromptError(f"unknown prompt {name!r}; available: {available}")

    versions = catalog[name]
    if version is None:
        number = max(versions)
    else:
        try:
            number = int(str(version).lstrip("vV"))
        except ValueError as exc:
            raise PromptError(f"invalid version {version!r}") from exc
        if number not in versions:
            raise PromptError(f"prompt {name!r} has no version v{number}")

    path = versions[number]
    text = path.read_text(encoding="utf-8")
    digest = _sha256(text)
    label = f"v{number}"

    recorded = _read_lock().get(name, {}).get(label)
    if recorded and recorded != digest:
        raise PromptError(
            f"prompt {name}.{label} has changed since it was locked.\n"
            f"  recorded: {recorded}\n  current:  {digest}\n"
            f"Prompt text is immutable once versioned. Create "
            f"{name}.v{number + 1}.md instead, then run "
            f"`python -m knowledge.prompts.registry --relock`."
        )

    return Prompt(
        name=name,
        version=label,
        text=text,
        sha256=digest,
        git_commit=_git_commit(str(path)),
        path=path,
    )


def verify_lock() -> list[str]:
    """Return a list of drift problems. Empty means every prompt matches its lock."""
    lock = _read_lock()
    problems = []
    catalog = _discover()

    for name, versions in catalog.items():
        for number, path in versions.items():
            label = f"v{number}"
            digest = _sha256(path.read_text(encoding="utf-8"))
            recorded = lock.get(name, {}).get(label)
            if recorded is None:
                problems.append(
                    f"{name}.{label} is not in prompts.lock.json (run --relock)"
                )
            elif recorded != digest:
                problems.append(
                    f"{name}.{label} content changed without a version bump "
                    f"(locked {recorded[:12]}, now {digest[:12]})"
                )

    for name, versions in lock.items():
        for label in versions:
            number = int(label.lstrip("v"))
            if number not in catalog.get(name, {}):
                problems.append(f"{name}.{label} is locked but its file is missing")
    return problems


def write_lock() -> dict:
    """Regenerate prompts.lock.json from the files on disk."""
    lock: dict[str, dict[str, str]] = {}
    for name, versions in _discover().items():
        for number, path in sorted(versions.items()):
            lock.setdefault(name, {})[f"v{number}"] = _sha256(
                path.read_text(encoding="utf-8")
            )
    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return lock


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--relock" in sys.argv:
        written = write_lock()
        total = sum(len(versions) for versions in written.values())
        print(f"locked {total} prompt file(s) -> {LOCK_PATH}")
    else:
        issues = verify_lock()
        if issues:
            print("prompt lock verification FAILED:")
            for issue in issues:
                print(f"  - {issue}")
            sys.exit(1)
        print("all prompts match prompts.lock.json")
