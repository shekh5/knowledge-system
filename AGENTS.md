# Repository Guidelines

## Project structure

- `knowledge/` is the system. `config.py` holds every setting; `ingest/` turns files
  into locator-bearing chunks; `retrieval/` does BM25, vector search, fusion, and
  reranking; `citations.py` enforces evidence; `graph/` is the LangGraph pipeline;
  `api.py` is the HTTP surface.
- `app/main.py` mounts the router and serves the UI at `/kb`.
- `eval/` holds the golden set and the measurement harness.
- `tests/` requires no database or model — embeddings are stubbed.

## Commands

- `uvicorn app.main:app --reload` runs the API.
- `pytest -q` runs the suite.
- `ruff check knowledge tests eval app` lints.
- `python eval/run_eval.py --answers` measures quality.
- `alembic upgrade head` applies migrations.

## Style

- Python 3.11, 4-space indent, lines under 100 characters.
- Ruff rules `E`, `F`, `I` as configured in `pyproject.toml`.
- `snake_case` throughout. Prefer small explicit helpers over hidden behaviour.
- Comments should explain *why*, especially where a design resists the obvious
  approach. Several modules document a measured failure that motivated their design;
  keep that style.

## Rules specific to this project

- **Prompt text is immutable once versioned.** To change a prompt, add
  `<name>.v<N+1>.md` and run `python -m knowledge.prompts.registry --relock`. Editing
  in place fails the test suite by design.
- **A chunk must never span two locators.** Splitting happens within a unit, never
  across one, or citations become wrong for part of their content.
- **Never let the model be the sole source of a citation.** Ids are filtered against
  what was retrieved, unattributed claims are matched server-side, and every pair is
  scored. Preserve that ordering when touching `citations.py`.
- **Claims that fail verification must not be returned as if they were sourced.**
- **Re-measure before claiming a quality improvement.** `eval/run_eval.py` exists
  precisely because intuitions about retrieval are often wrong; the reranker measuring
  neutral-to-negative on the sample corpus is a documented example.

## Testing

- Add tests under `tests/test_knowledge_*.py`.
- Keep them deterministic: stub embeddings rather than calling a model.
- Cover the failure path as well as the success path, especially anything touching
  citation enforcement.
