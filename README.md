# Knowledge System

A personal knowledge base you can actually trust. Drop in Markdown, PDF, Word, Excel,
PowerPoint, or CSV files, ask questions in plain language, and get answers where every
claim is backed by a citation that resolves to the exact passage it came from.

**Runs on free hosted tiers by default** — Ollama Cloud for generation, Google Gemini
for embeddings. Both are genuinely free (not trial credits). It also runs fully local
with no keys and no network: see [Running local](#running-local).

- **Hybrid retrieval** — real Okapi BM25 for exact terms, pgvector for meaning, merged
  with Reciprocal Rank Fusion
- **Cross-encoder reranking** — local `bge-reranker-base`, or Cohere behind a flag
- **Enforced citations** — the server computes evidence; the model cannot fabricate a
  source
- **Versioned prompts** — git-tracked, hash-locked, and enforced by a test
- **An eval harness** — so tuning is measurement, not superstition

New to this? [`docs/knowledge-system.md`](docs/knowledge-system.md) explains every
component, why it was built that way, and what the numbers actually came out as.

---

## Quick start

```bash
# 1. API keys (both free, no card)
#    Ollama Cloud:  ollama signin      -> or ollama.com/settings/keys
#    Gemini:        aistudio.google.com/apikey

# 2. Postgres with pgvector
brew install postgresql@17 pgvector
brew services start postgresql@17
createdb superai
psql -d superai -c "CREATE EXTENSION IF NOT EXISTS vector;"
# (or: docker compose up -d postgres)

# 3. The app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env               # then paste OLLAMA_API_KEY and GOOGLE_API_KEY
alembic upgrade head
uvicorn app.main:app --reload
```

### Running local

No keys, no network, nothing leaves the machine. Slower and lower quality, but it works
offline and has no rate limits:

```bash
ollama serve & ollama pull qwen3:4b
```
```ini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_API_KEY=
KB_LLM_MODEL=qwen3:4b
KB_EMBEDDING_PROVIDER=local
```
Then `python -m knowledge.reindex` — switching embedding model invalidates every stored
vector, so the index is rebuilt from the originals on disk.

Open **http://localhost:8000/kb**, create a collection, drop in some files, ask a
question. Click any citation to see the exact source passage.

Three tabs: **Ask** (conversations that persist, with live streaming), **Search**
(retrieval only — every candidate with its fusion rank, rerank score, and why it was
cut), and **Runs** (which prompt version produced each past answer).

Follow-ups work: ask "What was Q3 revenue?" then "and what about Q4?" — the second
question is rewritten to "What was Q4 revenue?" before searching, because a search index
cannot resolve a pronoun.

Check every dependency at once: `curl localhost:8000/kb/health`

---

## How it works

```
INGEST   file → loader → splitter → embeddings → pgvector + catalog

ASK      question ─┬→ vector search   (meaning)
                   └→ BM25 search     (exact words)
                        → reciprocal rank fusion    ~30 candidates
                        → cross-encoder rerank      best 6
                        → local LLM writes claims
                        → server attaches + scores evidence
                        → answer with citations, or an honest refusal
```

The key inversion: **the model never produces citations.** It writes claims; the
server decides what evidence supports each one, by checking ids against what was
actually retrieved, matching unattributed claims by embedding similarity, scoring
every pair against a threshold, and finally verifying that numbers and identifiers in
the claim really appear in the cited passage.

A fabricated citation cannot survive, because it is never generated in the first place.

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /kb/collections` | Create a library |
| `POST /kb/collections/{name}/documents` | Upload a file |
| `GET  /kb/collections/{name}/documents` | List what is in it |
| `POST /kb/ask` | Ask a question, get cited claims |
| `POST /kb/ask/stream` | Same, streamed as SSE with live progress |
| `POST /kb/conversations` | Start a thread; follow-ups resolve against it |
| `POST /kb/search` | Retrieval only — shows fusion ranks and rerank scores |
| `GET  /kb/chunks/{id}/preview` | Resolve a citation to its source text |
| `GET  /kb/documents/{id}/file` | Download the original file |
| `GET  /kb/conversations/{id}` | Replay a thread, citations intact |
| `GET  /kb/runs` | Recent answers with the prompt version that produced each |
| `GET  /kb/health` | Ollama, database, and prompt-lock status |

```bash
curl -X POST localhost:8000/kb/collections \
  -H 'Content-Type: application/json' -d '{"name":"personal"}'

curl -F "file=@notes.md" localhost:8000/kb/collections/personal/documents

curl -X POST localhost:8000/kb/ask -H 'Content-Type: application/json' \
  -d '{"collection":"personal","question":"What was Q3 revenue?"}'
```

Supported formats: `.pdf` `.md` `.txt` `.docx` `.xlsx` `.pptx` `.csv` `.tsv`.
Scanned or image-only PDFs are rejected — OCR is not configured.

---

## Measured results

On the sample corpus in `eval/corpus/` (3 documents, 12 chunks; 22 golden questions),
Apple M4 / 16 GB:

| Metric | Hosted (`gpt-oss:120b` + Gemini) | Local (`qwen3:4b` + e5) |
|---|---|---|
| Retrieval recall@6 | 100% | 100% |
| Answerable grounded | 17 / 18 | 17 / 18 |
| Correct refusals | 4 / 4 | 4 / 4 |
| Citation support | 96% | 100% |
| Repair attempts | 2 | 0 |
| End-to-end, median | **4.4 s** | 10.6 s |

Same grounding and the same refusal discipline, 2.4× faster. The dip in citation
support and the two repairs are the cost of Ollama Cloud ignoring JSON-schema
enforcement — the repair loop absorbs it.

Two findings worth knowing before you trust any RAG tutorial, including this one:

- **The prompt mattered far more than the model.** Rewriting `answer.v1` → `v2` gained
  7 of 18 answers. Going `qwen3:4b` → `qwen3:8b` gained 1 — and cost a correct refusal.
- **Reranking did not help on this corpus** (neutral at best, −5.6% at `top_k=2`).
  Twelve chunks is too few for it to matter. Re-measure on your own library rather
  than assuming.

Both are explained in [`docs/knowledge-system.md`](docs/knowledge-system.md).

---

## Evaluation

```bash
python eval/run_eval.py                      # retrieval metrics, fast
python eval/run_eval.py --answers            # add generation + citation quality
python eval/run_eval.py --compare-rerankers  # is the cross-encoder worth it?
python eval/run_eval.py --answers --model qwen3:8b
KB_ANSWER_PROMPT_VERSION=v1 python eval/run_eval.py --answers
```

Replace `eval/corpus/` and `eval/golden.yaml` with your own documents and questions.
Twenty cases is enough to catch a regression.

---

## Prompt versioning

Prompt text is immutable once versioned. To change a prompt, add a file:

```bash
cp knowledge/prompts/versions/answer.v2.md knowledge/prompts/versions/answer.v3.md
$EDITOR knowledge/prompts/versions/answer.v3.md
python -m knowledge.prompts.registry --relock
```

Editing an existing prompt in place fails `pytest` and refuses to load at runtime.
Every answer records which version, hash, and git commit produced it.

---

## Configuration

All settings are in [`.env.example`](.env.example) with working defaults. The ones you
are most likely to touch:

| Variable | Default | Purpose |
|---|---|---|
| `KB_LLM_MODEL` | `qwen3:4b` | `qwen3:8b` answers more, refuses less well |
| `KB_RERANKER` | `local` | `local` / `cohere` / `off` |
| `KB_TOP_K` | `6` | Passages sent to the model |
| `KB_CANDIDATES` | `30` | Pool size before reranking |
| `KB_SUPPORT_THRESHOLD` | `0.70` | Minimum claim-to-passage similarity |

**Do not change `KB_EMBEDDING_MODEL` on a populated index.** A different model puts
vectors in an incompatible space; every chunk must be re-embedded. Treat it as a
migration.

---

## Testing

```bash
pytest -v                       # 52 tests, no database or model required
ruff check knowledge tests eval app
```

The suite stubs embeddings so citation logic is tested deterministically rather than
against a model's mood.

---

## Limitations

- **Your corpus is uploaded to Google at ingest** when `KB_EMBEDDING_PROVIDER=gemini`,
  not just the passages for each question. Use `local` to keep everything on the machine.
- **Ollama Cloud ignores `format`**, so schema-enforced JSON is unavailable there.
  Verified with the raw client: it is the API, not LangChain. Prompt compliance carries
  it (`gpt-oss:120b` measured 3/3 valid JSON), with the repair loop as the safety net.
- **Most cloud models need a paid plan.** Of the 16 listed, `qwen3.5` and
  `deepseek-v4-flash` returned "requires a subscription"; `gpt-oss:120b` and `gemma4` are free.
- **Gemini free tier rate-limits per minute.** Large documents hit `429` mid-ingest;
  embeddings retry with backoff (`KB_EMBEDDING_MAX_RETRIES`).
- **No authentication.** Single-user by design. Add auth before exposing it.
- **No OCR.** Scanned PDFs are rejected rather than silently returning nothing.
- **BM25 is in-memory**, rebuilt per collection on ingest. Fine to roughly 100k
  chunks; beyond that, move to a persistent index.
- **"Supported" means evidence-matched, not true.** Your document could be wrong.
- **Verification is similarity plus a numeric/identifier check.** It catches invented
  quarters and altered figures, but a subtly reworded claim can still pass.
