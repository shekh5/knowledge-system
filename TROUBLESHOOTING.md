# Troubleshooting

Start here: `curl localhost:8000/kb/health` reports Ollama, database, and prompt-lock
status in one response.

## "cannot reach Ollama at http://localhost:11434"

The model server is not running.

```bash
ollama serve          # leave it running in its own terminal
```

## "model 'qwen3:4b' is not pulled"

```bash
ollama pull qwen3:4b
ollama list           # confirm it appears
```

## Connection refused on port 5432

Postgres is not running.

```bash
brew services start postgresql@17    # or: docker compose up -d postgres
psql -d superai -c "SELECT 1;"
```

## "type vector does not exist"

The pgvector extension is not enabled in this database.

```bash
psql -d superai -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

If that errors, pgvector is not installed for your Postgres version. Homebrew ships
the extension for Postgres 17 and 18 only — it will **not** work with `postgresql@16`.

```bash
brew install pgvector
ls /opt/homebrew/Cellar/pgvector/*/lib/    # shows supported versions
```

## The first question takes 20–100 seconds

Expected, once. It covers downloading and loading the embedding model, the
cross-encoder (~1.1 GB on first use), and the LLM. Later queries are 3–9 seconds.

Ollama unloads an idle model after five minutes, so a query after a long pause pays
the model load again. To keep it resident:

```bash
OLLAMA_KEEP_ALIVE=30m ollama serve
```

## The machine swaps or stalls during a query

`qwen3:8b` needs about 5 GB, plus roughly 2 GB for the embedder, cross-encoder, and
Postgres. On a 16 GB machine with a browser open that is very tight.

```bash
KB_LLM_MODEL=qwen3:4b     # about 2.5 GB
```

Closing Chrome or Edge typically frees 2–3 GB.

## It refuses questions my documents clearly answer

First find out whether it is a retrieval or a generation problem:

```bash
curl -X POST localhost:8000/kb/search -H 'Content-Type: application/json' \
  -d '{"collection":"personal","question":"your question"}'
```

- **Right passage missing** → retrieval problem. Raise `KB_CANDIDATES`, or try
  `KB_RERANKER=off`, or re-chunk with a different `KB_CHUNK_CHARS`.
- **Right passage present but the answer refuses** → generation problem. This is the
  known weakness of small models; `answer.v2` addresses it. Check you are not pinned
  to v1 via `KB_ANSWER_PROMPT_VERSION`, and try `KB_LLM_MODEL=qwen3:8b`.

## A claim comes back "unsupported" that looks fine

Two checks can reject it:

1. **Similarity** below `KB_SUPPORT_THRESHOLD` (0.70). Lower it cautiously.
2. **The fact guard** — a number or identifier in the claim appears in no cited
   passage. `evidence_source: "contradicted"` means this fired. It is usually right:
   the model altered a figure or invented an identifier.

## "prompt answer.v1 has changed since it was locked"

A prompt file was edited in place. That is deliberately blocked. Either revert it, or
create the next version:

```bash
git checkout knowledge/prompts/versions/answer.v1.md   # revert
# or
cp knowledge/prompts/versions/answer.v2.md knowledge/prompts/versions/answer.v3.md
python -m knowledge.prompts.registry --relock
```

## Uploads rejected as "no extractable text"

The file has no text layer — usually a scanned PDF or exported images. OCR is not
configured. Convert it to a text-bearing PDF first.

## Old `.doc`, `.xls`, `.ppt` files rejected

Only the modern OOXML formats are supported. Re-save as `.docx`, `.xlsx`, `.pptx`.
