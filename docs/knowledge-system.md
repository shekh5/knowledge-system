# The Knowledge System, Explained

This is the learning companion to the code. Each section says what a component does,
why it was built this way instead of the obvious alternative, and what the numbers
actually came out as when measured on this machine.

Everything here was measured on an Apple M4 with 16 GB of RAM, against the corpus in
`eval/corpus/` (3 documents, 12 chunks) using the golden set in `eval/golden.yaml`
(22 questions). Small corpus — where that matters, it is called out.

---

## 1. The shape of the thing

```
INGEST
  file → loader → splitter → embeddings → pgvector index + catalog

ASK
  question ─┬→ vector search   (meaning)
            └→ BM25 search     (exact words)
                 → reciprocal rank fusion   ~30 candidates
                 → cross-encoder rerank     best 6
                 → local LLM writes claims
                 → server attaches + scores evidence
                 → answer with citations, or an honest refusal
```

The single most important design decision: **the model does not produce citations.**
It writes claims; the server decides what evidence supports them. Section 5 explains
why that inversion matters so much.

---

## 2. Why hybrid retrieval, and not just embeddings

Two search methods, because they fail in opposite directions.

**Vector (semantic) search** turns text into a list of numbers that encodes meaning,
then finds passages whose numbers are close to the question's. It handles paraphrase
beautifully: "how did the topline grow" finds a passage about *revenue* even though
neither word appears in it.

It is bad at exact rare strings. Ask for invoice `INV-2024-8871` and the embedding
model has never seen that token; it gets chopped into meaningless fragments, and you
get back things that are vaguely invoice-flavoured.

**BM25 (keyword) search** is the opposite. It counts word overlap, weighted so that
rare words matter more than common ones and long documents do not win by being long.
It finds `INV-2024-8871` instantly and has no idea that "topline" relates to
"revenue".

Measured on this corpus, retrieving the correct passage:

| Query | Vector | BM25 |
|---|---|---|
| `INV-2024-8871` | rank 1, but weak | rank 1, decisive |
| "how did the topline grow?" | rank 1 | no match at all |
| "where do we host?" | rank 1 | rank 1 |

Neither method is sufficient. Both together are.

> **Note on BM25 vs Postgres full-text search.** Postgres has `ts_rank_cd`, and it is
> tempting to use it since the data is already there. It is *not* BM25 — it has no
> document-length normalization and no term-saturation curve, so a word repeated
> twenty times keeps adding score. This system uses real Okapi BM25 via `rank_bm25`.

### The stopword bug, and why it is in the tests

An early version tokenized without removing stopwords. Asked "how did the topline
grow?", BM25 matched the word **"the"** — which appears in the Vendors passage — and
ranked that passage first. Fusion then saw both rankers agreeing on it and promoted
an entirely irrelevant passage to the top.

That is worth sitting with: the bug was not in fusion, it was in tokenization, but
fusion *amplified* it. Fixed in `knowledge/retrieval/bm25.py`, regression-tested in
`tests/test_knowledge_retrieval.py`.

---

## 3. Reciprocal Rank Fusion

Now you have two ranked lists and must merge them. The obvious approach — normalize
the scores and add them — does not work. BM25 returns things like `14.7`; pgvector
returns cosine *distances* like `0.23`, where smaller is better. Different units,
opposite directions, distributions that shift with every query. Any formula you pick
to make them comparable is arbitrary, and that arbitrary choice silently decides your
results.

RRF sidesteps it by discarding the scores entirely and keeping only **positions**:

```
score(passage) = Σ  weight / (k + rank_in_that_ranker)
```

A passage ranked 1st by vector search and 3rd by BM25 scores
`0.5/(60+1) + 0.5/(60+3)`. A passage ranked 1st by one and absent from the other
scores only `0.5/(60+1)`. So **broad agreement beats a single confident first place** —
which is exactly the behaviour you want from two independent methods.

`k=60` comes from the original paper. It damps the gap between the top few ranks so
one ranker cannot dominate on its own.

Analogy: two critics rate films on incompatible scales, one out of 10 and one in
stars. Rather than inventing a conversion, you ask each for a ranked list and reward
the films both put near the top.

---

## 4. Bi-encoder vs cross-encoder: what reranking actually is

This distinction confuses almost everyone at first.

The **embedding model is a bi-encoder**. It reads the question and the passage
*separately*, producing a vector for each, then compares the two vectors. Because
passages are encoded ahead of time, search is a fast index lookup over millions of
rows. But the model never sees the question and the passage together, so it can only
approximate their relationship.

A **cross-encoder** reads the question and the passage **glued together in one pass**,
with full attention across both. It can notice that a passage discusses revenue but
for the wrong quarter. Far more accurate — and far more expensive, because nothing can
be precomputed: it costs one model pass per (question, passage) pair.

Hence the two-stage design, which is the only affordable arrangement:

```
30 candidates, cheaply (bi-encoder)  →  6 finalists, expensively (cross-encoder)
```

Analogy: you skim a shelf of titles to pull ten books, then actually read those ten to
pick three. Reading all million books was never on the table.

### What reranking measured on this corpus — an honest result

```
python eval/run_eval.py --compare-rerankers --top-k 1
  reranker=off    recall@1 = 88.9%   median  20ms
  reranker=local  recall@1 = 94.4%   median 159ms   (+5.6%)

--top-k 2
  reranker=off    recall@2 = 100.0%
  reranker=local  recall@2 =  94.4%              (-5.6%)

--top-k 3 and above:  both 100%, no difference
```

**Reranking is roughly neutral here, and at `top_k=2` it is actively harmful.** The
regression is one question — "How long does it take to ship a change to production?" —
where `bge-reranker-base` fails to connect "ship a change to production" with "deploy…
takes about eleven minutes" and demotes the right passage.

This is not the result the marketing material promises, and it is worth understanding
why: **the corpus is 12 chunks.** With `top_k=6`, every answer already contains half
the library, so fusion alone cannot really fail. Reranking earns its keep when the
candidate pool is large and genuinely noisy — hundreds or thousands of chunks — which
is where your real library will be.

The point of the eval harness is precisely that it stopped this document from
asserting "reranking improves quality" as a fact. **Re-run it once your own documents
are loaded**, and let the number decide:

```bash
python eval/run_eval.py --compare-rerankers
```

If the delta is negative on your corpus too, `KB_RERANKER=off` is a legitimate setting
that saves ~140 ms per query.

---

## 5. Citation enforcement: computed, never generated

### The problem with asking nicely

The obvious design tells the model "cite your sources" and trusts the result. This
fails in exactly the case citations exist to catch: **a model that invents a fact will
cheerfully invent an identifier to go with it.** And a 4B local model is markedly worse
at copying identifiers verbatim than a frontier model, so "write a firmer prompt" is
not a fix.

### The design

A citation here is *computed*:

1. **Filter.** Model-supplied `chunk_id`s are checked against the ids actually
   retrieved for this request. Anything else is discarded — a fabricated id cannot
   survive, because it does not exist in the set.
2. **Assign.** Claims left with no evidence get matched by the server: embed the
   claim, compare it to every retrieved passage, take the best.
3. **Score.** Every claim-evidence pair is scored, and anything below
   `KB_SUPPORT_THRESHOLD` (0.70) is marked `unsupported` no matter who proposed it.
4. **Fact-check.** A deterministic check on numbers and identifiers — see below.

Step 1 is an optimization. Step 2 is the safety net. Steps 3 and 4 are the guarantee.
The model can influence *which* passage gets cited. It cannot manufacture one.

### The Q5 incident — where embeddings alone are not enough

This is the most instructive failure in the whole build.

Asked **"What was Q5 revenue?"** — a quarter that does not exist — `qwen3:8b` answered:

> "Q5 revenue was 4.9 million USD."

citing the passage that actually says **Q4**. The similarity check scored it **0.875**,
comfortably above the 0.70 threshold, and passed it.

Of course it did. "Q5 revenue was 4.9 million USD" and "Q4 revenue was 4.9 million USD"
are one character apart. Embeddings measure *topical* similarity, and topically these
are the same sentence.

**This is the structural limit of embedding-based verification.** It catches claims
that are about the wrong subject. It is blind to claims about the right subject with a
number, name, or negation altered — which is precisely the kind of error that matters
most.

So a deterministic guard runs after the similarity check
(`_invented_facts` in `knowledge/citations.py`): every identifier-shaped token and
every number in a claim must appear in a cited passage. `q5` appears nowhere, so the
claim is rejected and the graph routes to a repair attempt.

After the fix, the same question produced:

> "Q4 revenue was 4.9 million USD."  *(1 repair attempt)*

The fabrication is gone. What remains is milder but still imperfect — the model pivots
to a related true fact rather than saying "there is no Q5 in these documents". Known
limitation, honestly recorded.

The guard is deliberately conservative: it only checks discrete tokens the claim
asserts. Prose wording is left entirely to the similarity score, so ordinary
rephrasing is never punished.

### What "supported" does and does not mean

**Supported** means: this claim closely matches a passage that was genuinely retrieved
from a real document you uploaded.

It does **not** mean the claim is true. Your document could be wrong. This is
evidence-match confidence, not a fact check — and the UI should never suggest
otherwise.

---

## 6. Prompts under version control

A version string in a Python constant is decoration. Nothing stops someone editing the
text and leaving `v3` in place, and from then on every stored trace claiming "v3" is
lying — you can no longer tell which text produced which answer.

Here the version is load-bearing:

- Each prompt is a file: `knowledge/prompts/versions/<name>.v<N>.md`.
- Its sha256 is recorded in `prompts.lock.json` and verified on every load.
- `tests/test_knowledge_prompts.py` fails if any file drifts from its lock.
- Every answer records name, version, sha256, and the git commit that last touched
  the file — visible at `GET /kb/runs`.

Editing a prompt means *adding a file*, never changing one:

```bash
cp knowledge/prompts/versions/answer.v2.md knowledge/prompts/versions/answer.v3.md
$EDITOR knowledge/prompts/versions/answer.v3.md
python -m knowledge.prompts.registry --relock
```

### Why this earned its keep immediately

The first prompt (`answer.v1`) was written defensively — "Never guess", "Never use
outside knowledge", with the refusal template shown prominently at the end. The result
was a model that refused far too often:

| | answerable grounded | correct refusals | citation support |
|---|---|---|---|
| `answer.v1` | **10 / 18** | 4 / 4 | 100% |
| `answer.v2` | **17 / 18** | 4 / 4 | 100% |

Same model, same retrieval, same corpus. Only the prompt changed.

`v2` adds an explicit instruction that refusing an answer the passages *do* contain is
also a failure, plus a worked example of how to read a table row. Refusal discipline
did not degrade at all — still 4/4 on the unanswerable questions.

Both versions are still on disk. That comparison is reproducible today:

```bash
KB_ANSWER_PROMPT_VERSION=v1 python eval/run_eval.py --answers
KB_ANSWER_PROMPT_VERSION=v2 python eval/run_eval.py --answers
```

That is the entire argument for prompt versioning, in one table.

---

## 7. Why LangGraph and not a chain

The pipeline has a loop. When enforcement rejects an answer, work goes **back** to
generation with a description of what was wrong, up to `KB_MAX_REPAIR_ATTEMPTS`:

```
retrieve ──> generate ──> enforce ──┬── ok ──> finalize
                ^                   │
                └──── repair <──────┘
```

A linear chain cannot express that. A hand-written `while` loop can — but then the
retry policy is tangled through the business logic instead of being one declared edge,
and the pipeline's state is scattered across local variables instead of a single
inspectable dict.

That is the honest case for LangGraph here: not that it does something impossible, but
that it puts control flow and state where you can see them. On a pipeline this size
the benefit is modest. It grows with the number of conditional paths.

**Failure is always an answer, never an exception.** No retrieval results, unparseable
JSON, or no verifiable claims all end at `finalize` with an honest refusal.

---

## 8. Model size: measured, not assumed

Same prompt (`v2`), same retrieval, same 22 questions:

| | grounded | correct refusals | citation support | median latency |
|---|---|---|---|---|
| `qwen3:4b` | 17 / 18 | **4 / 4** | 100% | 8.8 s |
| `qwen3:8b` | **18 / 18** | 3 / 4 | 100% | 12.9 s |

The 8B answers more — including one question it should have refused (the Q5 incident
above). This is a **precision/recall tradeoff, not a straight upgrade**: the bigger
model is more willing to produce an answer, which helps when an answer exists and
hurts when one does not.

Two things worth noticing:

1. **Retrieval metrics were identical.** Recall@6 was 100% for both, because the LLM
   plays no part in retrieval. When answer quality is poor, this tells you where to
   look — and it is usually not the model.
2. **The prompt mattered more than the model.** v1→v2 moved grounded answers by 7 out
   of 18. 4b→8b moved it by 1. Prompt work is far cheaper than model work.

`qwen3:4b` is the default: it fits comfortably in 16 GB alongside a browser, and its
refusal discipline is better.

---

## 9. Performance on this machine

Apple M4, 16 GB, everything local:

| Stage | Warm | Notes |
|---|---|---|
| Hybrid retrieval + rerank | 30–170 ms | the whole search pipeline |
| End-to-end, `qwen3:4b` | 3.3–8.8 s | dominated by generation |
| End-to-end, `qwen3:8b` | ~12.9 s | |
| First query after boot | 20–105 s | model loading, one time |

That cold start is real and worth expecting. It covers loading the embedding model
(~0.5 GB), the cross-encoder (~0.5 GB, downloaded once), and the LLM (2.5–5 GB).
Ollama unloads an idle model after five minutes, so a query after a long pause pays
the LLM load again — set `OLLAMA_KEEP_ALIVE` if that annoys you.

**Memory.** With `qwen3:8b` the full stack needs roughly 7–8 GB resident, against about
7.2 GB of real headroom on a 16 GB machine with a browser open. It fits, but close a
browser first. `qwen3:4b` needs about 5 GB and is comfortable.

---

## 10. Where to go next

Ordered by value for the effort, based on what the measurements actually showed:

1. **Load your own documents and re-run the eval.** Every number above comes from a
   12-chunk corpus. Replace `eval/corpus/` and `eval/golden.yaml` with your material —
   twenty questions is enough to catch a regression.
2. **Re-measure the reranker.** It did not help here. On a real library it should. Let
   `--compare-rerankers` decide rather than the documentation.
3. **Tune chunk size.** `KB_CHUNK_CHARS=1600` is untested against alternatives.
   Smaller chunks are more precise, larger keep more context. This is measurable.
4. **Try `answer.v3`.** The remaining failure is a model that pivots to a related fact
   instead of saying "that does not exist in these documents". A prompt addressing that
   directly is the cheapest available improvement.
5. **Add OCR** if you have scanned PDFs. They are rejected today.
6. **Add auth** before this leaves your machine. There is none — it is single-user by
   design.

### Reading the code in a sensible order

```
knowledge/config.py            every knob, in one place
knowledge/ingest/loaders.py    file → locator-bearing text
knowledge/ingest/splitter.py   the "chunks never span two locators" rule
knowledge/retrieval/bm25.py    keyword search + the stopword lesson
knowledge/retrieval/fusion.py  RRF, ~40 lines
knowledge/retrieval/rerank.py  the cross-encoder stage
knowledge/citations.py         the heart of it — read this one twice
knowledge/graph/build.py       the state machine
```

---

## 11. Streaming, conversations, and a lesson about small models

Three additions after the first release, and one finding that reframes the earlier
sections.

### The finding: this model narrates unless a schema stops it

Both new features failed the same way on first attempt, for the same reason.

**Streaming.** The obvious way to stream is to drop structured output — schema mode
appears to hide token deltas — and generate free-form. Measured, that is much worse.
Left unconstrained, `qwen3:4b` starts reasoning out loud:

> "We are given a question: "What was Q3 revenue?" We have several passages. Let's look
> for the answer in the passages..."

It never emits JSON at all. Parsing fails, the repair loop burns two attempts, and a
question the non-streaming path answers correctly comes back as *"The documents provided
do not contain this information."*

**Condensing.** The follow-up rewriter, also free-form at first, was asked to rewrite
"and what about Q4?" and returned:

> "We are given the conversation so far and the follow-up question."

That string then went to the search index, matched nothing, and the answer was another
false refusal.

The fix in both cases is the same: pass the JSON schema straight to Ollama as `format`.
Generation stays constrained **and** still yields token deltas, so streaming costs no
quality at all. After the fix, the same question streams 10 token deltas and returns
grounded with **0 repairs**.

The general lesson, and it applies well beyond these two features: **a small local model
treats an unconstrained prompt as an invitation to think out loud.** If you need a
specific shape back, constrain the shape — do not ask more politely. This is the same
force behind `answer.v1 → v2` in section 6; that was a prompt fix for the same class of
problem, and where a prompt is not enough, a schema is.

### Streaming without breaking the citation guarantee

Citations are enforced *after* generation, and the repair loop can rewrite an answer
completely. So streamed tokens are, by construction, not yet verified.

`POST /kb/ask/stream` emits Server-Sent Events: `stage` (which step is running), `draft`
(readable answer text as it is written), `draft_reset` (a repair invalidated the draft),
and `result` (the verified answer). The UI renders drafts dimmed, italic, and labelled
**"drafting — not yet verified"**, then replaces them with the verified answer. If
verification rejects everything, the draft is replaced by the refusal — never quietly
annotated into looking sourced.

One wrinkle worth knowing: the model streams *JSON*, not prose, so showing readable text
means extracting the `"answer"` string out of partial JSON. Partial JSON never parses,
so `AnswerTextStream` in `knowledge/llm.py` is a character state machine instead. Escape
state persists across chunk boundaries, because a chunk can split between a backslash
and the character it escapes, or midway through a `\uXXXX` sequence. It is pure and has
the densest test coverage in the project.

### Why follow-ups need rewriting, not just history

The intuitive fix for multi-turn is to pass previous turns to the answer prompt. That
does not work, and the reason is worth internalising: **retrieval happens first.**

BM25 and vector search on the literal string "and what about Q4?" match nothing useful —
every word carrying meaning is in the *previous* turn. So the question is made standalone
before any search runs:

```
"and what about Q4?"  ──condense──>  "What was Q4 revenue?"  ──> search
```

The `condense` node is a conditional entry point that runs **only when history is
non-empty**, so single-turn questions and `eval/run_eval.py` pay nothing and behave
exactly as before — confirmed by the eval still reporting 17/18 grounded and 4/4
refusals after the change.

Conversations persist in Postgres. Assistant turns store their full `AnswerResult`, so
reopening a thread renders the original citations rather than re-running the model
against a corpus that may since have changed.

### The Search tab is the tuning instrument

Section 4 said to re-measure whether reranking helps on your own corpus. The Search tab
is where you do that without curl: every fused candidate with its vector rank, BM25 rank,
rerank score, and — for anything cut — whether it lost to `rerank`, `top_k`,
`per_document_cap`, or `char_budget`.

Watching a passage the reranker promoted from fusion rank 9 into the final six, while
rank 4 was dropped, tells you more about what the cross-encoder is doing than any
aggregate number.

---

## 12. Moving to hosted free tiers, and what the APIs actually do

Generation moved to **Ollama Cloud** (`gpt-oss:120b`) and embeddings to **Google Gemini**
(`gemini-embedding-001`), both free tiers. Everything below was measured against the
live APIs, because on four points the documentation was silent or wrong.

### The result

| | Hosted | Local (`qwen3:4b` + e5) |
|---|---|---|
| recall@6 | 100% | 100% |
| answerable grounded | 17/18 | 17/18 |
| correct refusals | 4/4 | 4/4 |
| citation support | 96% | 100% |
| repair attempts | 2 | 0 |
| median end-to-end | **4.4 s** | 10.6 s |

Same grounding, same refusal discipline, 2.4× faster.

### Schema enforcement is a model-size dependency, not an absolute one

Section 11 concluded that this model "narrates unless a schema stops it", and built the
pipeline around passing a JSON schema to Ollama as `format`. Then Ollama Cloud turned
out to **ignore `format` entirely** — the schema form *and* plain `format="json"`,
confirmed with the raw `ollama` client so it is the API and not LangChain.

That should have been fatal. It was not, and the reason is worth keeping:

```
qwen3:4b   without schema -> narrates, never emits JSON        (section 11)
gpt-oss:120b without schema -> valid, correctly shaped JSON 3/3
```

The rule is not "small models need schemas, large ones do not" so much as **the weaker
the model, the more of the contract you must enforce mechanically rather than ask for**.
A 4B model needs the shape imposed; a 120B model honours an example in the prompt. This
also retroactively justifies keeping that example: `answer.v3` deleted it and cost
4 answers out of 18 (section 11), and on the cloud path it is now the *only* thing
specifying the shape.

The schema is still sent when running locally, where it is honoured. `answer_format()`
in `knowledge/llm.py` decides per host.

### Two API behaviours that contradict their documentation

**`output_dimensionality` is silently ignored.** Gemini's docs describe it as the way to
get 768-dimensional vectors. Through langchain-google-genai 2.1.12 the response is 3072
dimensions whether you pass it or not — no error, no warning. Since
`gemini-embedding-001` is Matryoshka-trained, a leading slice is a valid smaller
embedding, so `GeminiEmbeddings._fit` truncates to 768 and **renormalises**. The
renormalise is the part that would be easy to miss: a truncated unit vector is no longer
unit length, and `knowledge/citations.py` computes cosine as a plain dot product, so
every support score would have been quietly wrong rather than visibly broken.
Truncation also measured *better* discrimination than the full 3072 (spread 0.045 vs
0.036).

**The free model list is mostly not free.** Of the 16 models listed as cloud models,
`qwen3.5` and `deepseek-v4-flash` return *"this model requires a subscription"*,
`mistral-large-3` 404s. `gpt-oss:120b` and `gemma4` work.

### A correction to an earlier assumption

While planning this I asserted that 3072-dimensional vectors would "silently degrade
searches to a sequential scan", because pgvector refuses an HNSW index above 2000
dimensions — which is true, and reproducible:

```
ERROR: column cannot have more than 2000 dimensions for hnsw index
```

But checking the actual table showed **LangChain's PGVector never creates a vector index
at all** — only a btree on `id` and a GIN on the metadata. Searches were *always*
sequential scans, including with the 384-dimensional local model. The limit was never
binding.

Truncating to 768 still earns its place — a quarter of the storage, better measured
discrimination, and it makes adding an HNSW index possible later — but the reason
originally given for it was wrong. At this corpus size a sequential scan is
imperceptible; at a hundred thousand chunks it will not be, and that is the point at
which adding the index becomes worth doing.

### Rate limits are per-minute, so slow down rather than fail

Ingesting the 75-chunk spreadsheet returned `429 You exceeded your current quota`
partway through, leaving the document half-indexed and marked `failed`. The limit resets
within a minute, so `GeminiEmbeddings._call` batches and retries with exponential
backoff. The same reindex then completed all 7 documents.

Ollama Cloud's free tier is metered by **GPU time**, not tokens, with session limits
resetting roughly every 5 hours and no published numbers. There is nothing to plan
against, which is the main argument for keeping the local path working.

### Switching embedding models invalidates the index

Vectors from two models are not comparable, and a mixed index returns confident nonsense
rather than an error. `python -m knowledge.reindex` drops the vector tables and rebuilds
from the originals kept on disk. Chunk ids are deterministic, so citations recorded in
stored conversations still resolve afterwards.

The support threshold survives the switch, which was not obvious in advance. Gemini
scores *questions* against passages much lower than e5 does (0.57–0.61, barely
discriminating), but `citations.py` scores **claims**, which are declarative and close
to passage wording:

```
true  claims  0.765 - 0.817   PASS at 0.70
false claims  0.542 - 0.572   fail
```

A comfortable margin either side of the existing 0.70. Had the pipeline scored questions
rather than claims, this switch would have silently marked everything unsupported.
