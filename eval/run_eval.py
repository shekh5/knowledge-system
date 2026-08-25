"""Measure the retrieval and citation quality of the knowledge system.

Why this file exists: every knob in this system (chunk size, candidate pool, fusion
weights, reranker choice, support threshold, model size) is a guess until something
measures it. Tuning without this is superstition -- you change a number, the one
question you happen to try gets better, and you conclude the change was good.

It reports:

  recall@k before rerank   Did fusion put the right passage in the candidate pool?
  recall@k after rerank    Did the cross-encoder keep it in the final top-k?
  refusal accuracy         Does it stay quiet when the answer is not in the corpus?
  citation support rate    What fraction of claims survive verification?
  latency                  Median and p95, end to end.

The gap between the two recall numbers is what reranking is worth on YOUR corpus.

Usage:
    python eval/run_eval.py                     # retrieval only, fast
    python eval/run_eval.py --answers           # also generate + verify (slow)
    python eval/run_eval.py --compare-rerankers # local vs off, side by side
    python eval/run_eval.py --model qwen3:8b --answers
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVAL_DIR / "corpus"
GOLDEN_PATH = EVAL_DIR / "golden.yaml"


def load_cases(path: Path) -> list[dict]:
    import yaml

    data = yaml.safe_load(path.read_text())
    cases = data.get("cases") or []
    if not cases:
        raise SystemExit(f"no cases found in {path}")
    return cases


def ensure_corpus(collection: str) -> str:
    """Ingest the eval corpus. Re-ingesting an unchanged file is a no-op."""
    from knowledge.ingest.pipeline import get_or_create_collection, ingest

    collection_id = get_or_create_collection(collection, "evaluation corpus")
    files = sorted(
        path
        for path in CORPUS_DIR.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    if not files:
        raise SystemExit(f"no documents in {CORPUS_DIR}")

    for path in files:
        record = ingest(
            collection=collection, filename=path.name, data=path.read_bytes()
        )
        note = record.get("note", "ingested")
        print(f"  {path.name:24} {record['chunk_count']:4d} chunks  ({note})")
    return collection_id


def _hit(passages: list[dict], case: dict) -> bool:
    """Did retrieval surface the expected document, and section if one is named?"""
    wanted_file = case.get("expect_file")
    wanted_location = case.get("expect_location")
    for passage in passages:
        if wanted_file and passage["filename"] != wanted_file:
            continue
        if wanted_location and wanted_location.lower() not in passage["location"].lower():
            continue
        return True
    return False


def evaluate_retrieval(cases: list[dict], collection_id: str, top_k: int) -> dict:
    """Recall before and after reranking, from a single retrieval pass per case."""
    from knowledge.config import settings
    from knowledge.retrieval.hybrid import retrieve

    answerable = [case for case in cases if case.get("answerable", True)]
    pre_hits = post_hits = 0
    latencies = []
    misses = []

    for case in answerable:
        started = time.perf_counter()
        # Ask for the full candidate pool so we can measure fusion recall and
        # reranked recall from the same pass, rather than retrieving twice.
        result = retrieve(
            case["question"],
            collection_id=collection_id,
            top_k=settings.candidates,
        )
        latencies.append((time.perf_counter() - started) * 1000)

        fusion_order = sorted(
            result.passages, key=lambda item: item.get("fusion_rank", 10**6)
        )
        pre = _hit(fusion_order[:top_k], case)
        post = _hit(result.passages[:top_k], case)
        pre_hits += pre
        post_hits += post
        if not post:
            misses.append((case["question"], case.get("expect_file", "?")))

    total = len(answerable) or 1
    return {
        "cases": len(answerable),
        "recall_pre": pre_hits / total,
        "recall_post": post_hits / total,
        "median_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_ms": (
            statistics.quantiles(latencies, n=20)[-1] if len(latencies) > 1 else 0.0
        ),
        "misses": misses,
    }


def evaluate_answers(cases: list[dict], collection_id: str) -> dict:
    """Generation quality: citation support, refusal accuracy, repair rate."""
    from knowledge.graph import answer_question

    total_claims = supported_claims = 0
    repairs = 0
    latencies = []
    correct_refusals = 0
    false_answers = []
    answerable_grounded = 0
    answerable_total = 0

    for case in cases:
        started = time.perf_counter()
        result = answer_question(
            case["question"], collection_id=collection_id, record=False
        )
        latencies.append((time.perf_counter() - started) * 1000)
        repairs += result.repair_attempts
        total_claims += len(result.claims)
        supported_claims += sum(
            1 for claim in result.claims if claim.status == "supported"
        )

        if case.get("answerable", True):
            answerable_total += 1
            answerable_grounded += bool(result.grounded)
        else:
            # The system passes by NOT answering. A grounded answer to an
            # unanswerable question is the worst possible outcome: confident,
            # cited, and wrong.
            if result.grounded:
                false_answers.append((case["question"], result.answer[:100]))
            else:
                correct_refusals += 1

    unanswerable_total = len(cases) - answerable_total
    return {
        "answerable_grounded": answerable_grounded,
        "answerable_total": answerable_total,
        "correct_refusals": correct_refusals,
        "unanswerable_total": unanswerable_total,
        "false_answers": false_answers,
        "support_rate": supported_claims / total_claims if total_claims else 0.0,
        "total_claims": total_claims,
        "repairs": repairs,
        "median_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_ms": (
            statistics.quantiles(latencies, n=20)[-1] if len(latencies) > 1 else 0.0
        ),
    }


def _bar(value: float, width: int = 24) -> str:
    filled = round(value * width)
    return "#" * filled + "." * (width - filled)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="eval")
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--answers", action="store_true", help="also run generation")
    parser.add_argument(
        "--compare-rerankers", action="store_true", help="measure rerank on vs off"
    )
    parser.add_argument("--model", default=None, help="override KB_LLM_MODEL")
    args = parser.parse_args()

    if args.model:
        os.environ["KB_LLM_MODEL"] = args.model

    from knowledge.config import settings

    top_k = args.top_k or settings.top_k
    cases = load_cases(Path(args.golden))

    print(f"\nCorpus -> collection {args.collection!r}")
    collection_id = ensure_corpus(args.collection)

    print(f"\n{len(cases)} cases | top_k={top_k} | candidates={settings.candidates}")
    print(f"embeddings={settings.embedding_model}")

    if args.compare_rerankers:
        # Import the module object so the reordered comparison actually re-reads
        # the setting rather than a value captured at import time.
        from dataclasses import replace

        import knowledge.config as config_module

        original = config_module.settings
        results = {}
        for mode in ("off", "local"):
            config_module.settings = replace(original, reranker=mode)
            import knowledge.retrieval.hybrid as hybrid_module
            import knowledge.retrieval.rerank as rerank_module

            rerank_module.settings = config_module.settings
            hybrid_module.settings = config_module.settings
            results[mode] = evaluate_retrieval(cases, collection_id, top_k)
        config_module.settings = original
        import knowledge.retrieval.hybrid as hybrid_module
        import knowledge.retrieval.rerank as rerank_module

        rerank_module.settings = original
        hybrid_module.settings = original

        print("\n=== RERANKER COMPARISON ===")
        for mode, result in results.items():
            print(
                f"  reranker={mode:6} recall@{top_k}={result['recall_post']:.1%} "
                f"{_bar(result['recall_post'])}  median {result['median_ms']:.0f}ms"
            )
        delta = results["local"]["recall_post"] - results["off"]["recall_post"]
        print(f"\n  cross-encoder delta: {delta:+.1%}")
        return 0

    print(f"reranker={settings.reranker}")
    retrieval = evaluate_retrieval(cases, collection_id, top_k)

    print("\n=== RETRIEVAL ===")
    print(f"  answerable cases      {retrieval['cases']}")
    print(
        f"  recall@{top_k} pre-rerank   {retrieval['recall_pre']:.1%} "
        f"{_bar(retrieval['recall_pre'])}"
    )
    print(
        f"  recall@{top_k} post-rerank  {retrieval['recall_post']:.1%} "
        f"{_bar(retrieval['recall_post'])}"
    )
    delta = retrieval["recall_post"] - retrieval["recall_pre"]
    print(f"  rerank delta          {delta:+.1%}")
    print(
        f"  latency               median {retrieval['median_ms']:.0f}ms  "
        f"p95 {retrieval['p95_ms']:.0f}ms"
    )
    if retrieval["misses"]:
        print(f"\n  misses ({len(retrieval['misses'])}):")
        for question, wanted in retrieval["misses"]:
            print(f"    - {question!r} -> expected {wanted}")

    if args.answers:
        print(f"\n=== ANSWERS (model={settings.llm_model}) ===")
        answers = evaluate_answers(cases, collection_id)
        print(
            f"  answerable grounded   {answers['answerable_grounded']}"
            f"/{answers['answerable_total']}"
        )
        print(
            f"  correct refusals      {answers['correct_refusals']}"
            f"/{answers['unanswerable_total']}"
        )
        print(
            f"  citation support      {answers['support_rate']:.1%} "
            f"({answers['total_claims']} claims)"
        )
        print(f"  repair attempts       {answers['repairs']}")
        print(
            f"  latency               median {answers['median_ms']:.0f}ms  "
            f"p95 {answers['p95_ms']:.0f}ms"
        )
        if answers["false_answers"]:
            print("\n  ANSWERED WHEN IT SHOULD HAVE REFUSED:")
            for question, said in answers["false_answers"]:
                print(f"    - {question!r}\n        said: {said}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
