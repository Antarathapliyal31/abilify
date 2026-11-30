"""Retrieval-only sweep over BM25/vector weights in the ensemble.

For each weight setting, retrieve+rerank each RAG-relevant question,
then measure keyword recall on the retrieved+parent-expanded chunks
(the exact text the specialist agents see). No LLM calls, so this
isolates retrieval quality from Haiku's phrasing and the eval loop.

Usage:
    python tests/sweep_weights.py
    python tests/sweep_weights.py --weights 0.3,0.7 0.5,0.5 0.7,0.3
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Cohere trial key cap is 10 req/min. 7s sleep → ~8.5 req/min, safely under.
COHERE_SLEEP_S = 7.0
MAX_429_RETRIES = 4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()


DEFAULT_WEIGHTS = [
    (0.3, 0.7),
    (0.4, 0.6),
    (0.5, 0.5),
    (0.6, 0.4),  # current prod
    (0.7, 0.3),
]

RAG_CATEGORIES = {"clinical", "drug_interaction", "safety"}


def _parse_weights(items: list[str]) -> list[tuple[float, float]]:
    out = []
    for s in items:
        a, b = s.split(",")
        out.append((float(a), float(b)))
    return out


def _keyword_recall(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lower = text.lower()
    hits = sum(1 for k in keywords if k.lower() in lower)
    return hits / len(keywords)


def run_sweep(
    questions: list[dict],
    weight_configs: list[tuple[float, float]],
) -> dict:
    from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
    from langchain_cohere import CohereRerank
    from langchain_community.retrievers import BM25Retriever

    import retrieval as R
    R.initialize_retrieval()

    # Build the pieces that don't depend on weights ONCE.
    vector = R.vectorstore.as_retriever(search_kwargs={"k": 10})
    lexical = BM25Retriever.from_documents(R.all_child_chunks)
    lexical.k = 10
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=3)

    out = {"configs": [], "per_question": []}

    for cfg_idx, (w_vec, w_lex) in enumerate(weight_configs):
        label = f"vec={w_vec}/bm25={w_lex}"
        print(f"\n=== {label} ===")
        if cfg_idx > 0:
            time.sleep(COHERE_SLEEP_S)
        ensemble = EnsembleRetriever(retrievers=[vector, lexical], weights=[w_vec, w_lex])
        comp = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=ensemble)

        per_cat: dict[str, list[float]] = {c: [] for c in RAG_CATEGORIES}
        config_rows = []
        t0 = time.time()
        for q_idx, q in enumerate(questions):
            qid = q["id"]
            keywords = q.get("expected_keywords", [])
            # Throttle Cohere calls (trial key: 10 req/min).
            if q_idx > 0:
                time.sleep(COHERE_SLEEP_S)

            recall = 0.0
            for attempt in range(MAX_429_RETRIES):
                try:
                    chunks = comp.invoke(q["question"])
                    parent_text = R.attach_parent_context(chunks)
                    recall = _keyword_recall(parent_text, keywords)
                    break
                except Exception as e:
                    msg = str(e)
                    if "429" in msg or "TooManyRequests" in type(e).__name__:
                        backoff = COHERE_SLEEP_S * (attempt + 2)
                        print(f"    {qid}: 429, backing off {backoff:.0f}s (attempt {attempt + 1})")
                        time.sleep(backoff)
                        continue
                    print(f"    {qid}: ERROR {type(e).__name__}: {msg[:120]}")
                    break
            per_cat[q["category"]].append(recall)
            config_rows.append({"id": qid, "category": q["category"], "recall": round(recall, 3)})
            print(f"    {qid:16} recall={recall:.2f}")

        cat_means = {c: (sum(v) / len(v) if v else 0.0) for c, v in per_cat.items()}
        overall = sum(sum(v) for v in per_cat.values()) / sum(len(v) for v in per_cat.values())
        elapsed = time.time() - t0

        print(f"  overall={overall:.3f}  " + "  ".join(
            f"{c}={m:.2f}" for c, m in cat_means.items()
        ) + f"  ({elapsed:.1f}s)")

        out["configs"].append({
            "weights": {"vector": w_vec, "bm25": w_lex},
            "overall_recall": round(overall, 3),
            "by_category": {c: round(m, 3) for c, m in cat_means.items()},
            "elapsed_s": round(elapsed, 1),
            "per_question": config_rows,
        })

    # Winner table
    out["configs"].sort(key=lambda c: c["overall_recall"], reverse=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=None,
                    help='Weight pairs as "vec,bm25" e.g. "0.6,0.4" "0.5,0.5"')
    ap.add_argument("--questions", type=str,
                    default=str(ROOT / "tests" / "eval_questions.json"))
    ap.add_argument("--out", type=str,
                    default=str(ROOT / "tests" / "sweep_results.json"))
    args = ap.parse_args()

    weight_configs = _parse_weights(args.weights) if args.weights else DEFAULT_WEIGHTS

    with open(args.questions) as f:
        all_questions = json.load(f)
    questions = [q for q in all_questions if q["category"] in RAG_CATEGORIES]
    print(f"Sweeping {len(weight_configs)} weight configs over {len(questions)} RAG questions.")

    results = run_sweep(questions, weight_configs)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Ranked ===")
    for c in results["configs"]:
        w = c["weights"]
        print(
            f"  vec={w['vector']}/bm25={w['bm25']}  "
            f"overall={c['overall_recall']:.3f}  "
            + "  ".join(f"{k}={v:.2f}" for k, v in c["by_category"].items())
        )
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
