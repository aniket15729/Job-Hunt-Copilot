"""Retrieval eval: recall@k and MRR on hand-labeled requirement -> evidence pairs.

No API calls. Reports a 95% bootstrap confidence interval for each metric and for
the difference against the BM25 baseline (paired: the same resampled
requirements are scored for both retrievers), so a small labeled set does not
oversell a gain.

  python evals/retrieval_eval.py evals/labels/sample.json --retrievers bm25 dense hybrid rerank
  python evals/retrieval_eval.py evals/labels/sample.json --markdown   # README table rows
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jobcopilot.ingest import ingest
from jobcopilot.retrieval import RETRIEVERS, Retriever, build_retriever


def per_query(retriever: Retriever, rows: list[dict], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per-requirement recall@k and reciprocal rank arrays."""
    recall, rr = [], []
    for r in rows:
        ids = [h.chunk.id for h in retriever.search(r["text"], k=k)]
        rel = set(r["relevant"])
        recall.append(len(rel & set(ids)) / len(rel))
        rank = next((i + 1 for i, cid in enumerate(ids) if cid in rel), None)
        rr.append(1 / rank if rank else 0.0)
    return np.array(recall), np.array(rr)


def bootstrap_ci(values: np.ndarray, iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(iters, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(retriever: Retriever, rows: list[dict], k: int) -> dict:
    """Point estimates only. Kept for tests and quick checks."""
    scored = [r for r in rows if r["relevant"]]
    recall, rr = per_query(retriever, scored, k)
    return {"k": k, f"recall@{k}": round(float(recall.mean()), 3), "mrr": round(float(rr.mean()), 3),
            "n": len(scored), "missed": [r["id"] for r, x in zip(scored, rr) if x == 0]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", type=Path)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--retrievers", nargs="+", default=["bm25", "dense", "hybrid", "rerank"], choices=RETRIEVERS)
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args()

    spec = json.loads(args.labels.read_text())
    base = args.labels.resolve().parents[2]  # repo root
    chunks = ingest([base / d for d in spec["docs"]])
    rows = [r for r in spec["requirements"] if r["relevant"]]  # gaps have nothing to recall

    results, baseline = [], None
    for name in args.retrievers:
        t0 = time.perf_counter()
        retriever = build_retriever(name, chunks)
        t_index = time.perf_counter() - t0
        t0 = time.perf_counter()
        recall, rr = per_query(retriever, rows, args.k)
        ms_per_query = 1000 * (time.perf_counter() - t0) / len(rows)
        if baseline is None:
            baseline = (name, recall, rr)
        res = {
            "retriever": name, "n": len(rows), "k": args.k,
            f"recall@{args.k}": round(float(recall.mean()), 3),
            "recall_ci95": [round(x, 3) for x in bootstrap_ci(recall)],
            "mrr": round(float(rr.mean()), 3),
            "mrr_ci95": [round(x, 3) for x in bootstrap_ci(rr)],
            f"delta_recall_vs_{baseline[0]}_ci95": [round(x, 3) for x in bootstrap_ci(recall - baseline[1])],
            "ms_per_query": round(ms_per_query, 1),
            "index_s": round(t_index, 2),
            "missed": [r["id"] for r, x in zip(rows, rr) if x == 0],
        }
        results.append(res)
        if not args.markdown:
            print(json.dumps(res))

    if args.markdown:
        k = args.k
        print(f"| Retriever | recall@{k} (95% CI) | MRR (95% CI) | Δ recall vs {baseline[0]} (95% CI) | ms/query | Missed |")
        print("|---|---|---|---|---|---|")
        for r in results:
            lo, hi = r["recall_ci95"]; mlo, mhi = r["mrr_ci95"]
            dlo, dhi = r[f"delta_recall_vs_{baseline[0]}_ci95"]
            print(f"| {r['retriever']} | {r[f'recall@{k}']:.3f} ({lo:.2f}–{hi:.2f}) | {r['mrr']:.3f} ({mlo:.2f}–{mhi:.2f}) "
                  f"| {dlo:+.2f} to {dhi:+.2f} | {r['ms_per_query']} | {', '.join(r['missed']) or 'none'} |")


if __name__ == "__main__":
    main()
