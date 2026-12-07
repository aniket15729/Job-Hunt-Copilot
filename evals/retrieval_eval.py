"""Retrieval eval: recall@k and MRR on hand-labeled requirement -> evidence pairs.

No API calls, so it runs in CI on every commit. Add a row to the README results
table each time a retrieval change (hybrid, reranker, query rewriting) lands.

  python evals/retrieval_eval.py evals/labels/sample.json -k 3 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jobcopilot.ingest import ingest
from jobcopilot.retrieval import BM25Retriever, Retriever


def evaluate(retriever: Retriever, rows: list[dict], k: int) -> dict:
    scored = [r for r in rows if r["relevant"]]  # gaps have nothing to recall
    recall = mrr = 0.0
    misses = []
    for r in scored:
        ids = [h.chunk.id for h in retriever.search(r["text"], k=k)]
        rel = set(r["relevant"])
        recall += len(rel & set(ids)) / len(rel)
        rank = next((i + 1 for i, cid in enumerate(ids) if cid in rel), None)
        mrr += 1 / rank if rank else 0.0
        if not rank:
            misses.append(r["id"])
    n = len(scored) or 1
    return {"k": k, f"recall@{k}": round(recall / n, 3), "mrr": round(mrr / n, 3),
            "n": len(scored), "missed": misses}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", type=Path)
    p.add_argument("-k", type=int, nargs="+", default=[3, 5])
    args = p.parse_args()
    spec = json.loads(args.labels.read_text())
    base = args.labels.resolve().parents[2]  # repo root
    retriever = BM25Retriever(ingest([base / d for d in spec["docs"]]))
    for k in args.k:
        print(json.dumps({"retriever": "bm25", **evaluate(retriever, spec["requirements"], k)}))


if __name__ == "__main__":
    main()
