"""Draft grounding eval (calls the Claude API).

For each labeled job post, generate a tailored draft and report the share of
sentences that pass the code-side grounding checks (valid citation, no numbers
missing from the cited chunks). Lower means the model is embellishing.

  python evals/draft_eval.py evals/labels/real_jobs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jobcopilot.drafts import draft
from jobcopilot.ingest import ingest, load_text
from jobcopilot.retrieval import RETRIEVERS, build_retriever


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", type=Path)
    p.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)
    args = p.parse_args()
    spec = json.loads(args.labels.read_text())
    base = args.labels.resolve().parents[2]
    retriever = build_retriever(args.retriever, ingest([base / d for d in spec["docs"]]))

    rows, total_ok, total = [], 0, 0
    for job, path in spec["jobs"].items():
        d = draft(load_text(base / path), retriever)
        checks = d.summary + [c for _, c in d.bullets] + d.cover_letter
        ok = sum(c.ok for c in checks)
        total_ok, total = total_ok + ok, total + len(checks)
        rows.append({"job": job, "sentences": len(checks), "grounded": ok,
                     "flagged": [{"text": c.text, "problems": c.problems} for c in checks if not c.ok]})
    print(json.dumps({"grounding_rate": round(total_ok / total, 3) if total else None, "jobs": rows}, indent=2))


if __name__ == "__main__":
    main()
