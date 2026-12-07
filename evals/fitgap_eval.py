"""End-to-end fit/gap eval (calls the Claude API).

Runs every labeled job post. Uses the labeled requirements directly, so it measures the judge and the
citation checker rather than requirement extraction. Reports:
  - verdict accuracy against the hand labels
  - citation validity: share of non-gap verdicts whose citation passed the check
  - hallucinated-strength rate: labeled gaps the model called strong/partial

  python evals/fitgap_eval.py evals/labels/sample.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jobcopilot.fit_gap import Requirement, assess
from jobcopilot.ingest import ingest, load_text
from jobcopilot.retrieval import RETRIEVERS, build_retriever


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", type=Path)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)
    args = p.parse_args()
    spec = json.loads(args.labels.read_text())
    base = args.labels.resolve().parents[2]
    retriever = build_retriever(args.retriever, ingest([base / d for d in spec["docs"]]))
    gold = {r["id"]: r["verdict"] for r in spec["requirements"]}

    assessments, scores = [], {}
    for job, path in spec["jobs"].items():  # one judge call per job post
        reqs = [Requirement(id=r["id"], text=r["text"], priority=r["priority"])
                for r in spec["requirements"] if r["job"] == job]
        report = assess(load_text(base / path), retriever, k=args.k, requirements=reqs)
        assessments += report.assessments
        scores[job] = report.score

    correct = sum(a.verdict == gold[a.requirement.id] for a in assessments)
    claimed = [a for a in assessments if a.verdict != "gap" or not a.citation_ok]
    valid = sum(a.citation_ok for a in claimed)
    gold_gaps = [a for a in assessments if gold[a.requirement.id] == "gap"]
    halluc = sum(a.verdict != "gap" for a in gold_gaps)
    print(json.dumps({
        "retriever": args.retriever,
        "n": len(assessments),
        "verdict_accuracy": round(correct / len(assessments), 3),
        "citation_validity": round(valid / len(claimed), 3) if claimed else None,
        "hallucinated_strength_rate": round(halluc / len(gold_gaps), 3) if gold_gaps else None,
        "fit_scores": scores,
        "disagreements": [
            {"id": a.requirement.id, "gold": gold[a.requirement.id], "got": a.verdict, "notes": a.notes}
            for a in assessments if a.verdict != gold[a.requirement.id]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
