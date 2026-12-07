"""Command line entry point.

  jobcopilot search "PyTorch model deployment" --docs resume.pdf
  jobcopilot fit --docs resume.pdf projects.md --job job.txt --retriever hybrid

Retrievers: bm25 (no download), dense, hybrid (default), rerank, pgvector, pg-hybrid.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .fit_gap import assess, render_markdown
from .ingest import ingest, load_text
from .retrieval import RETRIEVERS, build_retriever


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="jobcopilot")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="Show which resume chunks match a query (no API call)")
    s.add_argument("--docs", nargs="+", required=True)
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)

    f = sub.add_parser("fit", help="Cited fit/gap report for a job post")
    f.add_argument("--docs", nargs="+", required=True, help="Resume and other career docs")
    f.add_argument("--job", required=True, help="Job post as .txt/.md/.pdf")
    f.add_argument("-k", type=int, default=5)
    f.add_argument("--json", action="store_true")
    f.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)

    args = p.parse_args(argv)
    retriever = build_retriever(args.retriever, ingest(args.docs))

    if args.cmd == "search":
        for h in retriever.search(args.query, k=args.k):
            print(f"{h.score:6.2f}  {h.chunk.id}\n        {h.chunk.text}")
        return 0

    report = assess(load_text(args.job), retriever, k=args.k)
    if args.json:
        json.dump({"score": report.score, "assessments": [asdict(a) for a in report.assessments]},
                  sys.stdout, indent=2, default=str)
    else:
        print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
