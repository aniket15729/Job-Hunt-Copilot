"""Command line entry point.

  jobcopilot search "PyTorch model deployment" --docs resume.pdf
  jobcopilot fit --docs resume.pdf projects.md --job job.txt --retriever hybrid
  jobcopilot draft --docs resume.pdf --job job.txt --name "Your Name"
  jobcopilot questions --docs resume.pdf --job job.txt
  jobcopilot grade --docs resume.pdf -q "Tell me about a model you shipped" -a answer.txt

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

    d = sub.add_parser("draft", help="Tailored summary, bullets and cover letter with citations")
    d.add_argument("--docs", nargs="+", required=True)
    d.add_argument("--job", required=True)
    d.add_argument("--name", default="the candidate")
    d.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)

    q = sub.add_parser("questions", help="Likely interview questions for a job post")
    q.add_argument("--docs", nargs="+", required=True)
    q.add_argument("--job", required=True)
    q.add_argument("-n", type=int, default=8)
    q.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)

    g = sub.add_parser("grade", help="Grade a practice answer against your own documents")
    g.add_argument("--docs", nargs="+", required=True)
    g.add_argument("-q", "--question", required=True)
    g.add_argument("-a", "--answer", required=True, help="Answer text, or a path to a file with it")
    g.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)

    args = p.parse_args(argv)
    chunks = ingest(args.docs)
    retriever = build_retriever(args.retriever, chunks)

    if args.cmd == "draft":
        from .drafts import draft, render_markdown as render_draft
        print(render_draft(draft(load_text(args.job), retriever, candidate_name=args.name)))
        return 0
    if args.cmd == "questions":
        from .interview import questions
        for i, item in enumerate(questions(load_text(args.job), retriever, n=args.n), 1):
            stories = ", ".join(s.split(":", 1)[-1] for s in item.story_ids) or "none: prepare an honest answer"
            print(f"{i}. [{item.kind}] {item.question}\n   probes: {item.requirement}\n"
                  f"   draw on: {stories}\n   tip: {item.tip}\n")
        return 0
    if args.cmd == "grade":
        from pathlib import Path
        from .interview import grade
        answer = Path(args.answer).read_text() if Path(args.answer).is_file() else args.answer
        result, flags = grade(args.question, answer, retriever, documents=chunks)
        print(f"Score {result.score}/8 (situation/task {result.situation_task}, action {result.action}, "
              f"result {result.result}, relevance {result.relevance})\n\n{result.feedback}")
        for issue in result.consistency_issues + flags:
            print(f"- check: {issue}")
        if result.better_story_ids:
            print("Stories to consider: " + ", ".join(result.better_story_ids))
        return 0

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
