"""Build the precomputed outputs that the free public demo serves.

Runs the fit report, tailored draft and interview questions for the fictional
sample candidate against every bundled job post, and writes data/demo/*.json.
Commit those files and the deployed app serves them to visitors without a key.

  # free, with a Gemini key from https://aistudio.google.com/apikey
  JOBCOPILOT_BACKEND=gemini GEMINI_API_KEY=... python scripts/build_demo_cache.py

  # or with Claude (one-time cost, about 40 calls)
  ANTHROPIC_API_KEY=... python scripts/build_demo_cache.py

Only the sample resume is ever used: the output is public.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from jobcopilot import demo, llm
from jobcopilot.drafts import draft
from jobcopilot.fit_gap import assess
from jobcopilot.ingest import ingest
from jobcopilot.interview import questions
from jobcopilot.retrieval import RETRIEVERS, build_retriever

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUME = ROOT / "data/sample/resume.md"
DEMO_DIR = ROOT / "data/demo"
CANDIDATE_NAME = "Riya Kapoor"
N_QUESTIONS = 8


def job_files() -> list[Path]:
    return sorted((ROOT / "data/sample").glob("job_*.md")) + sorted((ROOT / "data/jobs").glob("*.md"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retriever", default="hybrid", choices=RETRIEVERS)
    p.add_argument("--only", nargs="*", help="Job file stems to (re)build, e.g. job_cv_mlops lynx_ai_engineer")
    p.add_argument("--force", action="store_true", help="Rebuild files that are already up to date")
    args = p.parse_args(argv)
    # Free-tier rate limits are per minute: wait them out instead of failing the build.
    os.environ.setdefault("GEMINI_MAX_RETRY_WAIT", "120")

    resume_text = SAMPLE_RESUME.read_text(encoding="utf-8")
    chunks = ingest([SAMPLE_RESUME])
    retriever = build_retriever(args.retriever, chunks)
    model = llm.model_name()
    print(f"Backend: {llm.backend()}, model: {model}, retriever: {args.retriever}")

    failed = 0
    for job in job_files():
        if args.only and job.stem not in args.only:
            continue
        job_text = job.read_text(encoding="utf-8")
        if not args.force and demo.load(job, job_text, resume_text, DEMO_DIR) is not None:
            print(f"  up to date  {job.name}")
            continue
        print(f"  building    {job.name} …", flush=True)
        try:
            with llm.session() as usage:
                fit = assess(job_text, retriever)
                dr = draft(job_text, retriever, candidate_name=CANDIDATE_NAME)
                qs = questions(job_text, retriever, n=N_QUESTIONS)
        except Exception as e:  # keep going so one bad post does not lose the rest
            failed += 1
            print(f"    failed: {e}", file=sys.stderr)
            continue
        out = demo.save(job, resume_text=resume_text, job_text=job_text, model=model, retriever=args.retriever,
                        fit=fit, draft=dr, questions=qs, candidate_name=CANDIDATE_NAME, demo_dir=DEMO_DIR)
        cost = sum(u.cost_usd or 0 for u in usage)
        print(f"    wrote {out.name}  (fit {fit.score:.0f}%, grounding {dr.grounding_rate:.0%}, "
              f"{len(usage)} calls, ${cost:.3f})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
