# Job hunt copilot

An evaluated RAG system over your own career documents. Paste a job post and it tells you,
requirement by requirement, whether your resume backs you up, quoting the exact line it relied on.
Every citation is checked in code, so the report cannot claim a skill you do not have.

> Status: week 1 scaffold. Fit/gap analysis and the retrieval eval work today.
> Drafting and interview prep land in weeks 3 and 4 (see the roadmap).

## Why this project

Most RAG demos are "chat with a PDF" with no way to tell whether they work. This one is built
around measurement: each retrieval or prompt change is a row in the results table below,
with numbers from a hand-labeled eval set.

## How it works

```
job post ──► extract requirements (Claude, structured output)
                    │
resume, projects ──► chunk by section and bullet ──► retriever (BM25 → hybrid → rerank)
                    │
            judge each requirement with chunk ids + exact quote (Claude)
                    │
            citation checker (code): cited id was retrieved? quote appears verbatim?
                    │  fail → downgraded to "gap"
                    ▼
            fit report with weighted score
```

- **Section-aware chunking** (`ingest.py`): one chunk per bullet, with the role or project
  line prefixed, so a bullet keeps the context of where it came from. Handles the bullet
  glyphs and wrapped lines that PDF text extraction produces.
- **Pluggable retrievers** (`retrieval.py`): one `Retriever` interface, so the eval can
  compare BM25, dense and hybrid on equal terms.
- **Citation checker** (`fit_gap.check_citation`): a pure function with unit tests.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login            # or: export ANTHROPIC_API_KEY=...

pytest                                              # no API calls
python evals/retrieval_eval.py evals/labels/sample.json   # no API calls
jobcopilot search "deploying models behind an API" --docs data/sample/resume.md
jobcopilot fit --docs data/sample/resume.md --job data/sample/job_llm_engineer.md
```

Put your real resume and job posts in `data/private/` (git-ignored). The public demo uses a
fictional candidate in `data/sample/`.

The model defaults to `claude-opus-5-5`. Set `JOBCOPILOT_MODEL=claude-sonnet-5-5` for cheaper
iteration. Requests opt into server-side refusal fallbacks.

## Results

Retrieval, sample set (8 labeled requirements with evidence):

| Retriever | recall@3 | recall@5 | MRR | Notes |
|---|---|---|---|---|
| BM25 baseline | 0.656 | 0.698 | 0.875 | Misses "large language model APIs" vs "LLM API" (vocabulary mismatch) |
| + dense (pgvector) | | | | week 2 |
| + hybrid (RRF) | | | | week 2 |
| + reranker | | | | week 2 |

End-to-end (`evals/fitgap_eval.py`, calls the API): verdict accuracy, citation validity,
and hallucinated-strength rate (labeled gaps the model called a match). To fill in.

## Roadmap

- [x] **Week 1:** chunking, BM25, cited fit/gap with citation checker, retrieval eval, tests
- [ ] **Week 2:** Postgres + pgvector store, local embedding model, hybrid search with
      reciprocal rank fusion, cross-encoder reranker. Grow the labeled set to about 30 real
      job posts. Report bootstrap confidence intervals, not just point estimates.
- [ ] **Week 3:** tailored resume summary, bullet rewrites and cover letter, where every
      sentence must cite a chunk. Interview prep: questions from the job post, answers graded
      against your own stories. LLM-judge agreement with hand labels (Cohen's kappa).
- [ ] **Week 4:** FastAPI service, Streamlit UI, deploy on Render or Fly.io, latency and
      cost per report in the results table, a 2-minute demo video.
