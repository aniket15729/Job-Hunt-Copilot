# Job hunt copilot

An evaluated RAG system over your own career documents. Paste a job post and it tells you,
requirement by requirement, whether your resume backs you up, quoting the exact line it relied on.
Every citation is checked in code, so the report cannot claim a skill you do not have.

> Status: weeks 1–4 done. Cited fit/gap analysis, tailored drafts and interview prep over hybrid
> retrieval (BM25 + embeddings, Postgres/pgvector), evaluated on 7 real job posts, with a Streamlit app.

## Why this project

Most RAG demos are "chat with a PDF" with no way to tell whether they work. This one is built
around measurement: each retrieval or prompt change is a row in the results table below,
with numbers from a hand-labeled eval set.

## How it works

```
job post ──► extract requirements (Claude, structured output)
                    │
resume, projects ──► chunk by section and bullet ──► hybrid retriever: BM25 + bge-small embeddings (pgvector), fused with RRF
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
  compare BM25, dense, hybrid and reranked retrieval on equal terms.
- **Local embeddings** (`embeddings.py`): `BAAI/bge-small-en-v1.5` and an `ms-marco-MiniLM`
  cross-encoder via ONNX (fastembed). No GPU, no embedding API bill.
- **Postgres + pgvector** (`pgstore.py`): chunks upserted by id, HNSW cosine index. Gives the
  same rankings as the in-memory index (checked in tests).
- **Hybrid search** with reciprocal rank fusion: uses ranks only, so BM25 scores and cosine
  similarities combine without tuning.
- **Tailored drafts** (`drafts.py`): resume summary, reworded bullets and a cover letter where
  every sentence cites chunk ids. `grounding.py` flags any sentence whose citation is invalid or
  that contains a number not found in the cited chunks (the most common resume embellishment).
  Requirements the candidate lacks come back as `honest_gaps` instead of being implied.
- **Interview prep** (`interview.py`): likely questions per job post, each pointed at the stories
  to draw on, plus "gap" questions to prepare honest answers for. Practice answers are graded on a
  STAR rubric and cross-checked against the resume for inflated claims.
- **Citation checker** (`fit_gap.check_citation`): a pure function with unit tests.

## Web app

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Four tabs: **Fit report**, **Tailored draft**, **Interview prep**, and a **Retrieval explorer** that
shows BM25, dense and hybrid results side by side (never needs a model). Pick the fictional sample
candidate or upload your own resume (parsed in memory, never stored), then pick a sample or real
job post or paste one. Each live run shows its latency, token count and cost.

The app is free to run. Pick an engine in the sidebar:

| Engine | Cost | Covers |
|---|---|---|
| **Gemini (free)** (default when a key is set) | none, Google's free tier | Any resume and any job post, live. |
| **Free demo** | none | Precomputed results for the fictional sample candidate and the 10 bundled job posts, labeled as precomputed. No API calls. |
| **Claude (your API key)** | the visitor's own | Any resume and any job post. The key is used for that session only, never stored. |

If the free Gemini quota runs out, the app says so and shows the precomputed result for bundled
jobs. The same citation and number checks run on every engine's output. The app never spends
`ANTHROPIC_API_KEY` from its own environment, so a public deployment cannot bill you; set
`JOBCOPILOT_USE_ENV_KEY=1` to allow it when you run the app yourself.

### Turn on free Gemini

1. Create a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). Keep the
   project it belongs to on the free tier (do not enable billing on it) and it costs nothing.
2. Streamlit Community Cloud: app → Settings → Secrets, add `GEMINI_API_KEY = "your-key"`.
   Running locally: `export GEMINI_API_KEY=your-key` (or put it in `.streamlit/secrets.toml`).
3. CLI: `JOBCOPILOT_BACKEND=gemini jobcopilot fit --docs resume.pdf --job job.md`.

`GEMINI_MODEL` picks another model (default `gemini-3.8-flash`). Requests use a light thinking
level (`GEMINI_THINKING` overrides it) and time out after `GEMINI_TIMEOUT` seconds (default 90); a
slow or rate-limited request is retried once on `GEMINI_FALLBACK_MODEL` (default
`gemini-3.5-flash-lite`). Google may use free-tier requests
to improve its products, so the app tells visitors that before they upload a resume. Free-tier
limits are per minute and per day; your current numbers are in AI Studio.

### Rebuilding the free demo

The demo's results live in `data/demo/*.json`. Each file records hashes of the sample resume and job
post it came from; if either changes, the app ignores that file until it is rebuilt. Rebuild with:

```bash
JOBCOPILOT_BACKEND=gemini GEMINI_API_KEY=... python scripts/build_demo_cache.py   # free
```

or run the **build-demo-cache** GitHub Action (Actions tab), which uses a `GEMINI_API_KEY`
repository secret and commits the result. The script only ever reads `data/sample/resume.md`, never
`data/private`, because the output is public.

### Deploy

- **Streamlit Community Cloud** (free): New app → this repo → main file `app/streamlit_app.py`,
  Python 3.12. Add `GEMINI_API_KEY` under Secrets for free live analysis. Dependencies come from `requirements.txt`.
- **Docker** (Render, Fly.io, Hugging Face Spaces): the `Dockerfile` bakes in the embedding model
  and serves on `$PORT`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login            # or: export ANTHROPIC_API_KEY=...

pytest                                              # no API calls
python evals/retrieval_eval.py evals/labels/sample.json   # no API calls
jobcopilot search "deploying models behind an API" --docs data/sample/resume.md
jobcopilot fit --docs data/sample/resume.md --job data/sample/job_llm_engineer.md
jobcopilot draft --docs data/sample/resume.md --job data/sample/job_cv_mlops.md --name "Riya Kapoor"
jobcopilot questions --docs data/sample/resume.md --job data/sample/job_cv_mlops.md
jobcopilot grade --docs data/sample/resume.md -q "Tell me about a latency win" -a "I cut latency from 300 ms to 40 ms..."
```

The first dense or hybrid run downloads the embedding model (about 70 MB). Use
`--retriever bm25` to skip that. For the Postgres backend:

```bash
docker compose up -d
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/jobcopilot
jobcopilot fit --docs data/sample/resume.md --job data/sample/job_llm_engineer.md --retriever pg-hybrid
python evals/retrieval_eval.py evals/labels/sample.json --retrievers bm25 pgvector pg-hybrid
```

Put your real resume and job posts in `data/private/` (git-ignored). The public demo uses a
fictional candidate in `data/sample/`.

The model defaults to `claude-opus-5-5`. Set `JOBCOPILOT_MODEL=claude-sonnet-5-5` for cheaper
iteration. Requests opt into server-side refusal fallbacks.

## Results

Retrieval on the sample set: 3 job posts, 26 hand-labeled requirements, 23 with evidence in
the resume (3 are true gaps). Brackets are 95% bootstrap confidence intervals over
requirements; the Δ column is a paired bootstrap against BM25.

**recall@5**

| Retriever | recall@5 (95% CI) | MRR (95% CI) | Δ recall vs bm25 (95% CI) | ms/query | Missed entirely |
|---|---|---|---|---|---|
| bm25 | 0.634 (0.46–0.81) | 0.696 (0.50–0.87) | baseline | <0.1 | R2, cv3, cv4, cv9, ds1, ds4 |
| dense (bge-small) | 0.833 (0.72–0.94) | 0.800 (0.65–0.93) | +0.02 to +0.38 | 3.8 | cv9 |
| hybrid (RRF) | **0.841** (0.70–0.96) | **0.817** (0.65–0.96) | +0.08 to +0.36 | 3.7 | cv9, ds4 |
| pgvector / pg-hybrid | same as dense / hybrid | | | 4.0 / 4.5 | |
| + cross-encoder rerank | not yet measured | | | | |

**recall@3** (tighter budget, closer to what the judge prompt sees)

| Retriever | recall@3 (95% CI) | Δ recall vs bm25 (95% CI) |
|---|---|---|
| bm25 | 0.620 (0.44–0.79) | baseline |
| dense | 0.645 (0.48–0.80) | -0.18 to +0.23 |
| hybrid | **0.707** (0.53–0.86) | +0.00 to +0.20 |

What this says:
- Embeddings fix vocabulary mismatch. BM25 misses "large language model APIs" vs "LLM API"
  and "controlled experiments" vs "A/B tests"; dense search finds both.
- Dense alone gets worse at small k (it loses keyword hits such as the "ROAS, CAC" bullet); hybrid keeps
  both strengths and is the only retriever whose gain over BM25 holds at k=3 and k=5.
- With 23 labeled requirements the intervals are wide. Growing the labeled set is the next
  lever for trustworthy comparisons.

Numbers above were measured with the int8-quantized ONNX build of bge-small. The default
download is the fp32 build, so your numbers may differ slightly. Reproduce with
`python evals/retrieval_eval.py evals/labels/sample.json --markdown`.

### Real job posts

Seven current postings for AI engineer, ML engineer, computer vision and data scientist roles
in India (on-site and remote), saved with source links in `data/jobs/`. Their 54 requirements are
hand-labeled against my own resume (19 are honest gaps). The resume itself stays out of the repo
(`data/private/`), so these rows are reproducible only with it.

| Retriever | recall@5 (95% CI) | MRR (95% CI) | Δ recall vs bm25 (95% CI) | recall@3 |
|---|---|---|---|---|
| bm25 | 0.662 (0.54–0.78) | 0.711 (0.58–0.83) | baseline | 0.640 |
| dense | 0.667 (0.54–0.79) | 0.666 (0.53–0.80) | -0.10 to +0.11 | 0.583 |
| hybrid | **0.754** (0.64–0.86) | **0.744** (0.62–0.86) | +0.03 to +0.17 | 0.640 |

On real posts the gain from embeddings alone disappears, and hybrid is again the only reliable
improvement. The remaining misses need inference, not matching: "domain experience in supply chain
or logistics" should find the warehouse-counting work, and "large real-world image datasets"
should find "10,000+ frames from self-recorded warehouse video". That points to LLM query rewriting
as the next retrieval experiment.

End-to-end (`evals/fitgap_eval.py` and `evals/draft_eval.py`, call the API): verdict accuracy, citation validity,
and hallucinated-strength rate (labeled gaps the model called a match). To fill in.

## Roadmap

- [x] **Week 1:** chunking, BM25, cited fit/gap with citation checker, retrieval eval, tests
- [x] **Week 2:** Postgres + pgvector store, local embedding model, hybrid search with
      reciprocal rank fusion, cross-encoder reranker, bootstrap confidence intervals.
- [x] **Week 3:** 7 real job posts labeled, tailored drafts with sentence-level citation and
      number checks, interview questions and STAR grading with resume cross-checks.
- [ ] **Open experiments:** measure the reranker, LLM query rewriting for inference-style
      requirements, fill in the end-to-end tables, LLM-judge agreement with hand labels (Cohen's kappa).
- [x] **Week 4:** Streamlit app with per-session keys, free live analysis on Gemini, a
      precomputed demo fallback and per-run cost readout;
      Streamlit Cloud and Docker deploy config; headless app tests in CI.
- [ ] **Next:** live demo link, a 2-minute demo video, measured cost per report in the results table.
