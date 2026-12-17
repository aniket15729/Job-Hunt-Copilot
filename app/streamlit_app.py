"""Job Hunt Copilot web app.

  streamlit run app/streamlit_app.py

Free to run. Engines for the fit report, tailored draft and interview prep:

- Gemini (free): live analysis of any resume and job post on the Gemini API free
  tier. On when GEMINI_API_KEY is set as a Streamlit secret or environment variable.
- Free demo: precomputed outputs for the fictional sample candidate and the bundled
  job posts (data/demo, built by scripts/build_demo_cache.py). No API calls. Also
  the fallback when the free Gemini quota runs out.
- Claude: a visitor pastes their own key, used for their session only and never
  stored. The app never spends ANTHROPIC_API_KEY from its environment unless
  JOBCOPILOT_USE_ENV_KEY=1 is set (for running it yourself).

The retrieval explorer never needs a model.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

import anthropic
import streamlit as st

# Import the package from this checkout, not from site-packages. Streamlit Cloud
# installs `.[app]` once and does not reinstall it when only code changes, so an
# installed copy would keep serving old code after every redeploy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobcopilot import demo, llm  # noqa: E402
from jobcopilot.drafts import draft  # noqa: E402
from jobcopilot.fit_gap import assess  # noqa: E402
from jobcopilot.ingest import Chunk, chunk_document, ingest, load_text  # noqa: E402
from jobcopilot.interview import grade, questions  # noqa: E402
from jobcopilot.retrieval import build_retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUME = ROOT / "data/sample/resume.md"
JOB_FILES = sorted((ROOT / "data/sample").glob("job_*.md")) + sorted((ROOT / "data/jobs").glob("*.md"))
DEMO_DIR = Path(os.environ.get("JOBCOPILOT_DEMO_DIR", ROOT / "data/demo"))
USE_ENV_KEY = os.environ.get("JOBCOPILOT_USE_ENV_KEY") == "1" and bool(os.environ.get("ANTHROPIC_API_KEY"))
GEMINI, DEMO, CLAUDE = "Gemini (free)", "Free demo (precomputed)", "Claude (your API key)"


def secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file
        value = None
    return value or os.environ.get(name) or None


GEMINI_KEY = secret("GEMINI_API_KEY")
ICON = {"strong": "✅", "partial": "🟡", "gap": "❌"}

st.set_page_config(page_title="Job Hunt Copilot", page_icon="🧭", layout="wide")


# ---------- data loading ----------

@st.cache_data(show_spinner=False)
def chunks_from_upload(name: str, data: bytes) -> list[Chunk]:
    suffix = Path(name).suffix.lower() or ".txt"
    with tempfile.TemporaryDirectory() as tmp:  # parsed in memory, deleted right after
        path = Path(tmp) / f"resume{suffix}"
        path.write_bytes(data)
        return chunk_document(load_text(path), source="resume")


@st.cache_resource(show_spinner="Building the search index…")
def retriever_for(key: str, kind: str, _chunks: tuple[Chunk, ...]):
    return build_retriever(kind, list(_chunks))


def job_label(p: Path) -> str:
    first = p.read_text().splitlines()[0].lstrip("# ").strip()
    return ("Sample: " if p.parent.name == "sample" else "Real: ") + first


# ---------- sidebar ----------

with st.sidebar:
    st.header("Your documents")
    source = st.radio("Candidate", ["Sample candidate (fictional)", "Upload my resume"], label_visibility="collapsed")
    if source == "Upload my resume":
        up = st.file_uploader("Resume (PDF, Markdown or text)", type=["pdf", "md", "txt"])
        st.caption("Processed in memory for this session only. Nothing is saved.")
        if up is None:
            st.info("Upload a resume, or switch to the sample candidate.")
            st.stop()
        chunks = chunks_from_upload(up.name, up.getvalue())
        cache_key = hashlib.sha256(up.getvalue()).hexdigest()
    else:
        chunks = ingest([SAMPLE_RESUME])
        cache_key = "sample"
    is_sample = cache_key == "sample"

    kind = st.selectbox("Retriever", ["hybrid", "bm25", "dense", "rerank"],
                        help="hybrid = keyword (BM25) + embeddings, fused with reciprocal rank fusion")

    st.header("Model")
    engines = ([GEMINI] if GEMINI_KEY else []) + [DEMO, CLAUDE]
    default = CLAUDE if USE_ENV_KEY else engines[0]
    engine = st.radio("Engine", engines, index=engines.index(default),
                      help="Gemini runs live on Google's free tier. The free demo serves results precomputed for "
                           "the sample candidate and bundled jobs. Claude uses your own API key.")
    user_key = ""
    if engine == CLAUDE:
        user_key = st.text_input("Your Anthropic API key", type="password",
                                 help="Used only for requests in this session. Never stored or logged.")
        if user_key:
            with llm.session(backend="claude"):
                st.caption(f"Using your key with {llm.model_name()}.")
        elif USE_ENV_KEY:
            st.caption("Using the key from this machine's environment.")
        else:
            st.caption("Paste a key to run live analysis. Billed to your Anthropic account.")
    elif engine == GEMINI:
        with llm.session(backend="gemini"):
            st.caption(f"Live analysis with {llm.model_name()} on Google's free tier. No cost. If the free "
                       "quota runs out, bundled jobs fall back to precomputed results. Google may use free-tier "
                       "requests to improve its products, so upload only what you are happy to share.")
    else:
        st.caption("No key, no cost. Results were generated ahead of time for the fictional sample "
                   "candidate and the bundled job posts.")

try:
    retriever = retriever_for(f"{cache_key}:{kind}", kind, tuple(chunks))
except Exception as e:  # e.g. a model download blocked by the host
    st.sidebar.error(f"Could not load the {kind} retriever ({e}). Falling back to BM25.")
    retriever = retriever_for(f"{cache_key}:bm25", "bm25", tuple(chunks))


def can_call() -> bool:
    if engine == GEMINI:
        return True
    if engine == CLAUDE and (user_key or USE_ENV_KEY):
        return True
    if engine == CLAUDE:
        st.warning("Paste your Anthropic API key in the sidebar, or switch to the free demo.")
    return False


def run_llm(label: str, fn):
    """Run an LLM-backed feature with the chosen engine, a spinner, error handling and a cost readout."""
    if not can_call():
        return None
    backend = "gemini" if engine == GEMINI else "claude"
    st.session_state["rate_limited"] = False
    try:
        with st.spinner(label), llm.session(user_key or None, backend=backend, gemini_key=GEMINI_KEY) as usage:
            t0 = time.perf_counter()
            result = fn()
            elapsed = time.perf_counter() - t0
    except anthropic.AuthenticationError:
        st.error("That API key was rejected. Check it and try again.")
        return None
    except llm.RateLimited as e:
        st.session_state["rate_limited"] = True
        wait = f" Try again in about {e.retry_after:.0f} seconds." if e.retry_after else " Try again later."
        st.warning("The free Gemini quota is used up for the moment." + wait +
                   " You can also pick the free demo, or Claude with your own key.")
        return None
    except (anthropic.APIError, llm.RefusalError, llm.BackendError) as e:
        st.error(f"The request failed: {e}")
        return None
    except ValueError as e:  # the model returned JSON that does not fit the schema
        st.error(f"The model's answer could not be read ({e.__class__.__name__}). Please try again.")
        return None
    tokens_in = sum(u.input_tokens for u in usage)
    tokens_out = sum(u.output_tokens for u in usage)
    costs = [u.cost_usd for u in usage if u.cost_usd is not None]
    cost = ", free tier" if backend == "gemini" else (f", about ${sum(costs):.3f}" if costs else "")
    who = "Gemini" if backend == "gemini" else "Claude"
    st.caption(f"{len(usage)} {who} call(s), {elapsed:.1f}s, {tokens_in:,} in / {tokens_out:,} out tokens{cost}")
    return result


# ---------- job post ----------

st.title("Job Hunt Copilot")
st.caption("Check your fit for a job, tailor your application and prepare for the interview. "
           "Every claim is cited to your own resume, and code checks the citations.")

options = {job_label(p): p for p in JOB_FILES}
choice = st.selectbox("Job post", ["Paste my own…", *options], index=1)
job_path: Path | None = None
if choice == "Paste my own…":
    job_text = st.text_area("Paste the job post", height=220)
else:
    job_path = options[choice]
    job_text = job_path.read_text()
    with st.expander("Show job post"):
        st.markdown(job_text)

context = (cache_key, choice, demo.text_hash(job_text), engine)


LIVE_HINT = ("pick Gemini (free) in the sidebar" if GEMINI_KEY else "choose Claude and paste your API key")


def demo_outputs(quiet: bool = False) -> demo.CachedOutputs | None:
    """Precomputed outputs for the current choice, or None after showing a note that says why not."""
    if not is_sample or job_path is None:
        if not quiet:
            what = "the fictional sample candidate" if not is_sample else "the bundled job posts"
            st.info(f"The free demo only covers {what}, because its results are generated ahead of time. "
                    f"For your own resume or a job post you paste, {LIVE_HINT}.")
        return None
    cached = demo.load(job_path, job_text, SAMPLE_RESUME.read_text(encoding="utf-8"), DEMO_DIR)
    if cached is None and not quiet:
        st.info(f"No precomputed result for this job post yet. Pick another one, or {LIVE_HINT}.")
    return cached


def precomputed_note(c: demo.CachedOutputs) -> None:
    st.info(f"Precomputed result: generated ahead of time with {c.model} ({c.retriever} retrieval) for the "
            "fictional sample candidate. No API call was made.")


def produce(slot: str, label: str, live_fn, cached_fn) -> None:
    """Fill session_state[slot] with (context, result, cached_outputs_or_None)."""
    if engine == DEMO:
        c = demo_outputs()
        st.session_state[slot] = (context, cached_fn(c), c) if c else None
        return
    res = run_llm(label, live_fn)
    if res is None and st.session_state.get("rate_limited"):
        c = demo_outputs(quiet=True)  # out of free quota: show the precomputed result if there is one
        st.session_state[slot] = (context, cached_fn(c), c) if c else None
        return
    st.session_state[slot] = (context, res, None) if res is not None else None


def current(slot: str):
    """The stored result for this slot if it was made for the current resume, job and engine."""
    item = st.session_state.get(slot)
    if not item or item[0] != context:
        return None, None
    if item[2] is not None:
        precomputed_note(item[2])
    return item[1], item[2]

fit_tab, draft_tab, prep_tab, explore_tab = st.tabs(["Fit report", "Tailored draft", "Interview prep", "Retrieval explorer"])

# ---------- fit report ----------

with fit_tab:
    st.write("Scores each requirement as a strong match, partial match or gap, quoting the resume line it relied on. "
             "A claim whose quote is not in the cited line is downgraded to a gap.")
    if st.button("Analyze fit", type="primary", disabled=not job_text.strip()):
        produce("fit", "Reading the job post and checking your evidence…",
                lambda: assess(job_text, retriever), lambda c: c.fit())
    report, _ = current("fit")
    if report:
        counts = {v: sum(a.verdict == v for a in report.assessments) for v in ICON}
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Weighted match", f"{report.score:.0f}%")
        c2.metric("Strong", counts["strong"]); c3.metric("Partial", counts["partial"]); c4.metric("Gaps", counts["gap"])
        for a in report.assessments:
            with st.container(border=True):
                tag = "must-have" if a.requirement.priority == "must" else "nice to have"
                st.markdown(f"**{ICON[a.verdict]} {a.requirement.text}**  ·  _{tag}_")
                st.write(a.reasoning)
                if a.quote:
                    st.markdown(f"> {a.quote}")
                    st.caption("Cited: " + ", ".join(c.id for c in a.evidence))
                for n in a.notes:
                    st.caption(f"⚠️ {n}")

# ---------- tailored draft ----------

with draft_tab:
    st.write("A resume summary, reworded bullets and a short cover letter for this job. Each sentence cites your resume; "
             "sentences with invalid citations or numbers that are not in your resume are flagged.")
    name = "" if engine == DEMO else st.text_input("Your name for the cover letter", value="")
    if st.button("Write tailored draft", type="primary", disabled=not job_text.strip()):
        produce("draft", "Drafting…", lambda: draft(job_text, retriever, candidate_name=name or "the candidate"),
                lambda c: c.draft())
    d, _ = current("draft")
    if d:
        st.metric("Sentences passing grounding checks", f"{d.grounding_rate:.0%}")

        def show(c):
            st.markdown(c.text)
            meta = "Cited: " + (", ".join(x.id for x in c.cited) or "none")
            st.caption(meta + ("" if c.ok else "  ·  ⚠️ " + "; ".join(c.problems)))

        st.subheader("Summary")
        for c in d.summary:
            show(c)
        st.subheader("Bullets")
        for _, c in d.bullets:
            show(c)
        st.subheader("Cover letter")
        for c in d.cover_letter:
            show(c)
        if d.honest_gaps:
            st.subheader("Gaps to address honestly")
            for g in d.honest_gaps:
                st.markdown(f"- {g}")

# ---------- interview prep ----------

with prep_tab:
    st.write("Likely questions for this job, the parts of your resume to draw on, and feedback on your practice answers.")
    n = 8 if engine == DEMO else st.slider("Number of questions", 4, 12, 8)
    if st.button("Generate questions", type="primary", disabled=not job_text.strip()):
        produce("questions", "Thinking like the interviewer…", lambda: questions(job_text, retriever, n=n),
                lambda c: c.questions())
    qs, _ = current("questions")
    if qs:
        labels = [f"[{q.kind}] {q.question}" for q in qs]
        pick = st.radio("Pick a question to practise", range(len(qs)), format_func=lambda i: labels[i])
        q = qs[pick]
        st.caption(f"Probes: {q.requirement}. Tip: {q.tip}")
        st.caption("Draw on: " + (", ".join(q.story_ids) or "nothing in your resume; prepare an honest answer"))
        answer = st.text_area("Your answer", height=180, key=f"answer-{pick}")
        if engine == DEMO:
            st.caption(f"Grading a practice answer needs a live model: {LIVE_HINT}.")
        if st.button("Grade my answer", disabled=not answer.strip() or engine == DEMO):
            res = run_llm("Grading…", lambda: grade(q.question, answer, retriever, documents=chunks))
            if res:
                g, flags = res
                st.metric("Score", f"{g.score}/8")
                cols = st.columns(4)
                for col, (label, val) in zip(cols, [("Situation/task", g.situation_task), ("Action", g.action),
                                                    ("Result", g.result), ("Relevance", g.relevance)]):
                    col.metric(label, f"{val}/2")
                st.write(g.feedback)
                for issue in g.consistency_issues + flags:
                    st.warning(issue)

# ---------- retrieval explorer ----------

with explore_tab:
    st.write("See what each retriever finds for a requirement. No API key needed.")
    default_q = next((ln.strip("-• ").strip() for ln in job_text.splitlines() if len(ln.strip()) > 25), "")
    query = st.text_input("Requirement or query", value=default_q)
    if query:
        cols = st.columns(3)
        for col, name in zip(cols, ["bm25", "dense", "hybrid"]):
            with col:
                st.markdown(f"**{name}**")
                t0 = time.perf_counter()
                hits = retriever_for(f"{cache_key}:{name}", name, tuple(chunks)).search(query, k=5)
                st.caption(f"{1000 * (time.perf_counter() - t0):.1f} ms")
                for h in hits:
                    st.markdown(f"`{h.score:.3f}` {h.chunk.text}")
