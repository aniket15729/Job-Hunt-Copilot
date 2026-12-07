"""Job Hunt Copilot web app.

  streamlit run app/streamlit_app.py

Works without an API key for the retrieval explorer. The fit report, tailored
draft and interview prep call Claude: visitors can paste their own key (used for
their session only, never stored), or the deployment can set ANTHROPIC_API_KEY
as a secret, in which case each session gets a small number of runs.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path

import anthropic
import streamlit as st

from jobcopilot import llm
from jobcopilot.drafts import draft
from jobcopilot.fit_gap import assess
from jobcopilot.ingest import Chunk, chunk_document, ingest, load_text
from jobcopilot.interview import grade, questions
from jobcopilot.retrieval import build_retriever

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUME = ROOT / "data/sample/resume.md"
JOB_FILES = sorted((ROOT / "data/sample").glob("job_*.md")) + sorted((ROOT / "data/jobs").glob("*.md"))
DEMO_RUNS = int(os.environ.get("JOBCOPILOT_DEMO_RUNS", "5"))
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

    kind = st.selectbox("Retriever", ["hybrid", "bm25", "dense", "rerank"],
                        help="hybrid = keyword (BM25) + embeddings, fused with reciprocal rank fusion")

    st.header("Claude API")
    user_key = st.text_input("Your Anthropic API key (optional)", type="password",
                             help="Used only for requests in this session. Never stored or logged.")
    server_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    runs_used = st.session_state.setdefault("runs", 0)
    if user_key:
        st.caption(f"Using your key with {llm.model_name()}.")
    elif server_key:
        st.caption(f"Demo key: {max(DEMO_RUNS - runs_used, 0)} of {DEMO_RUNS} runs left this session. "
                   "Add your own key for more.")
    else:
        st.caption("No key set. The retrieval explorer still works.")

try:
    retriever = retriever_for(f"{cache_key}:{kind}", kind, tuple(chunks))
except Exception as e:  # e.g. a model download blocked by the host
    st.sidebar.error(f"Could not load the {kind} retriever ({e}). Falling back to BM25.")
    retriever = retriever_for(f"{cache_key}:bm25", "bm25", tuple(chunks))


def can_call() -> bool:
    if user_key:
        return True
    if not server_key:
        st.warning("This needs a Claude API key. Add yours in the sidebar.")
        return False
    if st.session_state["runs"] >= DEMO_RUNS:
        st.warning("Demo limit reached for this session. Add your own API key in the sidebar to continue.")
        return False
    return True


def run_llm(label: str, fn):
    """Run an LLM-backed feature with the right key, a spinner, error handling and a cost readout."""
    if not can_call():
        return None
    try:
        with st.spinner(label), llm.session(user_key or None) as usage:
            t0 = time.perf_counter()
            result = fn()
            elapsed = time.perf_counter() - t0
    except anthropic.AuthenticationError:
        st.error("That API key was rejected. Check it and try again.")
        return None
    except (anthropic.APIError, llm.RefusalError) as e:
        st.error(f"The request failed: {e}")
        return None
    if not user_key:
        st.session_state["runs"] += 1
    tokens_in = sum(u.input_tokens for u in usage)
    tokens_out = sum(u.output_tokens for u in usage)
    costs = [u.cost_usd for u in usage if u.cost_usd is not None]
    cost = f", about ${sum(costs):.3f}" if costs else ""
    st.caption(f"{len(usage)} Claude call(s), {elapsed:.1f}s, {tokens_in:,} in / {tokens_out:,} out tokens{cost}")
    return result


# ---------- job post ----------

st.title("Job Hunt Copilot")
st.caption("Check your fit for a job, tailor your application and prepare for the interview. "
           "Every claim is cited to your own resume, and code checks the citations.")

options = {job_label(p): p for p in JOB_FILES}
choice = st.selectbox("Job post", ["Paste my own…", *options], index=1)
if choice == "Paste my own…":
    job_text = st.text_area("Paste the job post", height=220)
else:
    job_text = options[choice].read_text()
    with st.expander("Show job post"):
        st.markdown(job_text)

fit_tab, draft_tab, prep_tab, explore_tab = st.tabs(["Fit report", "Tailored draft", "Interview prep", "Retrieval explorer"])

# ---------- fit report ----------

with fit_tab:
    st.write("Scores each requirement as a strong match, partial match or gap, quoting the resume line it relied on. "
             "A claim whose quote is not in the cited line is downgraded to a gap.")
    if st.button("Analyze fit", type="primary", disabled=not job_text.strip()):
        st.session_state["fit"] = run_llm("Reading the job post and checking your evidence…",
                                          lambda: assess(job_text, retriever))
    report = st.session_state.get("fit")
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
    name = st.text_input("Your name for the cover letter", value="")
    if st.button("Write tailored draft", type="primary", disabled=not job_text.strip()):
        st.session_state["draft"] = run_llm("Drafting…", lambda: draft(job_text, retriever, candidate_name=name or "the candidate"))
    d = st.session_state.get("draft")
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
    n = st.slider("Number of questions", 4, 12, 8)
    if st.button("Generate questions", type="primary", disabled=not job_text.strip()):
        st.session_state["questions"] = run_llm("Thinking like the interviewer…", lambda: questions(job_text, retriever, n=n))
    qs = st.session_state.get("questions")
    if qs:
        labels = [f"[{q.kind}] {q.question}" for q in qs]
        pick = st.radio("Pick a question to practise", range(len(qs)), format_func=lambda i: labels[i])
        q = qs[pick]
        st.caption(f"Probes: {q.requirement}. Tip: {q.tip}")
        st.caption("Draw on: " + (", ".join(q.story_ids) or "nothing in your resume; prepare an honest answer"))
        answer = st.text_area("Your answer", height=180, key=f"answer-{pick}")
        if st.button("Grade my answer", disabled=not answer.strip()):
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
