"""Headless test of the Streamlit app with the model and embeddings stubbed out."""

import importlib.util
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

from jobcopilot import embeddings, llm  # noqa: E402
from jobcopilot.drafts import BulletRewrite, CitedSentence, DraftOutput  # noqa: E402
from jobcopilot.fit_gap import Assessment, AssessmentList, Requirement, RequirementList  # noqa: E402
from jobcopilot.interview import Question, QuestionSet  # noqa: E402

from test_retrieval import FakeEmbedder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app/streamlit_app.py")
CALLS: list[str] = []


def fake_parse(*, system, user, schema, effort="medium"):
    CALLS.append(schema.__name__)
    if schema is RequirementList:
        return RequirementList(requirements=[Requirement(id="R1", text="Docker", priority="must"),
                                             Requirement(id="R2", text="AWS", priority="nice")])
    if schema is AssessmentList:
        return AssessmentList(assessments=[
            Assessment(requirement_id="R1", verdict="strong", evidence_ids=["resume:skills:2"],
                       quote="Docker", reasoning="Listed in skills."),
            Assessment(requirement_id="R2", verdict="gap", evidence_ids=[], quote="", reasoning="Not mentioned."),
        ])
    if schema is DraftOutput:
        s = CitedSentence(text="Ships Docker services.", cites=["resume:skills:2"])
        return DraftOutput(summary=[s], bullets=[BulletRewrite(original_id="resume:skills:2", sentence=s)],
                           cover_letter=[s], honest_gaps=["AWS"])
    if schema is QuestionSet:
        return QuestionSet(questions=[Question(question="How do you use Docker?", kind="technical",
                                               requirement="Docker", story_ids=["resume:skills:2"],
                                               tip="Be concrete.")])
    raise AssertionError(schema)


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(embeddings, "default_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(llm, "parse", fake_parse)
    for mod in ("fit_gap", "drafts", "interview"):
        monkeypatch.setattr(f"jobcopilot.{mod}.llm.parse", fake_parse)
    for var in ("ANTHROPIC_API_KEY", "JOBCOPILOT_BACKEND", "GEMINI_API_KEY", "JOBCOPILOT_USE_ENV_KEY"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def demo_cache(tmp_path, monkeypatch):
    """Build the demo cache with the fake model, the way scripts/build_demo_cache.py does."""
    spec = importlib.util.spec_from_file_location("build_demo_cache", ROOT / "scripts/build_demo_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "DEMO_DIR", tmp_path)
    assert mod.main(["--retriever", "bm25", "--only", "job_cv_mlops"]) == 0
    monkeypatch.setenv("JOBCOPILOT_DEMO_DIR", str(tmp_path))
    CALLS.clear()
    return tmp_path


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception


def job_box(at):
    return next(s for s in at.selectbox if s.label == "Job post")


def pick_job(at, stem_text):
    box = job_box(at)
    box.set_value(next(o for o in box.options if stem_text in o)).run()


def test_app_loads_and_explorer_works_without_key():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Job Hunt Copilot"
    assert any("ms" in c.value for c in at.caption)  # explorer rendered timings
    assert at.sidebar.radio[1].value.startswith("Free demo")


def test_demo_serves_precomputed_outputs_without_any_model_call(demo_cache):
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    pick_job(at, "Harborline")
    click(at, "Analyze fit")
    assert at.metric[0].value == "67%"
    click(at, "Write tailored draft")
    click(at, "Generate questions")
    assert any("Precomputed result" in i.value for i in at.info)
    assert any("How do you use Docker?" in str(r.options) for r in at.radio)
    assert CALLS == []  # nothing live, nothing billed


def test_demo_explains_that_pasted_jobs_need_a_live_model(demo_cache):
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    job_box(at).set_value("Paste my own…").run()
    at.text_area[0].input("We need Docker and AWS.").run()
    click(at, "Analyze fit")
    assert any("only covers the bundled job posts" in i.value for i in at.info)
    assert CALLS == []


def test_stale_cache_is_ignored(demo_cache):
    f = next(demo_cache.glob("*.json"))
    f.write_text(f.read_text().replace('"job_sha": "', '"job_sha": "x'))
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    pick_job(at, "Harborline")
    click(at, "Analyze fit")
    assert any("No precomputed result" in i.value for i in at.info)


def test_claude_needs_a_pasted_key_and_ignores_server_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")  # must not be spent
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[1].set_value("Claude (your API key)").run()
    click(at, "Analyze fit")
    assert CALLS == []
    assert any("Paste your Anthropic API key" in w.value for w in at.warning)
    at.sidebar.text_input[0].input("sk-visitor").run()
    click(at, "Analyze fit")
    assert CALLS == ["RequirementList", "AssessmentList"]
    assert at.metric[0].value == "67%"


def test_gemini_is_default_when_key_is_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert at.sidebar.radio[1].value == "Gemini (free)"
    click(at, "Analyze fit")
    assert CALLS == ["RequirementList", "AssessmentList"]
    assert any("Gemini call(s)" in c.value and "free tier" in c.value for c in at.caption)


def test_gemini_quota_falls_back_to_precomputed(monkeypatch, demo_cache):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")

    def limited(**kw):
        raise llm.RateLimited("quota", 30)

    for mod in ("fit_gap", "drafts", "interview"):
        monkeypatch.setattr(f"jobcopilot.{mod}.llm.parse", limited)
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    pick_job(at, "Harborline")
    click(at, "Analyze fit")
    assert any("quota is used up" in w.value for w in at.warning)
    assert any("Precomputed result" in i.value for i in at.info)
    assert at.metric[0].value == "67%"
