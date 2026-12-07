"""Headless test of the Streamlit app with the model and embeddings stubbed out."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

from jobcopilot import embeddings, fit_gap, llm  # noqa: E402
from jobcopilot.fit_gap import Assessment, AssessmentList, RequirementList, Requirement  # noqa: E402

from test_retrieval import FakeEmbedder  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py")


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(embeddings, "default_embedder", lambda: FakeEmbedder())

    def fake_parse(*, system, user, schema, effort="medium"):
        if schema is RequirementList:
            return RequirementList(requirements=[Requirement(id="R1", text="Docker", priority="must"),
                                                 Requirement(id="R2", text="AWS", priority="nice")])
        return AssessmentList(assessments=[
            Assessment(requirement_id="R1", verdict="strong", evidence_ids=["resume:skills:2"],
                       quote="Docker", reasoning="Listed in skills."),
            Assessment(requirement_id="R2", verdict="gap", evidence_ids=[], quote="", reasoning="Not mentioned."),
        ])

    monkeypatch.setattr(fit_gap.llm, "parse", fake_parse)


def test_app_loads_and_explorer_works_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Job Hunt Copilot"
    assert any("ms" in c.value for c in at.caption)  # explorer rendered timings


def test_fit_report_with_demo_key_and_run_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("JOBCOPILOT_DEMO_RUNS", "1")
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    analyze = next(b for b in at.button if b.label == "Analyze fit")
    analyze.click().run()
    assert not at.exception
    assert at.metric[0].value == "67%"  # must-have strong (2 of 3 weighted points)
    analyze = next(b for b in at.button if b.label == "Analyze fit")
    analyze.click().run()
    assert any("Demo limit reached" in w.value for w in at.warning)
