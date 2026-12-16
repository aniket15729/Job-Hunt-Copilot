import io
import json
from pathlib import Path

from jobcopilot import demo, llm
from jobcopilot.drafts import Draft
from jobcopilot.fit_gap import CheckedAssessment, FitReport, Requirement, RequirementList
from jobcopilot.grounding import SentenceCheck
from jobcopilot.ingest import Chunk
from jobcopilot.interview import Question

C = Chunk("resume:skills:2", "resume", "skills", "Python, Docker")


def sample():
    fit = FitReport([CheckedAssessment(Requirement(id="R1", text="Docker", priority="must"), "strong", [C],
                                       "Docker", "Listed.", True, [])])
    s = SentenceCheck("Ships Docker.", [C], True, [])
    dr = Draft([s], [(C.id, s)], [s], ["AWS"])
    qs = [Question(question="Q?", kind="gap", requirement="AWS", story_ids=[], tip="Be honest.")]
    return fit, dr, qs


def test_round_trip_and_staleness(tmp_path):
    fit, dr, qs = sample()
    job = Path("data/sample/job_x.md")
    demo.save(job, resume_text="R", job_text="J", model="m", retriever="bm25", fit=fit, draft=dr,
              questions=qs, candidate_name="Riya", demo_dir=tmp_path)
    c = demo.load(job, "J", "R", tmp_path)
    assert c.fit().score == fit.score and c.fit().assessments[0].evidence == [C]
    assert c.draft().grounding_rate == dr.grounding_rate and c.draft().bullets[0][0] == C.id
    assert c.questions() == qs and c.model == "m"
    assert demo.load(job, "J changed", "R", tmp_path) is None
    assert demo.load(job, "J", "other resume", tmp_path) is None


def test_committed_cache_is_sample_only():
    """Every committed demo file was built from the fictional sample resume."""
    root = Path(__file__).resolve().parents[1]
    sample_sha = demo.text_hash((root / "data/sample/resume.md").read_text(encoding="utf-8"))
    for f in (root / "data/demo").glob("*.json"):
        assert json.loads(f.read_text())["resume_sha"] == sample_sha, f.name


def test_ollama_backend_uses_schema_and_reports_zero_cost(monkeypatch):
    sent = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent.update(json.loads(req.data))
        body = {"message": {"content": json.dumps({"requirements": [{"id": "R1", "text": "Docker", "priority": "must"}]})},
                "prompt_eval_count": 10, "eval_count": 5}
        return Resp(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with llm.session(backend="ollama") as usage:
        out = llm.parse(system="s", user="u", schema=RequirementList)
    assert out.requirements[0].text == "Docker"
    assert sent["format"] == RequirementList.model_json_schema() and sent["stream"] is False
    assert usage[0].cost_usd == 0.0 and usage[0].model.startswith("ollama/")
    assert llm.backend() == "claude"  # override does not leak out of the session
