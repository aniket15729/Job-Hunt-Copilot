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


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gemini_backend_sends_inline_schema_and_reports_zero_cost(monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout=None):
        sent["body"] = json.loads(req.data)
        sent["key"] = req.get_header("X-goog-api-key")
        answer = json.dumps({"requirements": [{"id": "R1", "text": "Docker", "priority": "must"}]})
        body = {"candidates": [{"content": {"parts": [{"text": answer}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}
        return Resp(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with llm.session(backend="gemini", gemini_key="g-key") as usage:
        out = llm.parse(system="s", user="u", schema=RequirementList)
    assert out.requirements[0].text == "Docker"
    schema = sent["body"]["generationConfig"]["responseJsonSchema"]
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["properties"]["requirements"]["items"]["properties"]["priority"]["enum"] == ["must", "nice"]
    assert sent["key"] == "g-key" and sent["body"]["systemInstruction"]["parts"][0]["text"] == "s"
    assert usage[0].cost_usd == 0.0
    assert llm.backend() == "claude"  # override does not leak out of the session


def test_gemini_rate_limit_is_raised_when_wait_is_long(monkeypatch):
    import urllib.error

    def fake_urlopen(req, timeout=None):
        body = b'{"error": {"code": 429, "details": [{"retryDelay": "40s"}]}}'
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("GEMINI_MAX_RETRY_WAIT", "8")
    with llm.session(backend="gemini", gemini_key="g-key"):
        try:
            llm.parse(system="s", user="u", schema=RequirementList)
        except llm.RateLimited as e:
            assert e.retry_after == 40
        else:
            raise AssertionError("expected RateLimited")


def test_gemini_slow_model_falls_back_to_lighter_model(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data)
        seen.append((req.full_url, body["generationConfig"].get("thinkingConfig")))
        if len(seen) == 1:
            raise TimeoutError("The read operation timed out")
        answer = json.dumps({"requirements": []})
        return Resp(json.dumps({"candidates": [{"content": {"parts": [{"text": answer}]}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    with llm.session(backend="gemini", gemini_key="g-key") as usage:
        llm.parse(system="s", user="u", schema=RequirementList, effort="high")
    assert "gemini-3.8-flash:" in seen[0][0] and "gemini-3.5-flash-lite:" in seen[1][0]
    assert seen[0][1] == {"thinkingLevel": "medium"}  # never the slow default "high"
    assert usage[0].model == "gemini-3.5-flash-lite"


def test_gemini_timeout_on_every_model_gives_a_clear_error(monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with llm.session(backend="gemini", gemini_key="g-key"):
        try:
            llm.parse(system="s", user="u", schema=RequirementList)
        except llm.BackendError as e:
            assert "did not answer in time" in str(e)
        else:
            raise AssertionError("expected BackendError")
