from pathlib import Path

from jobcopilot import drafts, interview
from jobcopilot.drafts import BulletRewrite, CitedSentence, DraftOutput, draft
from jobcopilot.grounding import check_sentence, numbers
from jobcopilot.ingest import Chunk, ingest
from jobcopilot.interview import Grade, Question, QuestionSet, grade, questions
from jobcopilot.retrieval import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "data/sample/resume.md"
JOB = (ROOT / "data/sample/job_cv_mlops.md").read_text()
C = Chunk("cv:exp:3", "cv", "experience", "Exported models to ONNX and cut latency to 40 ms per frame.")


def test_numbers_normalizes_formats():
    assert numbers("10,000+ frames, 95%+ accuracy, ~150 sites, 40 ms") == {"10000", "95", "150", "40"}


def test_sentence_with_supported_number_passes():
    assert check_sentence("Cut inference latency to 40 ms with ONNX.", ["cv:exp:3"], {C.id: C}).ok


def test_inflated_number_is_flagged():
    c = check_sentence("Cut inference latency to 20 ms with ONNX.", ["cv:exp:3"], {C.id: C})
    assert not c.ok and "20" in c.problems[0]


def test_uncited_sentence_is_flagged():
    assert not check_sentence("Led a team of five.", [], {C.id: C}).ok


def test_draft_flags_only_the_unsupported_sentences(monkeypatch):
    def fake_parse(*, system, user, schema, effort="medium"):
        assert schema is DraftOutput and "resume:experience:3" in user
        return DraftOutput(
            summary=[CitedSentence(text="ML engineer who ships vision models to edge devices.", cites=["resume:summary:1"])],
            bullets=[BulletRewrite(original_id="resume:experience:3", sentence=CitedSentence(
                text="Optimised inference to 40 ms per frame on ARM cameras via ONNX export.", cites=[]))],
            cover_letter=[CitedSentence(text="I have 3 years of AWS experience.", cites=["resume:skills:2"])],
            honest_gaps=["No AWS or GCP experience"],
        )

    monkeypatch.setattr(drafts.llm, "parse", fake_parse)
    d = draft(JOB, BM25Retriever(ingest([RESUME])))
    assert d.summary[0].ok
    assert d.bullets[0][1].ok  # the rewritten bullet's own chunk counts as its citation
    assert not d.cover_letter[0].ok  # "3 years" is not in the cited chunk
    assert d.grounding_rate == round(2 / 3, 3)


def test_questions_drop_unknown_story_ids(monkeypatch):
    def fake_parse(*, system, user, schema, effort="medium"):
        return QuestionSet(questions=[Question(question="Walk me through the ONNX work.", kind="technical",
                                               requirement="runtime optimisation", tip="Give numbers.",
                                               story_ids=["resume:experience:3", "made:up:1"])])

    monkeypatch.setattr(interview.llm, "parse", fake_parse)
    qs = questions(JOB, BM25Retriever(ingest([RESUME])))
    assert qs[0].story_ids == ["resume:experience:3"]


def test_grade_flags_numbers_missing_from_resume(monkeypatch):
    def fake_parse(*, system, user, schema, effort="medium"):
        return Grade(situation_task=2, action=2, result=1, relevance=2, consistency_issues=[],
                     better_story_ids=["resume:experience:3"], feedback="Quantify the result.")

    monkeypatch.setattr(interview.llm, "parse", fake_parse)
    chunks = ingest([RESUME])
    g, flags = grade("Tell me about a latency win.", "I cut latency from 300 ms to 40 ms.",
                     BM25Retriever(chunks), documents=chunks)
    assert g.score == 7
    assert flags == ["number 300 does not appear in your documents"]
