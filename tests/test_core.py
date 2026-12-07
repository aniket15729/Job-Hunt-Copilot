from pathlib import Path

import pytest

from jobcopilot import fit_gap
from jobcopilot.fit_gap import Assessment, AssessmentList, Requirement, assess, check_citation
from jobcopilot.ingest import Chunk, chunk_document, ingest
from jobcopilot.retrieval import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "data/sample/resume.md"


def test_bullets_keep_role_context_and_section():
    chunks = {c.id: c for c in ingest([RESUME])}
    c = chunks["resume:experience:4"]
    assert c.section == "experience"
    assert c.text.startswith("ML Engineer, Lumen Vision Labs")
    assert "FastAPI" in c.text


def test_wrapped_pdf_lines_join_onto_their_bullet():
    text = "Experience\nEngineer, Acme\n  • Built a thing that\n    wraps onto two lines.\n  • Second bullet."
    chunks = chunk_document(text, "cv")
    bodies = [c.text for c in chunks]
    assert "Engineer, Acme | Built a thing that wraps onto two lines." in bodies
    assert "Engineer, Acme | Second bullet." in bodies


def test_bm25_finds_exact_skill():
    r = BM25Retriever(ingest([RESUME]))
    assert r.search("FastAPI", k=1)[0].chunk.id == "resume:experience:4"


CHUNK = Chunk("cv:exp:1", "cv", "experience", "Built a FastAPI service that writes counts to PostgreSQL.")


@pytest.mark.parametrize("a, ok", [
    (Assessment(requirement_id="R1", verdict="strong", evidence_ids=["cv:exp:1"],
                quote="Built a FastAPI service", reasoning=""), True),
    (Assessment(requirement_id="R1", verdict="strong", evidence_ids=["cv:exp:1"],
                quote="Deployed on Kubernetes", reasoning=""), False),          # invented quote
    (Assessment(requirement_id="R1", verdict="partial", evidence_ids=["cv:exp:99"],
                quote="Built a FastAPI service", reasoning=""), False),         # unknown id
    (Assessment(requirement_id="R1", verdict="gap", evidence_ids=[], quote="", reasoning=""), True),
])
def test_citation_check(a, ok):
    assert check_citation(a, [CHUNK])[0] is ok


def test_assess_downgrades_unsupported_claims(monkeypatch):
    reqs = [Requirement(id="R1", text="FastAPI services", priority="must"),
            Requirement(id="R2", text="Kubernetes", priority="nice")]

    def fake_parse(*, system, user, schema, effort="medium"):
        assert schema is AssessmentList
        return AssessmentList(assessments=[
            Assessment(requirement_id="R1", verdict="strong", evidence_ids=["resume:experience:4"],
                       quote="Built a FastAPI service", reasoning="Direct match."),
            Assessment(requirement_id="R2", verdict="strong", evidence_ids=["resume:experience:4"],
                       quote="ran Kubernetes clusters", reasoning="Hallucinated."),
        ])

    monkeypatch.setattr(fit_gap.llm, "parse", fake_parse)
    report = assess("job text", BM25Retriever(ingest([RESUME])), requirements=reqs)
    r1, r2 = report.assessments
    assert (r1.verdict, r1.citation_ok) == ("strong", True)
    assert (r2.verdict, r2.citation_ok) == ("gap", False)
    assert report.score == pytest.approx(66.7)


def test_pdf_bullet_glyphs_and_unindented_wraps():
    text = ("Work Experience\nAI Engineer — Acme May 2026 – Present\n"
            "\x7f Exported the model to ONNX and optimized inference to under 50ms on the\n"
            "camera with no cloud dependency.\n\x7f Validated accuracy of 95%+.")
    bodies = [c.text for c in chunk_document(text, "cv")]
    assert bodies == [
        "AI Engineer — Acme May 2026 – Present",
        "AI Engineer — Acme May 2026 – Present | Exported the model to ONNX and optimized "
        "inference to under 50ms on the camera with no cloud dependency.",
        "AI Engineer — Acme May 2026 – Present | Validated accuracy of 95%+.",
    ]
