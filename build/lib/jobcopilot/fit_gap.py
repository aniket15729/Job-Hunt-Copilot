"""Fit/gap analysis: does this resume back up each requirement of a job post?

Pipeline
1. Extract the job's requirements (LLM, structured output).
2. Retrieve candidate evidence chunks for each requirement (BM25 baseline).
3. Ask the model to judge each requirement, citing chunk ids and an exact quote.
4. Validate every citation in code. A cited id must be one we retrieved for that
   requirement, and the quote must appear verbatim in the cited chunk. Anything
   that fails is downgraded to a gap, so the report never claims a skill the
   resume does not contain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .ingest import Chunk
from .retrieval import Retriever

Verdict = Literal["strong", "partial", "gap"]


class Requirement(BaseModel):
    id: str = Field(description="Short id like R1, R2")
    text: str = Field(description="The requirement, rewritten as one self-contained sentence")
    priority: Literal["must", "nice"]


class RequirementList(BaseModel):
    requirements: list[Requirement]


class Assessment(BaseModel):
    requirement_id: str
    verdict: Verdict
    evidence_ids: list[str] = Field(description="Chunk ids that support the verdict. Empty for a gap.")
    quote: str = Field(description="Exact words copied from one cited chunk. Empty for a gap.")
    reasoning: str = Field(description="One or two sentences")


class AssessmentList(BaseModel):
    assessments: list[Assessment]


@dataclass
class CheckedAssessment:
    requirement: Requirement
    verdict: Verdict
    evidence: list[Chunk]
    quote: str
    reasoning: str
    citation_ok: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class FitReport:
    assessments: list[CheckedAssessment]

    @property
    def score(self) -> float:
        """Weighted match: must-haves count double, partial counts half."""
        value = {"strong": 1.0, "partial": 0.5, "gap": 0.0}
        total = got = 0.0
        for a in self.assessments:
            w = 2.0 if a.requirement.priority == "must" else 1.0
            total += w
            got += w * value[a.verdict]
        return round(100 * got / total, 1) if total else 0.0


EXTRACT_SYSTEM = (
    "You read job posts and list the concrete requirements a candidate is judged on: "
    "skills, tools, experience, education and responsibilities. Split compound lines into "
    "separate requirements. Mark each as 'must' or 'nice' based on the post's wording. "
    "Skip company boilerplate, benefits and equal-opportunity text."
)

JUDGE_SYSTEM = (
    "You assess whether a candidate's own documents support each job requirement. "
    "Use only the evidence chunks given for that requirement. Never infer a skill that the "
    "evidence does not state. 'strong' means the evidence directly shows the requirement; "
    "'partial' means related or weaker experience; 'gap' means no supporting evidence. "
    "For strong or partial, cite chunk ids and copy a short exact quote from one cited chunk."
)


def extract_requirements(job_text: str) -> list[Requirement]:
    return llm.parse(system=EXTRACT_SYSTEM, user=job_text, schema=RequirementList).requirements


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _judge_prompt(reqs: list[Requirement], evidence: dict[str, list[Chunk]]) -> str:
    parts = []
    for r in reqs:
        parts.append(f"<requirement id=\"{r.id}\" priority=\"{r.priority}\">{r.text}</requirement>")
        for c in evidence[r.id]:
            parts.append(f"  <chunk id=\"{c.id}\" section=\"{c.section}\">{c.text}</chunk>")
        if not evidence[r.id]:
            parts.append("  (no evidence retrieved)")
    return "Assess every requirement below.\n\n" + "\n".join(parts)


def check_citation(a: Assessment, retrieved: list[Chunk]) -> tuple[bool, list[str], list[Chunk]]:
    """Return (ok, notes, cited_chunks). Pure function so it is unit-testable."""
    by_id = {c.id: c for c in retrieved}
    notes: list[str] = []
    cited = [by_id[i] for i in a.evidence_ids if i in by_id]
    unknown = [i for i in a.evidence_ids if i not in by_id]
    if unknown:
        notes.append(f"cited ids not in retrieved evidence: {unknown}")
    if a.verdict == "gap":
        return (not unknown, notes, cited)
    if not cited:
        notes.append("no valid citation for a non-gap verdict")
        return (False, notes, cited)
    if not a.quote or not any(_norm(a.quote) in _norm(c.text) for c in cited):
        notes.append("quote not found verbatim in cited chunks")
        return (False, notes, cited)
    return (not unknown, notes, cited)


def assess(job_text: str, retriever: Retriever, k: int = 5,
           requirements: list[Requirement] | None = None) -> FitReport:
    reqs = requirements or extract_requirements(job_text)
    evidence = {r.id: [h.chunk for h in retriever.search(r.text, k=k)] for r in reqs}
    raw = llm.parse(system=JUDGE_SYSTEM, user=_judge_prompt(reqs, evidence), schema=AssessmentList)
    by_req = {a.requirement_id: a for a in raw.assessments}

    out: list[CheckedAssessment] = []
    for r in reqs:
        a = by_req.get(r.id)
        if a is None:
            out.append(CheckedAssessment(r, "gap", [], "", "Model returned no assessment.", False,
                                         ["missing assessment"]))
            continue
        ok, notes, cited = check_citation(a, evidence[r.id])
        verdict: Verdict = a.verdict if ok else "gap"
        if not ok and a.verdict != "gap":
            notes.append(f"downgraded from '{a.verdict}' to 'gap'")
        out.append(CheckedAssessment(r, verdict, cited, a.quote if ok else "", a.reasoning, ok, notes))
    return FitReport(out)


def render_markdown(report: FitReport) -> str:
    icon = {"strong": "✅", "partial": "🟡", "gap": "❌"}
    lines = [f"# Fit report: {report.score}% match", ""]
    for a in report.assessments:
        r = a.requirement
        lines.append(f"## {icon[a.verdict]} {r.text} ({r.priority})")
        lines.append(a.reasoning)
        if a.quote:
            cites = ", ".join(c.id for c in a.evidence)
            lines.append(f"> \"{a.quote}\"  [{cites}]")
        for n in a.notes:
            lines.append(f"_check: {n}_")
        lines.append("")
    return "\n".join(lines)
