"""Interview prep grounded in the candidate's own experience.

questions(): likely questions for one job post, each tied to a requirement and
to the resume chunks the candidate should draw on (or flagged as a gap to
prepare for honestly).

grade(): scores a practice answer on STAR structure, specificity and relevance,
and checks it for consistency with the resume, e.g. an answer that claims
"two years of LLM work" when the resume shows six months of computer vision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .grounding import numbers
from .ingest import Chunk
from .retrieval import Retriever


class Question(BaseModel):
    question: str
    kind: Literal["behavioral", "technical", "gap"]
    requirement: str = Field(description="The job requirement this question probes")
    story_ids: list[str] = Field(description="Resume chunk ids the candidate should draw on; empty for a gap")
    tip: str = Field(description="One sentence on what a strong answer covers")


class QuestionSet(BaseModel):
    questions: list[Question]


class Grade(BaseModel):
    situation_task: int = Field(ge=0, le=2, description="0-2: sets up context and the goal")
    action: int = Field(ge=0, le=2, description="0-2: says what the candidate personally did")
    result: int = Field(ge=0, le=2, description="0-2: states an outcome, ideally measured")
    relevance: int = Field(ge=0, le=2, description="0-2: answers the question asked, for this role")
    consistency_issues: list[str] = Field(description="Claims that conflict with or go beyond the resume")
    better_story_ids: list[str] = Field(description="Chunk ids of stories that would answer this better")
    feedback: str = Field(description="2-3 sentences, most important fix first")

    @property
    def score(self) -> int:  # 0-8
        return self.situation_task + self.action + self.result + self.relevance


Q_SYSTEM = (
    "You prepare a candidate for interviews for one job. Write questions an interviewer for this "
    "role would likely ask: behavioral ones tied to the candidate's real projects, technical ones "
    "on the job's core skills, and 'gap' questions on requirements the candidate lacks, so they can "
    "prepare an honest answer. Point each question at the candidate chunk ids they should draw on."
)

G_SYSTEM = (
    "You are an interview coach. Grade the candidate's practice answer with the rubric fields. "
    "Compare every factual claim in the answer with the candidate's documents: list anything that "
    "conflicts with them or goes beyond them (different numbers, durations, tools, or scope) under "
    "consistency_issues. Be direct and specific."
)


def _evidence(chunks: list[Chunk]) -> str:
    return "\n".join(f'<chunk id="{c.id}">{c.text}</chunk>' for c in chunks)


def questions(job_text: str, retriever: Retriever, n: int = 8) -> list[Question]:
    seen: dict[str, Chunk] = {}
    for q in [job_text[:2000]] + [ln for ln in job_text.splitlines() if len(ln.strip()) > 20]:
        for h in retriever.search(q, k=3):
            seen.setdefault(h.chunk.id, h.chunk)
    out = llm.parse(system=Q_SYSTEM, schema=QuestionSet,
                    user=f"Write {n} questions.\n\n<job_post>\n{job_text}\n</job_post>\n\n"
                         f"<candidate>\n{_evidence(list(seen.values()))}\n</candidate>")
    for q in out.questions:  # drop citations to chunks we never showed the model
        q.story_ids = [i for i in q.story_ids if i in seen]
    return out.questions


def grade(question: str, answer: str, retriever: Retriever, documents: list[Chunk] | None = None,
          k: int = 6) -> tuple[Grade, list[str]]:
    """Return the model's grade plus code-detected numeric claims missing from the resume."""
    chunks = [h.chunk for h in retriever.search(f"{question}\n{answer}", k=k)]
    g = llm.parse(system=G_SYSTEM, schema=Grade,
                  user=f"<question>{question}</question>\n<answer>{answer}</answer>\n\n"
                       f"<candidate_documents>\n{_evidence(chunks)}\n</candidate_documents>")
    known = {c.id for c in chunks}
    g.better_story_ids = [i for i in g.better_story_ids if i in known]
    # Cheap code-side cross-check, independent of the model.
    all_numbers = set().union(*(numbers(c.text) for c in (documents or chunks)))
    unbacked = sorted(numbers(answer) - all_numbers)
    return g, [f"number {n} does not appear in your documents" for n in unbacked]
