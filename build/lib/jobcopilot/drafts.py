"""Tailored application drafts where every sentence cites the resume.

The model writes a summary, rewritten bullets and a short cover letter for one
job post, returning each sentence with the chunk ids it relies on. Code then
checks each sentence (grounding.check_sentence). Sentences that fail are not
silently dropped: they are returned flagged, so the user can see what the model
tried to claim and fix it by hand or add the missing fact to their documents.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from . import llm
from .grounding import SentenceCheck, check_sentence
from .ingest import Chunk
from .retrieval import Retriever


class CitedSentence(BaseModel):
    text: str
    cites: list[str] = Field(description="Chunk ids that support every fact in this sentence")


class BulletRewrite(BaseModel):
    original_id: str = Field(description="Chunk id of the bullet being rewritten")
    sentence: CitedSentence


class DraftOutput(BaseModel):
    summary: list[CitedSentence] = Field(description="2 to 3 sentence resume summary for this job")
    bullets: list[BulletRewrite] = Field(description="Up to 5 existing bullets reworded toward this job")
    cover_letter: list[CitedSentence] = Field(description="Cover letter body, 6 to 10 sentences")
    honest_gaps: list[str] = Field(description="Requirements the candidate does not meet, to address honestly")


@dataclass
class Draft:
    summary: list[SentenceCheck]
    bullets: list[tuple[str, SentenceCheck]]
    cover_letter: list[SentenceCheck]
    honest_gaps: list[str]

    @property
    def grounding_rate(self) -> float:
        checks = self.summary + [b for _, b in self.bullets] + self.cover_letter
        return round(sum(c.ok for c in checks) / len(checks), 3) if checks else 0.0


SYSTEM = (
    "You tailor a candidate's application to one job post using only facts from the candidate's "
    "own documents, which are given as chunks with ids. Every sentence you write must cite the "
    "chunk ids it relies on. Reword and reorder freely, and use the job's vocabulary where it "
    "truthfully describes the same work, but never add a skill, tool, employer, number or "
    "duration that the cited chunks do not state. Do not round numbers up. Where the job asks for "
    "something the candidate lacks, list it under honest_gaps instead of implying it. Write plainly: "
    "no buzzwords, no claims of passion."
)


def _context(job_text: str, retriever: Retriever, k_per_query: int) -> dict[str, Chunk]:
    """Pull evidence for the whole post plus each of its non-empty lines."""
    queries = [job_text[:2000]] + [ln.strip("-• ").strip() for ln in job_text.splitlines() if len(ln.strip()) > 20]
    found: dict[str, Chunk] = {}
    for q in queries:
        for h in retriever.search(q, k=k_per_query):
            found.setdefault(h.chunk.id, h.chunk)
    return found


def draft(job_text: str, retriever: Retriever, candidate_name: str = "the candidate",
          k_per_query: int = 4) -> Draft:
    chunks = _context(job_text, retriever, k_per_query)
    evidence = "\n".join(f'<chunk id="{c.id}" section="{c.section}">{c.text}</chunk>' for c in chunks.values())
    out = llm.parse(
        system=SYSTEM,
        user=f"<job_post>\n{job_text}\n</job_post>\n\n<candidate name=\"{candidate_name}\">\n{evidence}\n</candidate>",
        schema=DraftOutput,
        effort="high",
    )

    def chk(s: CitedSentence) -> SentenceCheck:
        return check_sentence(s.text, s.cites, chunks)

    bullets = []
    for b in out.bullets:
        c = chk(b.sentence)
        if b.original_id not in b.sentence.cites:
            # A rewrite must at least cite the bullet it rewrites.
            c = check_sentence(b.sentence.text, [b.original_id, *b.sentence.cites], chunks)
        bullets.append((b.original_id, c))
    return Draft([chk(s) for s in out.summary], bullets, [chk(s) for s in out.cover_letter], out.honest_gaps)


def render_markdown(d: Draft) -> str:
    def line(c: SentenceCheck) -> str:
        cites = ", ".join(x.id.split(":", 1)[-1] for x in c.cited)
        flag = "" if c.ok else f"  ⚠️ {'; '.join(c.problems)}"
        return f"{c.text} [{cites}]{flag}"

    out = [f"# Tailored draft (grounding {d.grounding_rate:.0%})", "", "## Summary", ""]
    out += [line(c) for c in d.summary]
    out += ["", "## Bullets", ""] + [f"- {line(c)}" for _, c in d.bullets]
    out += ["", "## Cover letter", ""] + [line(c) for c in d.cover_letter]
    if d.honest_gaps:
        out += ["", "## Gaps to address honestly", ""] + [f"- {g}" for g in d.honest_gaps]
    return "\n".join(out)
