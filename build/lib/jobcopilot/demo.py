"""Precomputed outputs for the free public demo.

The deployed app serves these when a visitor has no API key, so the demo costs
nothing to run. They cover only the fictional sample candidate
(data/sample/resume.md) against the job posts bundled in the repo, and are
regenerated with scripts/build_demo_cache.py. Each file records hashes of the
resume and job text it was built from; if either changes, the file is ignored
until it is rebuilt, so the app never shows a report for a different post.

Never build this cache from a real resume: the files are committed and public.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .drafts import Draft
from .fit_gap import CheckedAssessment, FitReport, Requirement
from .grounding import SentenceCheck
from .ingest import Chunk
from .interview import Question

# Callers pass the repo's data/demo explicitly (the package may be installed
# outside the repo). This default only helps when running from a checkout.
DEMO_DIR = Path(os.environ.get("JOBCOPILOT_DEMO_DIR", "data/demo"))
FORMAT_VERSION = 1


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------- serialization ----------

def _chunk(d: dict) -> Chunk:
    return Chunk(**d)


def _sentence(d: dict) -> SentenceCheck:
    return SentenceCheck(d["text"], [_chunk(c) for c in d["cited"]], d["ok"], d.get("problems", []))


def fit_to_dict(r: FitReport) -> dict:
    return {"assessments": [
        {**asdict(a), "requirement": a.requirement.model_dump()} for a in r.assessments
    ]}


def fit_from_dict(d: dict) -> FitReport:
    return FitReport([
        CheckedAssessment(Requirement(**a["requirement"]), a["verdict"], [_chunk(c) for c in a["evidence"]],
                          a["quote"], a["reasoning"], a["citation_ok"], a.get("notes", []))
        for a in d["assessments"]
    ])


def draft_to_dict(dr: Draft) -> dict:
    return {
        "summary": [asdict(c) for c in dr.summary],
        "bullets": [{"original_id": i, "sentence": asdict(c)} for i, c in dr.bullets],
        "cover_letter": [asdict(c) for c in dr.cover_letter],
        "honest_gaps": dr.honest_gaps,
    }


def draft_from_dict(d: dict) -> Draft:
    return Draft([_sentence(c) for c in d["summary"]],
                 [(b["original_id"], _sentence(b["sentence"])) for b in d["bullets"]],
                 [_sentence(c) for c in d["cover_letter"]], d["honest_gaps"])


def questions_to_list(qs: list[Question]) -> list[dict]:
    return [q.model_dump() for q in qs]


def questions_from_list(items: list[dict]) -> list[Question]:
    return [Question(**q) for q in items]


# ---------- files ----------

def path_for(job_path: Path, demo_dir: Path | None = None) -> Path:
    return (demo_dir or DEMO_DIR) / f"{job_path.parent.name}__{job_path.stem}.json"


def save(job_path: Path, *, resume_text: str, job_text: str, model: str, retriever: str,
         fit: FitReport, draft: Draft, questions: list[Question], candidate_name: str,
         demo_dir: Path | None = None) -> Path:
    out = path_for(job_path, demo_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "job_file": f"{job_path.parent.name}/{job_path.name}",
        "job_sha": text_hash(job_text),
        "resume_sha": text_hash(resume_text),
        "model": model,
        "retriever": retriever,
        "candidate_name": candidate_name,
        "fit": fit_to_dict(fit),
        "draft": draft_to_dict(draft),
        "questions": questions_to_list(questions),
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


class CachedOutputs:
    def __init__(self, raw: dict):
        self.raw = raw
        self.model: str = raw["model"]
        self.retriever: str = raw["retriever"]
        self.candidate_name: str = raw.get("candidate_name", "the candidate")

    def fit(self) -> FitReport:
        return fit_from_dict(self.raw["fit"])

    def draft(self) -> Draft:
        return draft_from_dict(self.raw["draft"])

    def questions(self) -> list[Question]:
        return questions_from_list(self.raw["questions"])


def load(job_path: Path, job_text: str, resume_text: str, demo_dir: Path | None = None) -> CachedOutputs | None:
    """Cached outputs for this job and resume, or None if missing or built from different text."""
    p = path_for(job_path, demo_dir)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if raw.get("format") != FORMAT_VERSION:
        return None
    if raw.get("job_sha") != text_hash(job_text) or raw.get("resume_sha") != text_hash(resume_text):
        return None
    return CachedOutputs(raw)
