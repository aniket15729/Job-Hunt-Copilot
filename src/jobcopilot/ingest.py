"""Load career documents and split them into citable chunks.

Resumes are not prose, so fixed-size token windows split bullets in half and
lose the section a claim came from. Instead we split on section headings, then
on bullets, and keep the section name on every chunk so the model (and the
reader) can see where a cited claim lives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# Headings commonly found on resumes. Matched case-insensitively against a whole line.
KNOWN_HEADINGS = {
    "summary", "professional summary", "profile", "about",
    "skills", "technical skills", "core skills",
    "experience", "work experience", "professional experience", "employment",
    "projects", "selected projects", "personal projects",
    "education", "certifications", "awards", "publications", "achievements",
}

# PDF extractors turn bullet glyphs into odd characters (\x7f, private-use \uf0b7, ...).
BULLET_RE = re.compile(r"^\s*(?:[-*•●▪◦►✓\x7f\uf0a7\uf0b7\uf076]|\d+[.)])\s+")
JOIN_ENDINGS = (",", "(", "&", "-", "/", ";")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    text: str


def load_text(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def _heading(line: str) -> str | None:
    stripped = line.strip().lstrip("#").strip().rstrip(":").strip()
    if not stripped:
        return None
    if stripped.lower() in KNOWN_HEADINGS:
        return stripped.lower()
    if line.lstrip().startswith("#"):
        return stripped.lower()
    return None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _continues(prev: str, raw: str) -> bool:
    """Is `raw` a wrapped continuation of the line before it?"""
    nxt = raw.strip()
    return (
        raw[:1].isspace()            # indented under a bullet (markdown)
        or nxt[:1].islower()         # sentence carries on
        or nxt[:1].isdigit()         # e.g. "(CGPA" / "9.60) with ..."
        or prev.rstrip().endswith(JOIN_ENDINGS)
    )


def chunk_document(text: str, source: str) -> list[Chunk]:
    """Split a resume-like document into one chunk per bullet or paragraph.

    Wrapped lines (common in PDF text) are joined back onto the bullet or
    paragraph they belong to. A plain line such as a job title becomes its own
    chunk and is also prefixed onto the bullets beneath it, so "Fine-tuned YOLO
    on 10k frames" still carries "AI Engineer at X".
    """
    section = "header"
    context = ""  # latest plain line in this section, e.g. a role title
    blocks: list[tuple[str, str]] = []  # (section, text)
    current: list[str] = []
    current_is_bullet = False

    def flush() -> None:
        nonlocal current, current_is_bullet, context
        body = " ".join(s.strip() for s in current).strip()
        if body:
            if current_is_bullet:
                blocks.append((section, f"{context} | {body}" if context else body))
            else:
                blocks.append((section, body))
                context = body if len(body) <= 160 else ""
        current, current_is_bullet = [], False

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        heading = _heading(line)
        if heading:
            flush()
            section, context = heading, ""
            continue
        if BULLET_RE.match(line):
            flush()
            current, current_is_bullet = [BULLET_RE.sub("", line)], True
            continue
        if current and _continues(current[-1], raw):
            current.append(line)
            continue
        flush()
        current = [line]

    flush()

    counters: dict[str, int] = {}
    chunks = []
    for sec, body in blocks:
        n = counters.get(sec, 0) + 1
        counters[sec] = n
        chunks.append(Chunk(id=f"{source}:{_slug(sec)}:{n}", source=source, section=sec, text=body))
    return chunks


def ingest(paths: list[str | Path]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in paths:
        p = Path(p)
        chunks.extend(chunk_document(load_text(p), source=p.stem))
    return chunks
