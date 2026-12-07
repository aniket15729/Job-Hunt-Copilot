"""Code-side checks that generated text is backed by the candidate's documents.

LLMs most often embellish in two ways on resumes: citing a source that does
not say the thing, and inventing or inflating numbers ("3 years", "99%",
"200 warehouses"). Both are cheap to catch in code, so every generated sentence
goes through these checks before it reaches the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingest import Chunk

NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)*)(\s*(?:%|\+|k\b|ms\b|x\b))?", re.I)


def numbers(text: str) -> set[str]:
    """Normalized numeric facts: '10,000+' -> '10000', '95%' -> '95', '~150' -> '150'."""
    return {m.group(1).replace(",", "") for m in NUMBER_RE.finditer(text)}


@dataclass
class SentenceCheck:
    text: str
    cited: list[Chunk]
    ok: bool
    problems: list[str] = field(default_factory=list)


def check_sentence(text: str, cite_ids: list[str], available: dict[str, Chunk],
                   allowed_extra_numbers: set[str] = frozenset()) -> SentenceCheck:
    problems: list[str] = []
    unknown = [i for i in cite_ids if i not in available]
    cited = [available[i] for i in cite_ids if i in available]
    if unknown:
        problems.append(f"unknown citations {unknown}")
    if not cited:
        problems.append("no valid citation")
    support = set().union(*(numbers(c.text) for c in cited)) if cited else set()
    invented = numbers(text) - support - set(allowed_extra_numbers)
    if invented:
        problems.append(f"numbers not in cited sources: {sorted(invented)}")
    return SentenceCheck(text, cited, not problems, problems)
