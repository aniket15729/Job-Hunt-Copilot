"""Retrievers share one interface so the eval harness can compare them.

Week 1 ships BM25 as the baseline. Dense (pgvector) and hybrid retrievers plug
in behind the same `Retriever` protocol later, and `evals/retrieval_eval.py`
reports how much each one moves recall@k.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from .ingest import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.+#][a-z0-9]+)*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
    "of", "on", "or", "the", "to", "with", "you", "your", "we", "our", "will", "experience",
    "years", "year", "strong", "ability", "skills", "using", "work", "working",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No chunks to index. Check the document path.")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(f"{c.section} {c.text}") for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [Hit(self.chunks[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]
