"""Retrievers share one interface so the eval harness can compare them.

  bm25    keyword baseline: exact skill names, acronyms, tool versions
  dense   embedding similarity (in memory, or Postgres + pgvector)
  hybrid  reciprocal rank fusion of bm25 + dense
  rerank  hybrid candidates re-scored by a cross-encoder

`evals/retrieval_eval.py` reports recall@k and MRR for each, so every change
has a measured before and after.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

if TYPE_CHECKING:
    from .embeddings import Embedder, Reranker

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


class DenseRetriever:
    """Cosine similarity over normalized embeddings, held in memory.

    Fine for one person's documents (tens to hundreds of chunks). PgVectorRetriever
    is the same idea backed by Postgres for when the corpus grows or is shared.
    """

    def __init__(self, chunks: list[Chunk], embedder: "Embedder"):
        if not chunks:
            raise ValueError("No chunks to index. Check the document path.")
        self.chunks = chunks
        self.embedder = embedder
        self._matrix = embedder.embed_documents([embed_text(c) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sims = self._matrix @ self.embedder.embed_query(query)
        top = np.argsort(-sims)[:k]
        return [Hit(self.chunks[i], float(sims[i])) for i in top]


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (rrf_k + rank).

    RRF only uses ranks, so it needs no tuning to combine BM25 scores (unbounded)
    with cosine similarities (-1..1). rrf_k=60 is the value from the original paper.
    """

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return rrf([r.search(query, k=self.depth) for r in self.retrievers], self.rrf_k)[:k]


class RerankRetriever:
    """Take the top `candidates` from a base retriever, re-score with a cross-encoder."""

    def __init__(self, base: Retriever, reranker: "Reranker", candidates: int = 20):
        self.base, self.reranker, self.candidates = base, reranker, candidates

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = self.base.search(query, k=self.candidates)
        if not hits:
            return []
        scores = self.reranker.score(query, [embed_text(h.chunk) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda p: p[1], reverse=True)
        return [Hit(h.chunk, s) for h, s in ranked[:k]]


def rrf(rankings: list[list[Hit]], rrf_k: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + 1.0 / (rrf_k + rank)
            chunks[h.chunk.id] = h.chunk
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [Hit(chunks[cid], scores[cid]) for cid in order]


def embed_text(c: Chunk) -> str:
    return f"{c.section}: {c.text}"


RETRIEVERS = ("bm25", "dense", "hybrid", "rerank", "pgvector", "pg-hybrid")


def build_retriever(name: str, chunks: list[Chunk]) -> Retriever:
    """Factory used by the CLI and evals. Heavy imports stay lazy so BM25-only use
    needs no model download."""
    from .embeddings import default_embedder, default_reranker

    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, default_embedder())
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, default_embedder())])
    if name == "rerank":
        return RerankRetriever(build_retriever("hybrid", chunks), default_reranker())
    if name in ("pgvector", "pg-hybrid"):
        from .pgstore import PgVectorRetriever

        pg = PgVectorRetriever.from_chunks(chunks, default_embedder())
        return pg if name == "pgvector" else HybridRetriever([BM25Retriever(chunks), pg])
    raise ValueError(f"Unknown retriever {name!r}. Choose from {RETRIEVERS}.")
