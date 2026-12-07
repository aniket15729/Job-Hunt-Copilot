import os
import zlib
from pathlib import Path

import numpy as np
import pytest

from jobcopilot.ingest import Chunk, ingest
from jobcopilot.retrieval import BM25Retriever, DenseRetriever, Hit, HybridRetriever, RerankRetriever, rrf

ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / "data/sample/resume.md"


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims: deterministic and download-free."""
    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            v[zlib.crc32(w.strip(".,:()").encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def _hits(*ids):
    return [Hit(Chunk(i, "s", "x", i), 0.0) for i in ids]


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf([_hits("a", "b", "c"), _hits("b", "c", "a")])
    assert [h.chunk.id for h in fused][0] == "b"  # ranks 2 and 1 beat ranks 1 and 3


def test_rrf_keeps_items_found_by_only_one_retriever():
    fused = rrf([_hits("a"), _hits("z")])
    assert {h.chunk.id for h in fused} == {"a", "z"}


def test_dense_and_hybrid_find_exact_match():
    chunks = ingest([RESUME])
    dense = DenseRetriever(chunks, FakeEmbedder())
    assert dense.search("Built a FastAPI service", k=1)[0].chunk.id == "resume:experience:4"
    hybrid = HybridRetriever([BM25Retriever(chunks), dense])
    assert hybrid.search("FastAPI service PostgreSQL", k=1)[0].chunk.id == "resume:experience:4"


def test_rerank_reorders_candidates():
    class PreferEducation:
        def score(self, query, docs):
            return [1.0 if "education" in d else 0.0 for d in docs]

    chunks = ingest([RESUME])
    r = RerankRetriever(BM25Retriever(chunks), PreferEducation(), candidates=30)
    assert r.search("statistics", k=1)[0].chunk.section == "education"


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs Postgres with pgvector (docker compose up -d)")
def test_pgvector_matches_in_memory_dense():
    from jobcopilot.pgstore import PgVectorRetriever, connect

    # The fake embedder has a different dimension from real runs: start from a clean table.
    connect().execute("DROP TABLE IF EXISTS chunks")
    chunks = ingest([RESUME])
    emb = FakeEmbedder()
    pg = PgVectorRetriever.from_chunks(chunks, emb)
    mem = DenseRetriever(chunks, emb)
    for q in ["FastAPI service", "A/B tests", "Power BI dashboards"]:
        # Compare scores, not ids: hashed bag-of-words vectors produce ties whose order may differ.
        assert [h.score for h in pg.search(q, 3)] == pytest.approx([h.score for h in mem.search(q, 3)], abs=1e-5)
    pg.conn.execute("DROP TABLE chunks")
