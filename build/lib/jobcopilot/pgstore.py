"""Postgres + pgvector storage for chunks and their embeddings.

  docker compose up -d        # pgvector/pgvector:pg16 on localhost:5432
  export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/jobcopilot

Chunks are upserted by id, so re-ingesting a document updates it in place.
Search uses pgvector's cosine distance operator (<=>) with an HNSW index.
"""

from __future__ import annotations

import os

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .embeddings import Embedder
from .ingest import Chunk
from .retrieval import Hit, embed_text

DEFAULT_URL = "postgresql://postgres:postgres@localhost:5432/jobcopilot"


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id        text PRIMARY KEY,
            source    text NOT NULL,
            section   text NOT NULL,
            text      text NOT NULL,
            embedding vector({dim}) NOT NULL
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                 "ON chunks USING hnsw (embedding vector_cosine_ops)")


class PgVectorRetriever:
    def __init__(self, conn: psycopg.Connection, embedder: Embedder, sources: list[str] | None = None):
        self.conn, self.embedder, self.sources = conn, embedder, sources

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], embedder: Embedder, url: str | None = None) -> "PgVectorRetriever":
        conn = connect(url)
        ensure_schema(conn, embedder.dim)
        upsert(conn, chunks, embedder)
        return cls(conn, embedder, sources=sorted({c.source for c in chunks}))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed_query(query)
        where, params = "", [q]
        if self.sources:
            where, params = "WHERE source = ANY(%s)", [q, self.sources]
        rows = self.conn.execute(
            f"SELECT id, source, section, text, 1 - (embedding <=> %s) AS sim FROM chunks "
            f"{where} ORDER BY embedding <=> %s LIMIT %s",
            [params[0], *params[1:], q, k],
        ).fetchall()
        return [Hit(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in rows]


def upsert(conn: psycopg.Connection, chunks: list[Chunk], embedder: Embedder) -> None:
    vectors = embedder.embed_documents([embed_text(c) for c in chunks])
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (id, source, section, text, embedding) VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET source = EXCLUDED.source, section = EXCLUDED.section, "
            "text = EXCLUDED.text, embedding = EXCLUDED.embedding",
            [(c.id, c.source, c.section, c.text, np.asarray(v)) for c, v in zip(chunks, vectors)],
        )
