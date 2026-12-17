"""Local embedding and reranking models (ONNX via fastembed, no GPU or API key).

First use downloads the models from Hugging Face (about 70 MB each) into the
fastembed cache. To load from a local folder instead, set
JOBCOPILOT_EMBED_MODEL_PATH / JOBCOPILOT_RERANK_MODEL_PATH.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Protocol

import numpy as np

EMBED_MODEL = os.environ.get("JOBCOPILOT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("JOBCOPILOT_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# bge models are trained with this prefix on the query side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL, model_path: str | None = None):
        from fastembed import TextEmbedding

        path = model_path or os.environ.get("JOBCOPILOT_EMBED_MODEL_PATH")
        kwargs = {"specific_model_path": path} if path else {}
        self._model = TextEmbedding(model_name, **kwargs)
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.dim = int(self.embed_query("probe").shape[0])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(next(iter(self._model.embed([self._query_prefix + text]))), dtype=np.float32)
        return _normalize(vec[None, :])[0]


class Reranker(Protocol):
    def score(self, query: str, docs: list[str]) -> list[float]: ...


class FastEmbedReranker:
    """Cross-encoder: reads query and chunk together, so it is slower but sharper
    than comparing two independent embeddings. Used only on the top candidates."""

    def __init__(self, model_name: str = RERANK_MODEL, model_path: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        path = model_path or os.environ.get("JOBCOPILOT_RERANK_MODEL_PATH")
        kwargs = {"specific_model_path": path} if path else {}
        self._model = TextCrossEncoder(model_name, **kwargs)

    def score(self, query: str, docs: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, docs)]


@lru_cache(maxsize=1)
def default_embedder() -> FastEmbedEmbedder:
    return FastEmbedEmbedder()


@lru_cache(maxsize=1)
def default_reranker() -> FastEmbedReranker:
    return FastEmbedReranker()


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)
