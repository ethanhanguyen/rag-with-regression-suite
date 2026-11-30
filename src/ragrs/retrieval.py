"""Hybrid retrieval: BM25 (always available) + optional dense embeddings, fused with RRF.

Sparse-first by design: CI runs with zero network. Dense retrieval is a plug-in
upgrade via any OpenAI-compatible /embeddings endpoint (Ollama, vLLM, ...).
"""

from __future__ import annotations

import math
import re
from typing import Protocol

from rank_bm25 import BM25Okapi

from .chunking import Chunk

_TOKEN = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _TOKEN.findall(text)]


class Embedder(Protocol):
    """Minimal embedding interface — implement against any provider."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatEmbedder:
    """Embeddings via any OpenAI-compatible /embeddings endpoint (Ollama, vLLM, ...)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 60.0):
        self._url = base_url.rstrip("/") + "/embeddings"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx  # imported lazily so offline/CI mode never needs it

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        resp = httpx.post(
            self._url,
            json={"model": self._model, "input": texts},
            headers=headers,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]


def _rrf(rank_lists: list[list[int]], k_const: int = 60) -> dict[int, float]:
    """Reciprocal-rank fusion over position-ranked index lists."""
    scores: dict[int, float] = {}
    for ranking in rank_lists:
        for pos, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_const + pos + 1)
    return scores


class HybridRetriever:
    """Retrieve chunks by BM25, optionally fused with dense similarity."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self._by_text = [self._index_text(c) for c in chunks]
        self._bm25 = BM25Okapi([tokenize(t) for t in self._by_text]) if chunks else None
        self._embedder = embedder
        self._dense: list[list[float]] | None = None
        if embedder is not None and chunks:
            self._dense = embedder.embed([c.text for c in chunks])

    @staticmethod
    def _index_text(chunk: Chunk) -> str:
        head = " ".join(chunk.heading_path)
        return f"{head}\n{chunk.text}" if head else chunk.text

    def _dense_top(self, query: str, k: int) -> list[int]:
        if not self._dense:
            return []
        qv = self._embedder.embed([query])[0]  # type: ignore[union-attr]
        sims = []
        for idx, dv in enumerate(self._dense):
            dot = sum(a * b for a, b in zip(qv, dv, strict=False))
            nq = math.sqrt(sum(a * a for a in qv)) or 1.0
            nd = math.sqrt(sum(b * b for b in dv)) or 1.0
            sims.append((dot / (nq * nd), idx))
        sims.sort(reverse=True)
        return [idx for _, idx in sims[:k]]

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return top-k chunks with fused relevance scores (descending)."""
        if not self._bm25:
            return []
        bm25_scores = self._bm25.get_scores(tokenize(query))
        sparse_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        sparse_top = sparse_order[: max(k * 3, 10)]
        dense_top = self._dense_top(query, max(k * 3, 10))
        if dense_top:
            fused = _rrf([sparse_top, dense_top])
            ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        else:
            ordered = [(i, bm25_scores[i]) for i in sparse_order if bm25_scores[i] > 0]
        return [(self.chunks[i], score) for i, score in ordered[:k]]
