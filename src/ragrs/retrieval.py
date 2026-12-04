"""Staged hybrid retrieval: candidate generation → fusion → rerank.

Retrieval quality is decided stage by stage, and each stage is independently
measurable and gateable:

1. **Candidates** — BM25 always (offline, deterministic); dense embeddings
   optionally fused via RRF. Both channels return a pool of ``k * pool_factor``
   candidates, not just k: fusion and reranking need room to work.
2. **Fusion** — reciprocal-rank fusion merges the channels.
3. **Rerank** — an optional scoring pass over the fused pool. Offline/CI uses
   a deterministic lexical-overlap reranker (no network); production swaps in
   a cross-encoder via the ``Reranker`` protocol.

The offline rerank stand-in follows the same rule as the TF-IDF dense stand-in:
the code path is exercised and gated in CI with zero network, and the real
model is a drop-in swap.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from . import settings
from .chunking import Chunk

_TOKEN = re.compile(r"\d+(?:\.\d+)+|[a-zA-Z0-9]+")  # dotted numbers stay whole ("2.1.3" ≠ [2,1,3])
_STOP = {
    "the", "a", "an", "of", "to", "for", "and", "or", "in", "on", "is", "are",
    "be", "by", "with", "as", "at", "that", "this", "it", "from", "any", "all",
}


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _TOKEN.findall(text)]


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords — what rerankers and sweeps compare on."""
    return [t for t in tokenize(text) if t not in _STOP]


class Embedder(Protocol):
    """Minimal embedding interface — implement against any provider."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    """Score (query, chunk) pairs; higher = more relevant."""

    def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...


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


class LexicalOverlapReranker:
    """Deterministic offline reranker: weighted content-token overlap.

    The CI-safe stand-in for a cross-encoder. Scores Jaccard-style overlap
    between query content tokens and the chunk's heading-path + body, with a
    bonus when rare query terms (below-median document frequency) hit. It is
    deliberately unsophisticated — its job is to exercise and gate the rerank
    stage deterministically, and to be a measurable baseline the real
    cross-encoder must beat.
    """

    def __init__(self, chunks: list[Chunk]):
        # document frequency of each content token, for rarity weighting
        self._df: dict[str, int] = {}
        self._texts: list[tuple[set[str], set[str]]] = []
        for c in chunks:
            head = {t for t in content_tokens(" ".join(c.heading_path))}
            body = {t for t in content_tokens(c.text)}
            self._texts.append((head, body))
            for t in head | body:
                self._df[t] = self._df.get(t, 0) + 1

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        q_terms = content_tokens(query)
        out: list[float] = []
        for c in chunks:
            head, body = self._texts[c.index]
            score = 0.0
            for t in q_terms:
                weight = 1.0 / (1 + math.log(1 + self._df.get(t, 0)))
                if t in head:
                    score += 1.5 * weight
                elif t in body:
                    score += weight
            out.append(score)
        return out


@dataclass
class StageTrace:
    """What each retrieval stage did — the data behind 'which stage helped?'."""

    candidates_sparse: int = 0
    candidates_dense: int = 0
    fused: int = 0
    reranked: bool = False
    rerank_moved: int = 0  # positions changed by the rerank stage


class TfidfEmbedder:
    """Offline dense stand-in: L2-normalized TF-IDF vectors over the fitted vocabulary.

    Lets the hybrid (sparse + dense → RRF) path run and be measured with zero network —
    in CI and in tests. `fit` is called by HybridRetriever with the index texts before
    the first embed. Swap in OpenAICompatEmbedder for real embeddings; same interface.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: list[float] = []

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        vocab = sorted(df)
        n_docs = len(texts) or 1
        self._vocab = {word: i for i, word in enumerate(vocab)}
        self._idf = [math.log((1 + n_docs) / (1 + df[word])) + 1.0 for word in vocab]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._vocab:
            raise ValueError("TfidfEmbedder used before fit()")
        out = []
        for text in texts:
            vec = [0.0] * len(self._vocab)
            for word, count in Counter(tokenize(text)).items():
                idx = self._vocab.get(word)
                if idx is not None:
                    vec[idx] = count * self._idf[idx]
            out.append(vec)
        return out


def _rrf(rank_lists: list[list[int]], k_const: int | None = None) -> dict[int, float]:
    """Reciprocal-rank fusion over position-ranked index lists."""
    k = k_const if k_const is not None else settings.RRF_K
    scores: dict[int, float] = {}
    for ranking in rank_lists:
        for pos, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return scores


class HybridRetriever:
    """Staged retriever: BM25 (+ optional dense) → RRF → optional rerank."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        pool_factor: int | None = None,
    ):
        self.chunks = chunks
        self._by_text = [self._index_text(c) for c in chunks]
        self._bm25 = BM25Okapi([tokenize(t) for t in self._by_text]) if chunks else None
        self._embedder = embedder
        self._dense: list[list[float]] | None = None
        if embedder is not None and chunks:
            fit = getattr(embedder, "fit", None)
            if callable(fit):
                fit([c.text for c in chunks])
            self._dense = embedder.embed([c.text for c in chunks])
        self._reranker = reranker
        self._pool_factor = pool_factor if pool_factor is not None else settings.CANDIDATE_MULTIPLIER
        self._pool_min = settings.CANDIDATE_MIN
        self.last_trace = StageTrace()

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
        """Return top-k chunks with fused/reranked relevance scores (descending)."""
        if not self._bm25:
            return []
        pool = max(k * self._pool_factor, self._pool_min)

        # Stage 1: candidate generation on both channels.
        bm25_scores = self._bm25.get_scores(tokenize(query))
        sparse_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        sparse_top = sparse_order[:pool]
        dense_top = self._dense_top(query, pool)
        self.last_trace = StageTrace(candidates_sparse=len(sparse_top), candidates_dense=len(dense_top))

        # Stage 2: fusion (or plain sparse order when dense is absent).
        if dense_top:
            fused = _rrf([sparse_top, dense_top])
            ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
            fused_pool = [i for i, _ in ordered]
            fused_scores = dict(ordered)
        else:
            fused_pool = [i for i in sparse_order if bm25_scores[i] > 0]
            fused_scores = {i: bm25_scores[i] for i in fused_pool}
        self.last_trace.fused = len(fused_pool)

        # Stage 3: rerank the fused pool, then cut to k.
        if self._reranker and fused_pool:
            rerank_pool = fused_pool[: max(k * 2, 10)]  # rerank the head, keep it cheap
            scores = self._reranker.score(query, [self.chunks[i] for i in rerank_pool])
            before = {i: pos for pos, i in enumerate(fused_pool)}
            reranked = sorted(range(len(rerank_pool)), key=lambda pos: scores[pos], reverse=True)
            new_order = [rerank_pool[pos] for pos in reranked]
            self.last_trace.reranked = True
            self.last_trace.rerank_moved = sum(
                1 for pos, idx in enumerate(new_order) if before.get(idx, pos) != pos
            )
            ordered = [(i, scores[pos]) for pos, i in enumerate(new_order)]
        else:
            ordered = [(i, fused_scores[i]) for i in fused_pool]
        return [(self.chunks[i], score) for i, score in ordered[:k]]
