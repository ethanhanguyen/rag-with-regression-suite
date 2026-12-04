"""Retrieval metrics: deterministic, offline, no network."""

from __future__ import annotations

import math


def hit_rate_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of cases with at least one relevant chunk in the top-k (per case: 0 or 1)."""
    if not retrieved_ids:
        return 0.0
    return float(any(rid in relevant_ids for rid in retrieved_ids[:k]))


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant chunks retrieved in the top-k (per case)."""
    if not relevant_ids:
        return 0.0
    found = set(retrieved_ids[:k]) & relevant_ids
    return len(found) / len(relevant_ids)


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Mean reciprocal rank over one case (caller averages across cases)."""
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """nDCG@k with binary gains — rewards ranking the right chunks *high*.

    With several chunks matching a section (breadcrumb substring match can hit
    siblings), hit@k treats 1 relevant chunk anywhere as a pass and MRR stops
    at the first one; nDCG is the metric that notices the difference between a
    relevant chunk at rank 1 and one buried at rank 5.
    """
    if not relevant_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, rid in enumerate(retrieved_ids[:k], start=1)
        if rid in relevant_ids
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_ids), k) + 1))
    return dcg / ideal if ideal else 0.0
