"""Query cache keyed on normalized query + corpus fingerprint.

Hot queries never re-hit the index; any corpus change invalidates the cache.
Hit/miss counters are exposed so cache behavior is data, not a feeling.
"""

from __future__ import annotations

import re


class QueryCache:
    def __init__(self, max_entries: int = 512):
        self._max = max_entries
        self._entries: dict[tuple[str, str], list] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def normalize(query: str) -> str:
        return re.sub(r"[^a-z0-9 ]+", " ", query.lower()).strip()

    def _key(self, query: str, corpus_fingerprint: str) -> tuple[str, str]:
        return (self.normalize(query), corpus_fingerprint)

    def get(self, query: str, corpus_fingerprint: str) -> list | None:
        key = self._key(query, corpus_fingerprint)
        if key in self._entries:
            self.hits += 1
            return self._entries[key]
        self.misses += 1
        return None

    def put(self, query: str, corpus_fingerprint: str, result: list) -> None:
        if len(self._entries) >= self._max:
            self._entries.pop(next(iter(self._entries)))  # FIFO eviction
        self._entries[self._key(query, corpus_fingerprint)] = result

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0
