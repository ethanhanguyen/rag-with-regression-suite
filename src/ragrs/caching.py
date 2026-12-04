"""Query cache keyed on normalized query + corpus fingerprint.

Hot queries never re-hit the index; any corpus change invalidates the cache.
Hit/miss counters are exposed so cache behavior is data, not a feeling.
"""

from __future__ import annotations

import logging
import re

from . import settings

logger = logging.getLogger(__name__)


class QueryCache:
    def __init__(self, max_entries: int | None = None):
        self._max = max_entries if max_entries is not None else settings.CACHE_MAX_ENTRIES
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
            logger.debug("cache hit: %r", key[0])
            return self._entries[key]
        self.misses += 1
        logger.debug("cache miss: %r", key[0])
        return None

    def put(self, query: str, corpus_fingerprint: str, result: list) -> None:
        if len(self._entries) >= self._max:
            evicted = next(iter(self._entries))
            self._entries.pop(evicted)
            logger.debug("cache full (%d entries); evicted %r", self._max, evicted[0])
        self._entries[self._key(query, corpus_fingerprint)] = result

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
