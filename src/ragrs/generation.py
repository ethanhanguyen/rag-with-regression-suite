"""Cited answer synthesis: retrieve → cache → LLM with numbered context."""

from __future__ import annotations

from .caching import QueryCache
from .llm import LLM, FakeLLM
from .retrieval import HybridRetriever

_SYSTEM = (
    "You answer strictly from the numbered context passages. "
    "Cite the passage numbers you used, like [1]. "
    "If the context does not contain the answer, say exactly: NOT IN CONTEXT."
)

_USER_TEMPLATE = """Question: {question}

CONTEXT:
{context}
"""


def format_context(hits: list) -> str:
    parts = []
    for i, (chunk, _score) in enumerate(hits, start=1):
        parts.append(f"[{i}] ({chunk.doc_id} | {chunk.breadcrumb})\n{chunk.text}")
    return "\n\n".join(parts)


class RAGPipeline:
    """Retrieval + cache + cited generation. Works fully offline with FakeLLM."""

    def __init__(
        self,
        retriever: HybridRetriever,
        corpus_fingerprint: str,
        llm: LLM | None = None,
        cache: QueryCache | None = None,
        top_k: int = 5,
    ):
        self.retriever = retriever
        self.fingerprint = corpus_fingerprint
        self.llm = llm or FakeLLM()
        self.cache = cache or QueryCache()
        self.top_k = top_k

    def retrieve(self, query: str):
        cached = self.cache.get(query, self.fingerprint)
        if cached is not None:
            return cached, True
        hits = self.retriever.retrieve(query, k=self.top_k)
        self.cache.put(query, self.fingerprint, hits)
        return hits, False

    def answer(self, query: str) -> dict:
        hits, cache_hit = self.retrieve(query)
        context = format_context(hits)
        text = self.llm.complete(_SYSTEM, _USER_TEMPLATE.format(question=query, context=context))
        return {
            "query": query,
            "answer": text,
            "citations": [(c.id, c.doc_id, c.breadcrumb) for c, _ in hits],
            "cache_hit": cache_hit,
        }
