"""Provider-agnostic LLM access: one code path for Ollama, vLLM, OpenAI, or any
OpenAI-compatible gateway — plus a deterministic FakeLLM that keeps tests offline.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol

from . import settings
from .retrieval import Embedder

logger = logging.getLogger(__name__)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatLLM:
    """Chat completions against any OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float | None = None):
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout if timeout is not None else settings.LLM_TIMEOUT

    def complete(self, system: str, user: str) -> str:
        import httpx  # lazily so offline/CI mode never needs it

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        logger.debug("llm request: model=%s url=%s prompt_chars=%d", self._model, self._url, len(user))
        resp = httpx.post(
            self._url,
            json={
                "model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0.0,
            },
            headers=headers,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class FakeLLM:
    """Deterministic offline LLM: echoes the first context passage.

    Exists so tests and CI exercise the full pipeline with zero network.
    """

    def complete(self, system: str, user: str) -> str:
        marker = "CONTEXT:\n"
        context = user.split(marker, 1)[1] if marker in user else ""
        first_passage = context.split("[1]", 1)[1].split("\n[2]")[0] if "[1]" in context else context[:400]
        return f"[1] {first_passage.strip()[: settings.FAKE_LLM_MAX_CHARS]}"


def llm_from_env() -> LLM | None:
    """Build the configured LLM, or None when no endpoint is set (offline mode)."""
    base = os.environ.get("RR_LLM_BASE_URL")
    if not base:
        logger.debug("no RR_LLM_BASE_URL — LLM features disabled (offline mode)")
        return None
    return OpenAICompatLLM(
        base_url=base,
        model=settings.DEFAULT_LLM_MODEL,
        api_key=os.environ.get("RR_LLM_API_KEY"),
    )


def judge_from_env(generator: LLM | None) -> tuple[LLM | None, str]:
    """Build the judge LLM from RR_JUDGE_* — de-biased from the generator.

    A model grading its own output is biased toward agreement. When a separate
    judge endpoint is configured (RR_JUDGE_BASE_URL), use it; otherwise fall
    back to the generator and say so — the eval result records which judge ran,
    and the caveat is data, not a footnote.
    """
    base = os.environ.get("RR_JUDGE_BASE_URL")
    if base:
        return OpenAICompatLLM(
            base_url=base,
            model=os.environ.get("RR_JUDGE_MODEL", settings.DEFAULT_LLM_MODEL),
            api_key=os.environ.get("RR_JUDGE_API_KEY"),
            timeout=settings.LLM_TIMEOUT,
        ), "separate"
    if generator is not None:
        logger.warning("no RR_JUDGE_BASE_URL — judge falls back to the generator (self-judging bias)")
    return generator, "self" if generator is not None else "skipped"


def embedder_from_env() -> Embedder | None:
    """Build the configured embedder, or None (BM25-only mode)."""
    base = os.environ.get("RR_EMBED_BASE_URL")
    if not base:
        logger.debug("no RR_EMBED_BASE_URL — dense retrieval disabled (BM25-only mode)")
        return None
    from .retrieval import OpenAICompatEmbedder

    return OpenAICompatEmbedder(
        base_url=base,
        model=settings.DEFAULT_EMBED_MODEL,
        api_key=os.environ.get("RR_EMBED_API_KEY"),
    )
