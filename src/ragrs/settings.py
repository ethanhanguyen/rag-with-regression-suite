"""Central configuration — every tunable in one place, overridable via RR_* env vars.

Read once at import; a CLI process gets a consistent snapshot. Defaults are the
values the repo was tuned and baselined with.
"""

from __future__ import annotations

import os


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"invalid integer for {name}: {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SystemExit(f"invalid number for {name}: {raw!r}") from exc


def _str(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Retrieval
RRF_K = _int("RR_RRF_K", 60)  # standard RRF smoothing constant
CANDIDATE_MULTIPLIER = _int("RR_CANDIDATE_MULTIPLIER", 3)  # per-signal pool = k * this
CANDIDATE_MIN = _int("RR_CANDIDATE_MIN", 10)
TOP_K = _int("RR_TOP_K", 5)  # chunks fed to generation
EVAL_K = _int("RR_EVAL_K", TOP_K)  # k for eval metrics

# Chunking
CHUNK_WINDOW = _int("RR_CHUNK_WINDOW", 900)  # fallback window size (chars)
CHUNK_OVERLAP = _int("RR_CHUNK_OVERLAP", 150)
CHUNK_MAX_CHARS = _int("RR_CHUNK_MAX_CHARS", 0)  # split oversized sections; 0 = off
CHUNK_OVERLAP_PARAS = _int("RR_CHUNK_OVERLAP_PARAS", 0)  # paragraphs of context repeated at split points
SLUG_MAX_WORDS = _int("RR_SLUG_MAX_WORDS", 4)  # words per heading in chunk ids
FINGERPRINT_HEX_CHARS = _int("RR_FINGERPRINT_HEX_CHARS", 12)

# Eval gate
TOLERANCE = _float("RR_EVAL_TOLERANCE", 0.02)  # float jitter allowance, not a real regression
BASELINE_PATH = _str("RR_BASELINE_PATH", "evals/baselines.json")
ABSENT_K = _int("RR_ABSENT_K", 2)  # distractor guard depth: lure doc must not lead the top-N

# Cache
CACHE_MAX_ENTRIES = _int("RR_CACHE_MAX_ENTRIES", 512)

# LLM / embedders
LLM_TIMEOUT = _float("RR_LLM_TIMEOUT", 120.0)
EMBED_TIMEOUT = _float("RR_EMBED_TIMEOUT", 60.0)
DEFAULT_LLM_MODEL = _str("RR_LLM_MODEL", "llama3.1")
DEFAULT_EMBED_MODEL = _str("RR_EMBED_MODEL", "nomic-embed-text")
FAKE_LLM_MAX_CHARS = _int("RR_FAKE_LLM_MAX_CHARS", 400)

# Rerank stage: off | lexical (deterministic stand-in)
RERANK = _str("RR_RERANK", "off")

# CLI defaults
DEFAULT_CORPUS = _str("RR_CORPUS", "fixtures")
