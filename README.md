# ragrs — RAG with a Regression Suite

**Retrieval quality is a test, not a vibe.**

[![CI](https://github.com/ethanhanguyen/rag-with-regression-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/ethanhanguyen/rag-with-regression-suite/actions/workflows/ci.yml)

A production-pattern RAG stack — structural chunking, hybrid retrieval, query caching,
provider-agnostic local models — wrapped in a **regression suite that gates CI**: if a
change to chunking, retrieval, or prompting degrades retrieval quality, the build breaks.

Built as the public reference implementation of the architecture used in
[Speed AI](https://speedaitech.com) client deployments (legal document intelligence).

## Why

Most RAG demos answer one question once. Production RAG has a different problem:
**every prompt tweak, chunking change, or model swap silently degrades retrieval** —
and nobody notices until a user does. The fix is the same one that worked for
conventional software: a golden dataset, measured metrics, and a gate that fails
the build on regression.

## Architecture

```mermaid
flowchart LR
    D[Corpus<br/>markdown/text] --> C[Structural chunking<br/>heading-aware, breadcrumb ids]
    C --> I[Hybrid index<br/>BM25 + dense (optional) → RRF fusion]
    Q[Query] --> N[Normalize]
    N --> CA{Query cache<br/>corpus-fingerprint keyed}
    CA -- hit --> A
    CA -- miss --> I
    I --> G[Answer synthesis<br/>cited chunks, provider-agnostic LLM<br/>Ollama / vLLM / OpenAI-compatible]
    G --> A[Answer + citations]
    I --> E[Eval runner<br/>golden set → hit@k, MRR, recall@k, FPR]
    E --> J[LLM-as-judge<br/>faithfulness + abstention<br/>optional, needs an endpoint]
    J --> E
    E --> CI[CI gate<br/>regression / drift / no-baseline → red build]
```

## The regression suite

- **Golden Q&A set** (`src/ragrs/evals/data/golden_qa.yaml`): 33 cases in three flavors —
  `present` (must retrieve the named document/section), `absent` (distractor guard: a
  lookalike document must **not** lead the top-2 ranking), `no_answer` (nothing in the
  corpus answers it — checked by the judge's abstention signal)
- **Retrieval metrics**: `hit@k`, `MRR`, `recall@k`, `FPR` — deterministic, offline, no network
- **LLM-as-judge** (optional, requires `RR_LLM_BASE_URL`): faithfulness scoring of generated
  answers against their cited passages, plus an abstention check on no-answer cases. Caveat
  documented: the judge is the same model that generated the answer (self-judging bias)
- **Fail-closed baseline gate**: `evals/baselines.json` stores last-good metrics *and* the
  corpus fingerprint. A degraded metric, a missing baseline, or a changed corpus all exit
  non-zero — a bad chunking change fails CI, not your users
- **Actionable red**: a failed gate prints exactly which cases degraded and what they
  retrieved instead

```bash
ragrs eval                     # run the suite, compare to baseline
ragrs eval --update-baseline   # commit improved numbers as the new floor (or after intentional corpus change)
ragrs eval --hybrid --json     # offline dense stand-in (TF-IDF), full per-case JSON
```

## Quick start

```bash
uv sync
uv run pytest                 # offline: fake LLM, fixture corpus, no network
uv run ragrs eval             # run the golden set (BM25-only offline mode)

# ask one or more questions — repeats exercise the query cache
uv run ragrs ask "How much notice is required to terminate for convenience?" \
                 "What uptime percentage does the hosting service guarantee?"

# real mode: point at any OpenAI-compatible endpoint (Ollama shown)
export RR_LLM_BASE_URL=http://localhost:11434/v1
export RR_LLM_MODEL=llama3.1
export RR_EMBED_BASE_URL=http://localhost:11434/v1   # optional dense retrieval
uv run ragrs ask "What is the termination notice period?"
```

Logs go to stderr (`--verbose` for debug); answers and eval JSON go to stdout — pipeable.

## Results (fixture corpus, this repo's golden set — 33 cases, 26 retrieval-scored)

| Configuration | Hit@5 | MRR | Recall@5 | FPR | Notes |
|---|---|---|---|---|---|
| BM25 only (offline/CI mode) | **1.00** | **0.83** | **0.99** | 0.00 | measured in CI, deterministic |
| Hybrid (BM25 + TF-IDF stand-in, RRF) | 0.96 | 0.78 | 0.95 | 0.00 | offline stand-in; real embeddings via `RR_EMBED_BASE_URL` |
| Query cache | — | — | — | — | 2nd identical ask = cache hit (measured in CI test) |

The honest finding: on a small structured legal corpus, **plain BM25 beats the TF-IDF
hybrid** — the fusion trades a little precision for a dense signal that adds nothing here.
That's the point of measuring instead of assuming. The stand-in exists so the hybrid code
path is exercised and gated in CI with zero network; swap in real embeddings via env.

## Configuration

Every tunable lives in `src/ragrs/settings.py`, overridable via env (read once per process):

| Variable | Default | Controls |
|---|---|---|
| `RR_TOP_K` / `RR_EVAL_K` | 5 / 5 | chunks fed to generation / eval metric depth |
| `RR_EVAL_TOLERANCE` | 0.02 | gate float-jitter allowance |
| `RR_BASELINE_PATH` | `evals/baselines.json` | gate baseline location |
| `RR_ABSENT_K` | 2 | distractor-guard ranking depth |
| `RR_RRF_K` / `RR_CANDIDATE_MULTIPLIER` / `RR_CANDIDATE_MIN` | 60 / 3 / 10 | fusion + candidate pool |
| `RR_CHUNK_WINDOW` / `RR_CHUNK_OVERLAP` | 900 / 150 | fallback sliding-window chunking |
| `RR_CACHE_MAX_ENTRIES` | 512 | query cache size |
| `RR_LLM_BASE_URL` / `RR_LLM_MODEL` / `RR_LLM_API_KEY` / `RR_LLM_TIMEOUT` | — / llama3.1 / — / 120s | generation + judge endpoint |
| `RR_EMBED_BASE_URL` / `RR_EMBED_MODEL` / `RR_EMBED_API_KEY` / `RR_EMBED_TIMEOUT` | — / nomic-embed-text / — / 60s | dense retrieval endpoint |
| `RR_CORPUS` | `fixtures` | default corpus directory |

## Design decisions

- **Structural chunking over fixed windows** — contracts have hierarchy (articles,
  sections); chunk boundaries follow the document's own structure, and each chunk id
  encodes its breadcrumb (`doc_id#article_ii--section_3`); structureless documents fall
  back to sliding windows *with a logged warning*
- **Sparse-first hybrid** — BM25 works offline (CI runs with zero network); dense
  embeddings are a plug-in upgrade, not a dependency; the offline TF-IDF stand-in keeps
  the fusion path tested anyway
- **Cache keyed on normalized query + corpus fingerprint** — hot queries never re-hit
  the index; any corpus change invalidates cleanly
- **Provider-agnostic by construction** — one code path for Ollama, vLLM, OpenAI,
  or any OpenAI-compatible gateway; `FakeLLM` keeps tests offline
- **Gate fails closed** — no baseline, corpus drift, or a degraded metric all fail the
  build; drift is detected by fingerprint, not by hoping someone notices
- **Nothing silent** — eval runs emit JSON, cache exposes hit/miss counters, fallback
  paths log warnings, and the gate decision is data, not a feeling

## Layout

| Path | Purpose |
|---|---|
| `src/ragrs/settings.py` | every tunable in one place, `RR_*` env overrides |
| `src/ragrs/chunking.py` | heading-aware structural chunking, deterministic ids |
| `src/ragrs/retrieval.py` | BM25 + dense embeddings (real or offline TF-IDF stand-in), RRF fusion |
| `src/ragrs/caching.py` | corpus-fingerprint-keyed query cache with hit-rate stats |
| `src/ragrs/llm.py` | OpenAI-compatible client + offline `FakeLLM` |
| `src/ragrs/generation.py` | cited answer synthesis |
| `src/ragrs/evals/` | golden set, metrics, runner, LLM judge, baseline gate |
| `tests/` | offline tests — no LLM or network in CI, including the CLI path |
| `fixtures/` | synthetic mini-contracts (public, NDA-free) |

## License

MIT
