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
    I --> E[Eval runner<br/>golden set → hit@k, MRR, LLM-as-judge]
    E --> CI[CI gate<br/>regression → red build]
```

## The regression suite

- **Golden Q&A set** (`src/ragrs/evals/data/golden_qa.yaml`): question → expected
  document + section, authored against the fixture corpus
- **Retrieval metrics**: `hit@k`, `MRR` — deterministic, offline, no network
- **LLM-as-judge** (optional): faithfulness scoring when a model endpoint is configured
- **Baseline gate**: `evals/baselines.json` stores last-good metrics; the runner exits
  non-zero when metrics drop below baseline minus tolerance — so a bad chunking change
  fails CI, not your users

```bash
ragrs eval                     # run the suite, compare to baseline
ragrs eval --update-baseline   # commit improved numbers as the new floor
```

## Quick start

```bash
uv sync
uv run pytest                 # offline: fake LLM, fixture corpus, no network
uv run ragrs eval             # run the golden set (BM25-only offline mode)

# real mode: point at any OpenAI-compatible endpoint (Ollama shown)
export RR_LLM_BASE_URL=http://localhost:11434/v1
export RR_LLM_MODEL=llama3.1
export RR_EMBED_BASE_URL=http://localhost:11434/v1   # optional dense retrieval
uv run ragrs ask --corpus data/corpus "What is the termination notice period?"
```

## Results (fixture corpus, this repo's golden set)

| Configuration | Hit@5 | MRR | Notes |
|---|---|---|---|
| BM25 only (offline/CI mode) | **1.00** | **0.76** | measured in CI, deterministic, 12 golden cases |
| Hybrid (BM25 + dense, RRF) | _run locally_ | _run locally_ | set `RR_EMBED_BASE_URL` |
| + query cache warm | _run locally_ | — | repeat queries near-instant |

## Design decisions

- **Structural chunking over fixed windows** — contracts have hierarchy (articles,
  sections); chunk boundaries follow the document's own structure, and each chunk id
  encodes its breadcrumb (`doc_id#article_ii--section_3`)
- **Sparse-first hybrid** — BM25 works offline (CI runs with zero network); dense
  embeddings are a plug-in upgrade, not a dependency
- **Cache keyed on normalized query + corpus fingerprint** — hot queries never re-hit
  the index; any corpus change invalidates cleanly
- **Provider-agnostic by construction** — one code path for Ollama, vLLM, OpenAI,
  or any OpenAI-compatible gateway; `FakeLLM` keeps tests offline
- **Nothing silent** — eval runs emit JSON; the gate decision is data, not a feeling

## Layout

| Path | Purpose |
|---|---|
| `src/ragrs/chunking.py` | heading-aware structural chunking, deterministic ids |
| `src/ragrs/retrieval.py` | BM25 + optional dense embeddings, RRF fusion |
| `src/ragrs/caching.py` | corpus-fingerprint-keyed query cache with hit-rate stats |
| `src/ragrs/llm.py` | OpenAI-compatible client + offline `FakeLLM` |
| `src/ragrs/generation.py` | cited answer synthesis |
| `src/ragrs/evals/` | golden set, metrics, runner, baseline gate |
| `tests/` | offline tests — no LLM or network in CI |
| `fixtures/` | synthetic mini-contracts (public, NDA-free) |

## License

MIT
