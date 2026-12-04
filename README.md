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
    D[Corpus<br/>markdown + PDF] --> DM[Document model<br/>blocks: heading / paragraph / table<br/>page spans, cross-page stitching]
    DM --> C[Structural chunking<br/>heading-aware, breadcrumb ids<br/>oversized-section splitting]
    C --> I[Staged retrieval<br/>BM25 + dense → RRF fusion → optional rerank]
    Q[Query] --> N[Normalize]
    N --> CA{Query cache<br/>corpus-fingerprint keyed}
    CA -- hit --> A
    CA -- miss --> I
    I --> G[Answer synthesis<br/>cited chunks, provider-agnostic LLM<br/>Ollama / vLLM / OpenAI-compatible]
    G --> V{Claim-to-citation verifier<br/>deterministic grounding check}
    V --> A[Answer + citations + verification]
    I --> E[Eval runner<br/>golden set → hit@k, MRR, recall@k, nDCG@k, FPR, grounding]
    E --> J[LLM-as-judge<br/>separate endpoint (RR_JUDGE_*)<br/>self-judging bias recorded as data]
    J --> E
    E --> CI[CI gate<br/>regression / drift / no-baseline → red build]
```

## The regression suite

- **Golden Q&A sets**: the shipped legal set (33 cases in three flavors — `present`
  must retrieve the named doc/section, `absent` is a distractor guard: a lookalike
  document must **not** lead the top-2, `no_answer` is checked by the judge's
  abstention signal) plus a 24-case sweep corpus with its own baseline
  (`--golden` selects; baselines are per-golden-set, so experiments never clobber floors)
- **Retrieval metrics**: `hit@k`, `MRR`, `recall@k`, `nDCG@k`, `FPR` — deterministic, offline, no network
- **Grounding metric**: the deterministic claim-to-citation verifier checks every
  number/money/percentage/quoted span in a generated answer against the passages that
  sentence cites — `grounding_rate` is gated like any retrieval metric
- **LLM-as-judge** (optional): faithfulness scoring + abstention check. Judge endpoint
  is configured **separately** (`RR_JUDGE_BASE_URL`) from the generator; falling back
  to self-judging is logged and labeled in the result (`"judge": "self"`), and
  judge-vs-verifier agreement is reported
- **Fail-closed baseline gate**: the baseline stores last-good metrics *and* the corpus
  fingerprint. A degraded metric, a missing baseline, or a changed corpus all exit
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

## Results (fixture corpus, 33-case golden set — 26 retrieval-scored)

| Configuration | Hit@5 | MRR | Recall@5 | nDCG@5 | FPR | Notes |
|---|---|---|---|---|---|---|
| BM25 only (offline/CI mode) | **1.00** | **0.85** | **0.99** | **0.88** | 0.00 | measured in CI, deterministic |
| Hybrid (BM25 + TF-IDF stand-in, RRF) | 0.96 | 0.78 | 0.95 | 0.81 | 0.00 | offline stand-in; real embeddings via `RR_EMBED_BASE_URL` |
| BM25 + lexical rerank stand-in | 0.88 | 0.58 | 0.87 | 0.65 | **0.25** | **measured negative — stage exists, naive scorer must not ship** |
| Query cache | — | — | — | — | — | 2nd identical ask = cache hit (measured in CI test) |

Two honest findings. First: on a small structured legal corpus, **plain BM25 beats the
TF-IDF hybrid** — the fusion trades precision for a dense signal that adds nothing here;
the stand-in exists so the hybrid path is exercised and gated in CI at zero network.
Second: the deterministic lexical **reranker degrades quality** (hit@5 1.00 → 0.88,
FPR 0.00 → 0.25) — the rerank stage is built, measured, and *off by default*. A real
cross-encoder has to beat plain BM25 on this corpus to earn its place. Both findings
are the point: measured, not assumed.

Chunk-size effects are measured separately in
[`docs/experiments/chunk-size-sweep.md`](docs/experiments/chunk-size-sweep.md)
(splitting without overlap costs MRR; one paragraph of overlap restores it; and the
sweep surfaced a one-line tokenizer fix — dotted section numbers — worth more than
every chunking knob combined). The production failure modes this repo guards against
are cataloged in [`docs/failure-catalog.md`](docs/failure-catalog.md). The day-one
dashboard metrics and their incidents live in
[`docs/metrics-day-one.md`](docs/metrics-day-one.md); the RAG-over-fine-tuning decision
record is [`docs/adr-001-rag-over-fine-tuning.md`](docs/adr-001-rag-over-fine-tuning.md).

## Configuration

Every tunable lives in `src/ragrs/settings.py`, overridable via env (read once per process):

| Variable | Default | Controls |
|---|---|---|
| `RR_TOP_K` / `RR_EVAL_K` | 5 / 5 | chunks fed to generation / eval metric depth |
| `RR_EVAL_TOLERANCE` | 0.02 | gate float-jitter allowance |
| `RR_BASELINE_PATH` | `evals/baselines.json` | gate baseline location (per-golden variants: `baselines_{stem}.json`) |
| `RR_ABSENT_K` | 2 | distractor-guard ranking depth |
| `RR_RRF_K` / `RR_CANDIDATE_MULTIPLIER` / `RR_CANDIDATE_MIN` | 60 / 3 / 10 | fusion + candidate pool |
| `RR_RERANK` | off | rerank stage: `off` or `lexical` (deterministic stand-in — measured to hurt; see Results) |
| `RR_CHUNK_WINDOW` / `RR_CHUNK_OVERLAP` | 900 / 150 | fallback sliding-window chunking |
| `RR_CHUNK_MAX_CHARS` / `RR_CHUNK_OVERLAP_PARAS` | 0 / 0 | split oversized sections at paragraph boundaries; context paragraphs repeated at each split |
| `RR_CACHE_MAX_ENTRIES` | 512 | query cache size |
| `RR_LLM_BASE_URL` / `RR_LLM_MODEL` / `RR_LLM_API_KEY` / `RR_LLM_TIMEOUT` | — / llama3.1 / — / 120s | generation endpoint |
| `RR_JUDGE_BASE_URL` / `RR_JUDGE_MODEL` / `RR_JUDGE_API_KEY` | — / RR_LLM_MODEL / — | judge endpoint — set it to de-bias from the generator |
| `RR_EMBED_BASE_URL` / `RR_EMBED_MODEL` / `RR_EMBED_API_KEY` / `RR_EMBED_TIMEOUT` | — / nomic-embed-text / — / 60s | dense retrieval endpoint |
| `RR_CORPUS` | `fixtures` | default corpus directory |

## Design decisions

- **One document model feeds chunking** — markdown and PDF both compile into the same
  block list (headings/paragraphs/tables, page spans), so chunk behavior is
  source-independent; PDF headings come from font-size ranking, page-break-cut
  paragraphs are stitched back together, and tables become first-class chunks
- **Structural chunking over fixed windows** — contracts have hierarchy (articles,
  sections); chunk boundaries follow the document's own structure, and each chunk id
  encodes its breadcrumb (`doc_id#article_ii--section_3`); structureless documents fall
  back to sliding windows *with a logged warning*; oversized sections split at
  paragraph boundaries with measured overlap
- **Staged retrieval, each stage measurable** — candidate generation (BM25 always;
  dense optional), RRF fusion, then an optional rerank pass. The lexical rerank
  stand-in is *measured to hurt* and off by default — stages are gated, not assumed
- **Dotted identifiers are one token** — `2.1.3` is the highest-signal string in a
  legal corpus; shredding it into digits cost hit@5 0.79 (see the sweep doc)
- **Deterministic grounding before LLM judging** — provenance is a set-membership
  check (numbers/quotes must exist in the cited passage), reproducible in CI; the LLM
  judge scores meaning on top, from a separate endpoint, with self-judging labeled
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
| `src/ragrs/document.py` | abstract document model — markdown + PDF parsers → blocks |
| `src/ragrs/chunking.py` | structural chunking over blocks, deterministic ids, section splitting |
| `src/ragrs/retrieval.py` | staged retrieval: BM25 + dense (real or stand-in) → RRF → optional rerank |
| `src/ragrs/caching.py` | corpus-fingerprint-keyed query cache with hit-rate stats |
| `src/ragrs/llm.py` | OpenAI-compatible client + offline `FakeLLM` + separate judge endpoint |
| `src/ragrs/generation.py` | cited answer synthesis |
| `src/ragrs/verification.py` | deterministic claim-to-citation verifier |
| `src/ragrs/evals/` | golden sets, metrics (incl. nDCG), runner, LLM judge, baseline gate |
| `scripts/` | chunk-size sweep + deterministic sweep-corpus generator |
| `tests/` | offline tests — no LLM or network in CI, including the CLI path |
| `fixtures/` | synthetic mini-contracts (public, NDA-free) + a two-page PDF fixture |
| `docs/failure-catalog.md` | where RAG breaks in prod: 9 failure modes, each with detection + guard |
| `docs/experiments/` | measured chunk-size sweeps with reproducible scripts |

## License

MIT
