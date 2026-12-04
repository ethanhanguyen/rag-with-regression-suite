# Chunk-size sweep — measured, not guessed

**Question #2 in every LLM-engineering interview:** "how would you pick chunk size
and overlap for messy documents?" The honest answer is: you don't pick it by opinion,
you measure it on your own corpus with your own golden set. This is that measurement.

## Setup

- Corpus: `fixtures_sweep/` — 3 generated legal-style agreements, ~500 KB, sections
  ranging from ~800 to ~7,000 chars, each uniquely addressed (`SECTION 2.1.3`).
- Golden set: `evals/data/golden_sweep.yaml` — 24 section-addressed present-cases.
- Retrieval: BM25 only (deterministic, offline). Metrics: hit@5, MRR, nDCG@5.
- `RR_CHUNK_MAX_CHARS` splits oversized sections at paragraph boundaries;
  `RR_CHUNK_OVERLAP_PARAS` repeats that many paragraphs of context at each split.
- Reproduce: `uv run python scripts/gen_sweep_corpus.py && uv run python scripts/chunk_sweep.py`

## Results

| max_chars | overlap_paras | chunks | hit@5 | MRR | recall@5 | nDCG@5 | FPR |
|---|---|---|---|---|---|---|---|
| 0 (off) | 0 | 387 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 400 | 0 | 399 | 1.000 | 0.826 | 1.000 | 0.871 | 0.00 |
| 400 | 1 | 399 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 400 | 2 | 399 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 700 | 0 | 398 | 1.000 | 0.826 | 1.000 | 0.871 | 0.00 |
| 700 | 1 | 398 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 700 | 2 | 398 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 1000 | 0 | 396 | 1.000 | 0.826 | 1.000 | 0.871 | 0.00 |
| 1000 | 1 | 396 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 1000 | 2 | 396 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 1500 | 0 | 393 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 1500 | 1 | 393 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 1500 | 2 | 393 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 2500 | 0 | 387 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 2500 | 1 | 387 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |
| 2500 | 2 | 387 | 1.000 | 0.840 | 1.000 | 0.881 | 0.00 |

## Findings

1. **Splitting without overlap measurably hurts ranking.** Any `max_chars` below
   ~1500 with `overlap_paras=0` drops MRR 0.840 → 0.826 and nDCG 0.881 → 0.871:
   a fact straddling a split lands worse because the boundary part lost its context.
   One paragraph of overlap fully restores it; a second adds nothing.
2. **The structural chunker already lands near the sweet spot.** Chunk count barely
   moves (387 → 399 at max 400): most real sections are under 1,500 chars, which is
   why "just set 512 tokens" folklore needs a corpus-specific check, not faith.
3. **hit@5 saturates and stops being informative.** With uniquely-numbered sections,
   BM25 finds *a* relevant chunk in the top 5 in every configuration. The ranking
   metrics (MRR, nDCG) are the ones that discriminate — which is exactly why the
   golden set is scored on all four, not just hit-rate.
4. **The largest measured win in this file isn't a chunk-size finding at all.** The
   first sweep run scored hit@5 = 0.21 — because the tokenizer shredded legal
   section references: `2.1.3` became tokens `[2, 1, 3]`. Treating dotted numbers as
   single tokens took hit@5 0.21 → 1.00 and lifted the *main* golden set's MRR
   0.833 → 0.853. One line, found by measuring, not by reading a blog post.

## Caveats

- Synthetic corpus: titles are unique by construction, so this isolates chunk-size
  effects but understates the distractor problem real messy corpora have. The
  shipped legal golden set (33 cases, with absent/no_answer flavors) covers that axis.
- BM25-only, offline. Dense + rerank effects are measured separately (see README
  results table); the rerank stand-in *degrades* quality here — measured, and not shipped.
