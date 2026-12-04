# Where RAG breaks in production — the failure catalog

Every entry here is a failure mode this repo has either hit, guarded against, or
deliberately measured. Each has: the symptom a user sees, the root cause, the
detection signal, and the guard this repo ships. This is the honest list behind the
claim "retrieval quality is a test, not a vibe" — and the raw material for the
interview question "where exactly does RAG break?"

## 1. The silent regression (the repo's founding failure)

- **Symptom:** nobody notices anything — retrieval quality quietly dropped after a
  prompt tweak, a chunking change, or a model swap. The first signal is a user
  complaining days later.
- **Root cause:** retrieval quality has no test. Teams treat it as a vibe.
- **Detection:** golden-set metrics (hit@k, MRR, recall, nDCG, FPR) compared to a
  committed baseline in CI; fail-closed gate (no baseline / drifted corpus / degraded
  metric → red build).
- **Guard:** `ragrs eval` in CI; `evals/baselines.json` records the corpus fingerprint
  so drift is detected, not hoped away.

## 2. The lookalike document (distractor false positive)

- **Symptom:** the answer cites the *wrong but similar* document — an NDA from a
  different deal, an SLA with similar clause names. Confident, wrong, cited.
- **Root cause:** lexical overlap between a lure doc and the query beats the true doc.
- **Detection:** `absent` golden cases — a lookalike must **not** lead the top-2
  ranking (`RR_ABSENT_K`); FPR metric, lower-is-better in the gate.
- **Guard:** distractor-guard cases in the golden set; FPR gated.

## 3. The confident hallucination with a citation costume

- **Symptom:** the answer cites `[1]` and states a number that is not in passage 1.
  The citation decorates the lie.
- **Root cause:** generation is autoregressive plausible-continuation, not lookup;
  nothing checks claims against the cited passages.
- **Detection:** the deterministic claim-to-citation verifier — every number, money
  amount, percentage, and quoted span in a sentence must appear in the passage(s)
  that sentence cites; uncited sentences carrying facts are violations too.
- **Guard:** `verification.py`, wired into `RAGPipeline.answer()` and reported as
  `grounding_rate` in the eval gate. An LLM judge scores meaning; this scores provenance.

## 4. The self-judging echo chamber

- **Symptom:** eval shows high faithfulness; users disagree. The judge and the
  generator are the same model — agreement bias.
- **Root cause:** one endpoint grading its own output class.
- **Detection:** the eval result records `judge: self` — the bias is data, not a
  footnote; judge-vs-verifier agreement is reported (`judge_agreement`).
- **Guard:** `RR_JUDGE_BASE_URL` — a separate judge model; the fallback path logs a
  warning and labels itself.

## 5. The section that became a novel (oversized chunks)

- **Symptom:** retrieval returns the right *section* but the answer window is a
  7,000-char blob; the generator drowns and misses the operative clause.
- **Root cause:** structural chunking has no size ceiling; legal sections can balloon.
- **Detection:** chunk-length distribution in `ragrs stats`; the chunk-size sweep
  (`docs/experiments/chunk-size-sweep.md`) measured the quality cost.
- **Guard:** `RR_CHUNK_MAX_CHARS` splits oversized sections at paragraph boundaries;
  `RR_CHUNK_OVERLAP_PARAS` restores the context a split costs (measured: 1 paragraph
  suffices; 0 measurably hurts MRR).

## 6. The shredded citation (identifier tokenization)

- **Symptom:** queries referencing "section 2.1.3" or "exhibit 10.2" retrieve garbage.
- **Root cause:** the tokenizer split dotted identifiers into bare digits —
  `2.1.3` → `[2, 1, 3]` — destroying the single highest-signal token in a legal corpus.
- **Detection:** the first chunk-size sweep scored hit@5 = 0.21; root-caused to
  tokenization, not chunking.
- **Guard:** dotted-number tokenizer (`2.1.3` stays one token). Measured effect:
  sweep hit@5 0.21 → 1.00; main golden MRR 0.833 → 0.853.

## 7. The stale cache (corpus changed, answers didn't)

- **Symptom:** after ingesting a new contract version, old answers still surface.
- **Root cause:** query cache keyed only on the query text.
- **Detection:** cache hit on a question the corpus no longer answers.
- **Guard:** cache keyed on (query, corpus fingerprint); any corpus change
  invalidates cleanly. Fingerprint is chunk-derived, not mtime-derived.

## 8. The page-break amputation (PDF ingestion)

- **Symptom:** a clause that continues on the next page retrieves as a fragment that
  proves the opposite of the full sentence.
- **Root cause:** PDF text extraction cuts at page boundaries mid-sentence.
- **Detection:** chunks whose text ends mid-sentence; the PDF parser records page
  spans so citations can show `pp.4-5`.
- **Guard:** cross-page paragraph stitching in the PDF parser; page-span-aware chunks
  with stable breadcrumbs.

## 9. The fallback nobody knew fired

- **Symptom:** a document with no recognizable structure silently gets sliding-window
  chunks; quality differs from the structured docs and nobody knows why.
- **Root cause:** fallback paths fail quiet.
- **Detection:** a logged warning whenever the window fallback fires — "nothing
  silent" as a rule.
- **Guard:** explicit warning log; `ragrs stats` exposes per-corpus chunk stats.
