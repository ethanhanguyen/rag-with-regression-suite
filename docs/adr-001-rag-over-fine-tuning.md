# ADR: RAG over fine-tuning for legal document intelligence

**Status:** accepted · **Context:** Speed AI client engagements, legal/professional
services · **Decided:** 2023, held since

## The decision

For the law-firm document intelligence system, retrieval (RAG) won over fine-tuning
and over prompting alone. This record exists because the interview question "when does
fine-tuning win?" deserves a decision with a client attached, not a blog-post answer.

## The forces

| Force | Weight |
|---|---|
| **Confidentiality** — client data could not leave their premises | decisive |
| **Auditability** — every answer must trace to a source document a lawyer can open | decisive |
| **Knowledge churn** — contracts, case files, and precedent change continuously | high |
| **Budget** — small engagement, no training pipeline to justify | high |
| **Style/extraction uniformity** — the "house voice" of summaries | low |

## Why RAG wins here

- **Confidentiality + auditability point the same way.** Retrieval keeps the corpus
  on-premise and hands the model *citations* — a claim can be traced to a document
  location (`doc_id#article_ii--section_3`, page spans from the PDF parser). Fine-tuning
  bakes knowledge into weights where provenance goes to die: you cannot cite a weight.
- **Churn is a retrieval problem, not a training problem.** A new contract version is a
  file in a directory; the corpus fingerprint changes, the cache invalidates, done.
  Fine-tuning makes every document update a training run.
- **Hallucination control compounds with RAG**: forced abstention ("NOT IN CONTEXT"),
  citation-required generation, and the deterministic claim-to-citation verifier are all
  retrieval-shaped tools. They do not exist for weight-baked knowledge.

## Where the alternatives would win — the honest boundary

- **Fine-tuning wins** when the task is narrow, stable, and style-shaped — a
  classification head over clause categories, a fixed extraction format, latency-critical
  routing where a small fine-tuned model replaces a big prompted one. None of these were
  the product.
- **Prompting alone wins** when the corpus fits in context or the knowledge is general.
  It fails here the moment a client asks "which contract says that?" and the answer
  cannot point at a page.
- **The hybrid nobody mentions**: the *pipeline around* the model (chunker, retriever,
  verifier, eval gate) is itself fine-tuned — by measurement. The chunk-size sweep and
  the dotted-number tokenizer fix are the same discipline applied to the wrapper.

## Consequences

- The quality surface moved from "train the model" to "measure the retrieval" — which
  is why this repo exists.
- Local-model serving (Ollama/vLLM) became part of the architecture, and model routing
  a cost lever.
- The eval gate grew from this decision: if retrieval *is* the product, retrieval
  regression is a build failure.

## What would change the decision

A client with a narrow, stable, high-volume extraction task and no auditability
requirement — that's a fine-tuning project. The decision is domain-shaped, not
fashion-shaped.
