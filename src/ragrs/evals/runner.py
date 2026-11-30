"""Eval runner with a baseline regression gate.

Usage:
    ragrs eval                     # compare current metrics to the stored baseline
    ragrs eval --update-baseline   # persist current metrics as the new floor

Exit codes: 0 = pass, 2 = regression (metrics below baseline minus tolerance).
The gate is the point: a chunking or retrieval change that degrades quality
fails the build instead of failing users.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..chunking import chunk_corpus
from ..retrieval import Embedder, HybridRetriever
from .golden import load_golden
from .metrics import hit_rate_at_k, mrr

BASELINE_PATH = Path("evals/baselines.json")
TOLERANCE = 0.02  # allow tiny float jitter; real regressions are bigger


def load_corpus(corpus_dir: Path | str) -> dict[str, str]:
    corpus_dir = Path(corpus_dir)
    docs: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.md")):
        docs[path.stem] = path.read_text()
    if not docs:
        raise SystemExit(f"no markdown documents found in {corpus_dir}")
    return docs


def run_eval(
    corpus_dir: Path,
    k: int = 5,
    embedder: Embedder | None = None,
    config: str | None = None,
) -> dict:
    """Run the golden set against the corpus; returns the metrics dict."""

    docs = load_corpus(corpus_dir)
    chunks, fingerprint = chunk_corpus(docs)
    retriever = HybridRetriever(chunks, embedder=embedder)  # type: ignore[arg-type]
    cases = load_golden(config)

    hits: list[float] = []
    recip: list[float] = []
    per_case: list[dict] = []

    for case in cases:
        relevant = case.relevant_ids(chunks)
        retrieved = retriever.retrieve(case.question, k=k)
        ids = [c.id for c, _ in retrieved]
        h = hit_rate_at_k(ids, relevant, k)
        r = mrr(ids, relevant)
        hits.append(h)
        recip.append(r)
        per_case.append(
            {"question": case.question, "hit": h, "mrr": r, "retrieved_docs": [c.doc_id for c, _ in retrieved[:k]]}
        )

    return {
        "config": config or "bm25" if embedder is None else "hybrid",
        "corpus_fingerprint": fingerprint,
        "k": k,
        "cases": len(cases),
        "hit_at_k": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "mrr": round(sum(recip) / len(recip), 4) if recip else 0.0,
        "per_case": per_case,
    }


def gate(result: dict, baseline_path: Path = BASELINE_PATH, update: bool = False) -> int:
    """Compare to baseline; returns process exit code."""
    if update:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps({"hit_at_k": result["hit_at_k"], "mrr": result["mrr"]}, indent=2) + "\n")
        print(f"baseline updated: hit@{result['k']}={result['hit_at_k']}, mrr={result['mrr']}")
        return 0

    if not baseline_path.exists():
        print("no baseline stored — current metrics would become the baseline:")
        print(json.dumps({k: result[k] for k in ("hit_at_k", "mrr")}, indent=2))
        return 0

    baseline = json.loads(baseline_path.read_text())
    regressions = []
    for metric in ("hit_at_k", "mrr"):
        current, floor = result[metric], baseline.get(metric, 0.0)
        if current < floor - TOLERANCE:
            regressions.append(f"{metric}: {current} < baseline {floor} - {TOLERANCE}")

    if regressions:
        print("REGRESSION — eval gate failed:")
        for r in regressions:
            print(f"  {r}")
        return 2

    print(f"eval gate passed: hit@{result['k']}={result['hit_at_k']} (floor {baseline['hit_at_k']}), "
          f"mrr={result['mrr']} (floor {baseline['mrr']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    update = "--update-baseline" in argv
    args = [a for a in argv if not a.startswith("--")]
    corpus = Path(args[0]) if args else Path("fixtures")
    result = run_eval(corpus)
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))
    return gate(result, update=update)
