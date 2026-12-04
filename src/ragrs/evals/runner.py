"""Eval runner with a baseline regression gate.

Usage:
    ragrs eval                     # compare current metrics to the stored baseline
    ragrs eval --update-baseline   # persist current metrics as the new floor
    ragrs eval --hybrid --json     # offline dense stand-in (TF-IDF) + full per-case output

Exit codes: 0 = pass, 2 = regression, missing baseline, or corpus drift.
The gate fails closed: no baseline, a changed corpus fingerprint, or a degraded
metric all fail the build instead of failing users.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..chunking import chunk_corpus
from ..generation import ANSWER_SYSTEM, format_context, format_prompt
from ..llm import LLM, embedder_from_env, judge_from_env, llm_from_env
from ..retrieval import Embedder, HybridRetriever, LexicalOverlapReranker, TfidfEmbedder
from ..settings import ABSENT_K, BASELINE_PATH, DEFAULT_CORPUS, EVAL_K, RERANK, TOLERANCE
from ..verification import verify_citations
from .golden import load_golden
from .judge import judge_faithfulness
from .metrics import hit_rate_at_k, mrr, ndcg_at_k, recall_at_k

logger = logging.getLogger(__name__)

_BASELINE_METRICS = ("hit_at_k", "mrr", "recall_at_k", "ndcg_at_k", "fpr", "grounding_rate")
_HIGHER_IS_BETTER = ("hit_at_k", "mrr", "recall_at_k", "ndcg_at_k", "grounding_rate", "faithfulness", "abstention", "judge_agreement")
_LOWER_IS_BETTER = ("fpr",)


def load_corpus(corpus_dir: Path | str) -> dict[str, str]:
    corpus_dir = Path(corpus_dir)
    docs: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.md")):
        docs[path.stem] = path.read_text()
    if not docs:
        raise SystemExit(f"no markdown documents found in {corpus_dir}")
    logger.debug("loaded %d documents from %s", len(docs), corpus_dir)
    return docs


def config_label(embedder: Embedder | None, rerank: str = "off") -> str:
    label = "bm25" if embedder is None else ("hybrid-tfidf" if isinstance(embedder, TfidfEmbedder) else "hybrid")
    if rerank != "off":
        label += f"-rerank-{rerank}"
    return label


def run_eval(
    corpus_dir: Path | str,
    k: int | None = None,
    embedder: Embedder | None = None,
    golden_path: str | Path | None = None,
    llm: LLM | None = None,
    rerank: str | None = None,
) -> dict:
    """Run the golden set against the corpus; returns the metrics dict."""
    k = k if k is not None else EVAL_K
    rerank_mode = rerank if rerank is not None else RERANK
    docs = load_corpus(corpus_dir)
    chunks, fingerprint = chunk_corpus(docs)
    reranker = LexicalOverlapReranker(chunks) if rerank_mode == "lexical" else None
    retriever = HybridRetriever(chunks, embedder=embedder, reranker=reranker)
    cases = load_golden(golden_path)
    judge, judge_kind = judge_from_env(llm)
    logger.info(
        "eval start: config=%s k=%d cases=%d chunks=%d rerank=%s judge=%s",
        config_label(embedder, rerank_mode), k, len(cases), len(chunks), rerank_mode, judge_kind,
    )

    hits: list[float] = []
    recips: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    fps: list[float] = []
    faiths: list[float] = []
    abstains: list[float] = []
    groundings: list[float] = []
    agreements: list[float] = []
    per_case: list[dict] = []

    for case in cases:
        relevant = case.relevant_ids(chunks)
        retrieved = retriever.retrieve(case.question, k=k)
        ids = [c.id for c, _ in retrieved]
        retrieved_docs = [c.doc_id for c, _ in retrieved]
        entry: dict = {"question": case.question, "expect": case.expect, "retrieved_docs": retrieved_docs}

        if case.expect == "absent":
            # Distractor guard at ABSENT_K depth: with few docs, top-k spans every
            # doc; the guard asserts the lure doc does not *lead* the ranking.
            guard_docs = [c.doc_id for c, _ in retriever.retrieve(case.question, k=ABSENT_K)]
            fp = 1.0 if case.doc in guard_docs else 0.0
            fps.append(fp)
            entry["false_positive"] = fp
        elif case.expect == "no_answer":
            logger.debug("no-answer case (retrieval skipped): %r", case.question)
        else:
            h = hit_rate_at_k(ids, relevant, k)
            r = mrr(ids, relevant)
            rc = recall_at_k(ids, relevant, k)
            nd = ndcg_at_k(ids, relevant, k)
            hits.append(h)
            recips.append(r)
            recalls.append(rc)
            ndcgs.append(nd)
            entry.update(hit=h, mrr=r, recall=rc, ndcg=nd)

        if llm is not None:
            context = format_context(retrieved)
            answer = llm.complete(ANSWER_SYSTEM, format_prompt(case.question, context))
            entry["answer"] = answer
            report = verify_citations(answer, [c.text for c, _ in retrieved])
            entry["verification"] = report.summary()
            grounded = 1.0 if report.clean else 0.0
            groundings.append(grounded)
            entry["grounded"] = grounded
            if case.expect == "no_answer":
                abstained = answer.strip().upper().startswith("NOT IN CONTEXT")
                abstains.append(1.0 if abstained else 0.0)
                entry["abstained"] = abstained
            elif judge is not None:
                score = judge_faithfulness(judge, case.question, answer, context)
                entry["faithfulness"] = score
                faiths.append(score)
                agreements.append(1.0 if (score >= 0.5) == bool(grounded) else 0.0)

        per_case.append(entry)

    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    result: dict = {
        "config": config_label(embedder, rerank_mode),
        "corpus_fingerprint": fingerprint,
        "k": k,
        "cases": len(cases),
        "chunks": len(chunks),
        "retrieval_cases": len(hits),
        "hit_at_k": _mean(hits),
        "mrr": _mean(recips),
        "recall_at_k": _mean(recalls),
        "ndcg_at_k": _mean(ndcgs),
        "fpr": _mean(fps),
        "judge": judge_kind,
        "per_case": per_case,
    }
    if rerank_mode != "off":
        result["rerank"] = {
            "mode": rerank_mode,
            "applied": retriever.last_trace.reranked,
            "avg_positions_moved": round(retriever.last_trace.rerank_moved / max(len(cases), 1), 2),
        }
    if faiths:
        result["faithfulness"] = _mean(faiths)
    if abstains:
        result["abstention"] = _mean(abstains)
    if groundings:
        result["grounding_rate"] = _mean(groundings)
    if agreements:
        result["judge_agreement"] = _mean(agreements)
    logger.info(
        "eval done: hit@k=%s mrr=%s recall@k=%s fpr=%s",
        result["hit_at_k"],
        result["mrr"],
        result["recall_at_k"],
        result["fpr"],
    )
    return result


def _say(msg: str) -> None:
    """Gate commentary goes to stderr; stdout stays pipeable (`--json`)."""
    print(msg, file=sys.stderr)


def gate(result: dict, baseline_path: Path | str | None = None, update: bool = False) -> int:
    """Compare to baseline; returns process exit code. Fails closed."""
    path = Path(baseline_path) if baseline_path is not None else Path(BASELINE_PATH)

    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {metric: result[metric] for metric in _BASELINE_METRICS if metric in result}
        payload["corpus_fingerprint"] = result["corpus_fingerprint"]
        for metric in ("faithfulness", "abstention"):
            if metric in result:
                payload[metric] = result[metric]
        path.write_text(json.dumps(payload, indent=2) + "\n")
        _say(f"baseline updated: {json.dumps(payload)}")
        return 0

    if not path.exists():
        _say(f"ERROR — no baseline at {path}. Run `ragrs eval --update-baseline` to set the floor.")
        return 2

    baseline = json.loads(path.read_text())
    if baseline.get("corpus_fingerprint") != result["corpus_fingerprint"]:
        _say(
            "ERROR — corpus fingerprint changed since baseline "
            f"({baseline.get('corpus_fingerprint')} → {result['corpus_fingerprint']}). "
            "If the corpus change is intentional, re-baseline with --update-baseline."
        )
        return 2

    regressions: list[str] = []
    unenforced: list[str] = []
    compared: list[str] = []
    for metric in _HIGHER_IS_BETTER + _LOWER_IS_BETTER:
        if metric not in result:
            continue
        if metric not in baseline:
            unenforced.append(f"{metric}: not in baseline (re-baseline to enforce)")
            continue
        compared.append(metric)
        current, reference = result[metric], baseline[metric]
        if metric in _LOWER_IS_BETTER:
            if current > reference + TOLERANCE:
                regressions.append(f"{metric}: {current} > baseline {reference} (+{TOLERANCE} tolerance)")
        elif current < reference - TOLERANCE:
            regressions.append(f"{metric}: {current} < baseline {reference} (-{TOLERANCE} tolerance)")

    for note in unenforced:
        logger.warning("gate: %s", note)

    if regressions:
        _say("REGRESSION — eval gate failed:")
        for r in regressions:
            _say(f"  {r}")
        _print_failing_cases(result)
        return 2

    _say("eval gate passed: " + ", ".join(f"{m}={result[m]}" for m in compared))
    return 0


def _print_failing_cases(result: dict) -> None:
    """Actionable red: show exactly which cases degraded and what they retrieved."""
    for case in result.get("per_case", []):
        if case["expect"] == "present" and (case["hit"] == 0.0 or case["mrr"] < 1.0):
            _say(f"  FAIL [present] {case['question']} → {case['retrieved_docs']}")
        elif case["expect"] == "absent" and case.get("false_positive") == 1.0:
            _say(f"  FAIL [absent] {case['question']} → {case['retrieved_docs']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragrs eval", description="run the golden set; gate on baseline")
    parser.add_argument("corpus", nargs="?", default=DEFAULT_CORPUS)
    parser.add_argument("--update-baseline", action="store_true", help="persist current metrics as the new floor")
    parser.add_argument("--json", action="store_true", help="emit full per-case JSON")
    parser.add_argument("--golden", default=None, help="path to a golden Q&A YAML (default: shipped set)")
    parser.add_argument("--baseline", default=None, help="baseline file (default: per-golden — evals/baselines_{stem}.json)")
    parser.add_argument("--hybrid", action="store_true", help="offline hybrid mode: TF-IDF dense stand-in + RRF")
    parser.add_argument("--rerank", default=None, choices=["off", "lexical"], help="rerank stage over the fused pool")
    parser.add_argument("--no-gate", action="store_true", help="measure only — skip baseline comparison (sweeps)")
    parser.add_argument("--k", type=int, default=None, help="top-k for retrieval metrics")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    embedder: Embedder | None = TfidfEmbedder() if args.hybrid else embedder_from_env()
    baseline = args.baseline
    if baseline is None and args.golden:
        # a non-default golden set gets its own baseline file — sweeping or
        # evaluating an alternate corpus must never clobber the shipped floor
        baseline = f"evals/baselines_{Path(args.golden).stem}.json"
    result = run_eval(
        Path(args.corpus),
        k=args.k,
        embedder=embedder,
        golden_path=args.golden,
        llm=llm_from_env(),
        rerank=args.rerank,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({key: value for key, value in result.items() if key != "per_case"}, indent=2))
    if args.no_gate:
        return 0
    return gate(result, baseline_path=baseline, update=args.update_baseline)


if __name__ == "__main__":
    raise SystemExit(main())
