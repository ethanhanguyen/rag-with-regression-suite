#!/usr/bin/env python3
"""Chunk-size sweep: measure retrieval quality across chunking configurations.

Runs the golden-set eval once per (CHUNK_MAX_CHARS, CHUNK_OVERLAP_PARAS) cell
via subprocess (settings are read once per process by design), collects the
metrics, and renders a markdown table for docs/experiments/chunk-size-sweep.md.

Usage: uv run python scripts/chunk_sweep.py [--out docs/experiments/chunk-size-sweep.md]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

GRID_MAX_CHARS = [0, 400, 700, 1000, 1500, 2500]
GRID_OVERLAP_PARAS = [0, 1, 2]


def run_cell(corpus: str, golden: str | None, max_chars: int, overlap_paras: int) -> dict:
    env = dict(os.environ)
    env["RR_CHUNK_MAX_CHARS"] = str(max_chars)
    env["RR_CHUNK_OVERLAP_PARAS"] = str(overlap_paras)
    cmd = [sys.executable, "-m", "ragrs.evals.runner", "--json", "--no-gate", corpus]
    if golden:
        cmd.extend(["--golden", golden])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/experiments/chunk-size-sweep.md")
    parser.add_argument("--corpus", default="fixtures_sweep", help="corpus to sweep (default: the sweep corpus)")
    parser.add_argument("--golden", default="src/ragrs/evals/data/golden_sweep.yaml")
    parser.add_argument("--embed-hybrid", action="store_true", help="also run each cell in hybrid-tfidf mode")
    args = parser.parse_args()

    rows: list[dict] = []
    for max_chars in GRID_MAX_CHARS:
        for overlap in GRID_OVERLAP_PARAS:
            if max_chars == 0 and overlap != 0:
                continue  # overlap only applies when splitting is on
            result = run_cell(args.corpus, args.golden, max_chars, overlap)
            result["max_chars"], result["overlap_paras"] = max_chars, overlap
            rows.append(result)
            print(
                f"max={max_chars:>5} overlap={overlap} chunks={result.get('chunks', '?')} "
                f"hit@5={result['hit_at_k']:.3f} mrr={result['mrr']:.3f} ndcg={result['ndcg_at_k']:.3f}",
                file=sys.stderr,
            )

    header = (
        "| max_chars | overlap_paras | chunks | hit@5 | MRR | recall@5 | nDCG@5 | FPR |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['max_chars']} | {r['overlap_paras']} | {r.get('chunks', '—')} "
            f"| {r['hit_at_k']:.3f} | {r['mrr']:.3f} | {r['recall_at_k']:.3f} "
            f"| {r['ndcg_at_k']:.3f} | {r['fpr']:.2f} |\n"
        )
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "a") as f:
        f.writelines(lines)
    print(f"wrote {len(rows)} rows to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
