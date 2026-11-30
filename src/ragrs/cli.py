"""CLI: ragrs ask / ragrs eval / ragrs ingest --stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import chunk_corpus
from .evals.runner import main as eval_main
from .generation import RAGPipeline
from .llm import embedder_from_env, llm_from_env
from .retrieval import HybridRetriever


def _build(corpus_dir: Path) -> tuple[RAGPipeline, int]:
    docs = {}
    for path in sorted(corpus_dir.glob("*.md")):
        docs[path.stem] = path.read_text()
    if not docs:
        raise SystemExit(f"no markdown documents found in {corpus_dir}")
    chunks, fingerprint = chunk_corpus(docs)
    retriever = HybridRetriever(chunks, embedder=embedder_from_env())  # type: ignore[arg-type]
    return RAGPipeline(retriever, fingerprint, llm=llm_from_env()), len(chunks)


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline, n_chunks = _build(Path(args.corpus))
    result = pipeline.answer(args.question)
    mode = "cache-hit" if result["cache_hit"] else "retrieved"
    print(f"[{mode} | {n_chunks} chunks indexed]")
    print(result["answer"])
    print("\nSources:")
    for doc, crumb in result["citations"]:
        print(f"  - {doc} | {crumb}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    docs = {}
    for path in sorted(Path(args.corpus).glob("*.md")):
        docs[path.stem] = path.read_text()
    chunks, fingerprint = chunk_corpus(docs)
    print(json.dumps({"documents": len(docs), "chunks": len(chunks), "corpus_fingerprint": fingerprint}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="ragrs", description="RAG with a regression suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="answer a question from the corpus")
    p_ask.add_argument("question")
    p_ask.add_argument("--corpus", default="fixtures")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="run the golden set; gate on baseline regression")
    p_eval.add_argument("corpus", nargs="?", default="fixtures")
    p_eval.add_argument("--update-baseline", action="store_true")
    p_eval.set_defaults(func=lambda a: eval_main([a.corpus] + (["--update-baseline"] if a.update_baseline else [])))

    p_stats = sub.add_parser("stats", help="corpus/chunk statistics")
    p_stats.add_argument("--corpus", default="fixtures")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
