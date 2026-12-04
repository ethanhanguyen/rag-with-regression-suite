"""CLI: ragrs ask / ragrs eval / ragrs stats.

Logging goes to stderr (INFO by default, --verbose for DEBUG); data output
answers, eval JSON — goes to stdout, so output stays pipeable.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import settings
from .chunking import chunk_corpus
from .evals.runner import load_corpus
from .evals.runner import main as eval_main
from .generation import RAGPipeline
from .llm import embedder_from_env, llm_from_env
from .retrieval import HybridRetriever, LexicalOverlapReranker
from .settings import DEFAULT_CORPUS

logger = logging.getLogger(__name__)


def _build(corpus_dir: str) -> tuple[RAGPipeline, int]:
    docs = load_corpus(corpus_dir)
    chunks, fingerprint = chunk_corpus(docs)
    reranker = LexicalOverlapReranker(chunks) if settings.RERANK == "lexical" else None
    retriever = HybridRetriever(chunks, embedder=embedder_from_env(), reranker=reranker)
    return RAGPipeline(retriever, fingerprint, llm=llm_from_env()), len(chunks)


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline, n_chunks = _build(args.corpus)
    logger.info("indexed %d chunks from %s", n_chunks, args.corpus)
    for question in args.question:
        result = pipeline.answer(question)
        mode = "cache-hit" if result["cache_hit"] else "retrieved"
        print(f"[{mode} | {n_chunks} chunks indexed]")
        print(result["answer"])
        print("Sources:")
        for _chunk_id, doc, crumb in result["citations"]:
            print(f"  - {doc} | {crumb}")
    cache = pipeline.cache
    print(f"\ncache: {cache.hits} hits / {cache.misses} misses ({cache.hit_rate:.0%})")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    chunks, fingerprint = chunk_corpus(docs)
    print(json.dumps({"documents": len(docs), "chunks": len(chunks), "corpus_fingerprint": fingerprint}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--verbose", action="store_true", help="debug logging on stderr")

    parser = argparse.ArgumentParser(prog="ragrs", description="RAG with a regression suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", parents=[common], help="answer one or more questions from the corpus")
    p_ask.add_argument("question", nargs="+", help="questions; repeats exercise the query cache")
    p_ask.add_argument("--corpus", default=DEFAULT_CORPUS)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", parents=[common], help="run the golden set; gate on baseline regression")
    p_eval.add_argument("corpus", nargs="?", default=DEFAULT_CORPUS)
    p_eval.add_argument("--update-baseline", action="store_true")
    p_eval.add_argument("--json", action="store_true", help="emit full per-case JSON")
    p_eval.add_argument("--golden", default=None, help="path to an alternate golden Q&A YAML")
    p_eval.add_argument("--baseline", default=None, help="baseline file (default: per-golden)")
    p_eval.add_argument("--hybrid", action="store_true", help="offline hybrid: TF-IDF dense stand-in + RRF")
    p_eval.add_argument("--rerank", default=None, choices=["off", "lexical"], help="rerank stage over the fused pool")
    p_eval.add_argument("--k", type=int, default=None)
    p_eval.set_defaults(func=lambda a: eval_main(_eval_argv(a)))

    p_stats = sub.add_parser("stats", parents=[common], help="corpus/chunk statistics")
    p_stats.add_argument("--corpus", default=DEFAULT_CORPUS)
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    return args.func(args)


def _eval_argv(args: argparse.Namespace) -> list[str]:
    argv = [args.corpus]
    if args.update_baseline:
        argv.append("--update-baseline")
    if args.json:
        argv.append("--json")
    if args.golden:
        argv.extend(["--golden", args.golden])
    if args.baseline:
        argv.extend(["--baseline", args.baseline])
    if args.hybrid:
        argv.append("--hybrid")
    if args.rerank:
        argv.extend(["--rerank", args.rerank])
    if args.k is not None:
        argv.extend(["--k", str(args.k)])
    return argv


if __name__ == "__main__":
    sys.exit(main())
