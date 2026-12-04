import json
import os

import pytest

from ragrs.caching import QueryCache
from ragrs.chunking import chunk_corpus
from ragrs.cli import main as cli_main
from ragrs.evals.golden import load_golden
from ragrs.evals.runner import gate, load_corpus, run_eval
from ragrs.generation import RAGPipeline
from ragrs.llm import FakeLLM
from ragrs.retrieval import HybridRetriever, TfidfEmbedder

FIXTURES = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "fixtures"))


def _p(rel: str) -> str:
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", rel))


def _corpus():
    return load_corpus(_p("fixtures"))


# --- chunking ---


def test_chunking_is_structural_and_deterministic():
    docs = _corpus()
    chunks, fp = chunk_corpus(docs)
    # structure detected: heading paths exist and repeat runs are identical
    assert any("ARTICLE" in " ".join(c.heading_path).upper() for c in chunks)
    chunks2, fp2 = chunk_corpus(docs)
    assert fp == fp2
    assert [c.id for c in chunks] == [c.id for c in chunks2]


def test_chunk_ids_encode_breadcrumb():
    docs = _corpus()
    chunks, _ = chunk_corpus(docs)
    msa_termination = [
        c
        for c in chunks
        if c.doc_id == "msa_service" and "Termination for Convenience" in " ".join(c.heading_path)
    ]
    assert len(msa_termination) == 1
    assert "termination" in msa_termination[0].id


# --- retrieval ---


def test_bm25_retrieves_relevant_section():
    docs = _corpus()
    chunks, _ = chunk_corpus(docs)
    retriever = HybridRetriever(chunks)
    hits = retriever.retrieve("How much notice to terminate for convenience?", k=5)
    assert hits
    top_texts = [c.text for c, _ in hits]
    assert any("thirty (30) days" in t for t in top_texts)


def test_rrf_fusion_ranks_dense_signal():
    # fake dense embedder: embeds by keyword signature — deterministic, offline
    class KeywordEmbedder:
        def embed(self, texts):
            vocab = ["termination", "liability", "uptime", "confidential", "credit", "governing"]
            out = []
            for t in texts:
                tl = t.lower()
                out.append([1.0 if v in tl else 0.0 for v in vocab])
            return out

    docs = _corpus()
    chunks, _ = chunk_corpus(docs)
    retriever = HybridRetriever(chunks, embedder=KeywordEmbedder())
    hits = retriever.retrieve("What is the uptime commitment?", k=3)
    assert any("sla_hosting" == c.doc_id for c, _ in hits)


def test_tfidf_embedder_offline_hybrid():
    docs = _corpus()
    chunks, _ = chunk_corpus(docs)
    retriever = HybridRetriever(chunks, embedder=TfidfEmbedder())
    hits = retriever.retrieve("What uptime percentage does the hosting service guarantee?", k=3)
    assert hits
    assert any("sla_hosting" == c.doc_id for c, _ in hits)


def test_tfidf_embedder_requires_fit():
    with pytest.raises(ValueError, match="fit"):
        TfidfEmbedder().embed(["anything"])


# --- caching ---


def test_cache_hits_and_invalidates_on_corpus_change():
    cache = QueryCache()
    cache.put("What is the cap?", "fp1", ["chunk-a"])
    assert cache.get("What is the cap?", "fp1") == ["chunk-a"]
    assert cache.get("what is the CAP ?", "fp1") == ["chunk-a"]  # normalized
    assert cache.hits == 2 and cache.misses == 0
    assert cache.get("What is the cap?", "fp2") is None  # fingerprint change invalidates
    assert cache.hit_rate == 2 / 3


def test_cache_evicts_when_full():
    cache = QueryCache(max_entries=1)
    cache.put("q1", "fp", ["a"])
    cache.put("q2", "fp", ["b"])  # evicts q1
    assert cache.get("q1", "fp") is None
    assert cache.get("q2", "fp") == ["b"]


# --- pipeline ---


def test_pipeline_offline_end_to_end():
    docs = _corpus()
    chunks, fingerprint = chunk_corpus(docs)
    retriever = HybridRetriever(chunks)
    pipeline = RAGPipeline(retriever, fingerprint, llm=FakeLLM())
    r1 = pipeline.answer("How much notice is required to terminate for convenience?")
    assert not r1["cache_hit"]
    assert any("msa_service" == doc for _, doc, _ in r1["citations"])
    r2 = pipeline.answer("How much notice is required to terminate for convenience?")
    assert r2["cache_hit"]


# --- eval runner & gate ---


def test_golden_set_has_negative_and_no_answer_cases():
    cases = load_golden()
    expects = {c.expect for c in cases}
    assert {"present", "absent", "no_answer"} <= expects
    assert len(cases) >= 30


def test_eval_runner_scores_and_gates(tmp_path):
    result = run_eval(_p("fixtures"))
    assert result["cases"] >= 30
    assert result["retrieval_cases"] < result["cases"]  # no_answer cases excluded from aggregates
    assert result["hit_at_k"] >= 0.8, f"retrieval too weak: {result['hit_at_k']}"
    assert result["mrr"] >= 0.6, f"ranking too weak: {result['mrr']}"
    assert result["recall_at_k"] >= 0.8, f"recall too weak: {result['recall_at_k']}"
    assert result["fpr"] <= 0.2, f"too many distractor hits: {result['fpr']}"
    assert result["judge"] == "skipped"  # no LLM configured offline

    # gate: update baseline, then identical run must pass
    baseline = tmp_path / "baselines.json"
    assert gate(result, baseline_path=baseline, update=True) == 0
    stored = json.loads(baseline.read_text())
    assert stored["hit_at_k"] == result["hit_at_k"]
    assert stored["corpus_fingerprint"] == result["corpus_fingerprint"]
    assert gate(result, baseline_path=baseline, update=False) == 0

    # gate: a degraded run must fail
    degraded = dict(result)
    degraded["hit_at_k"] = stored["hit_at_k"] - 0.2
    assert gate(degraded, baseline_path=baseline, update=False) == 2

    # gate: fails closed when no baseline exists
    assert gate(result, baseline_path=tmp_path / "missing.json", update=False) == 2


def test_gate_fails_on_corpus_fingerprint_mismatch(tmp_path):
    result = run_eval(_p("fixtures"))
    baseline = tmp_path / "baselines.json"
    assert gate(result, baseline_path=baseline, update=True) == 0

    drifted = dict(result)
    drifted["corpus_fingerprint"] = "drifted-000000"
    assert gate(drifted, baseline_path=baseline, update=False) == 2


def test_gate_flags_distractor_regression(tmp_path):
    result = run_eval(_p("fixtures"))
    baseline = tmp_path / "baselines.json"
    assert gate(result, baseline_path=baseline, update=True) == 0

    degraded = dict(result)
    degraded["fpr"] = result["fpr"] + 0.5  # distractors now lead the ranking
    assert gate(degraded, baseline_path=baseline, update=False) == 2


# --- LLM-as-judge (scripted, offline) ---


class ScriptedLLM:
    """Scripted LLM: pops canned replies; stands in for generation + judge."""

    def __init__(self, replies: list[str]):
        self._replies = list(replies)

    def complete(self, system: str, user: str) -> str:
        if not self._replies:
            raise AssertionError("ScriptedLLM ran dry — unexpected complete() call")
        return self._replies.pop(0)


def test_judge_scores_faithfulness_and_abstention(tmp_path):
    golden = tmp_path / "mini_golden.yaml"
    golden.write_text(
        "cases:\n"
        '  - question: "How much notice to terminate?"\n'
        "    doc: msa_service\n"
        '    section: "Termination for Convenience"\n'
        '  - question: "What is the interest rate on late payments?"\n'
        "    expect: no_answer\n"
    )
    llm = ScriptedLLM(
        [
            "[1] Either party may terminate for convenience upon thirty (30) days notice.",  # answer
            "9",  # judge score
            "NOT IN CONTEXT",  # abstention for no-answer case
        ]
    )
    result = run_eval(_p("fixtures"), golden_path=golden, llm=llm)
    assert result["judge"] == "self"  # no separate RR_JUDGE_BASE_URL — bias is recorded, not hidden
    assert result["faithfulness"] == 0.9
    assert result["grounding_rate"] == 1.0  # scripted answer quotes the passage verbatim
    assert result["abstention"] == 1.0
    assert result["retrieval_cases"] == 1  # no_answer excluded from retrieval aggregates


def test_separate_judge_debiases(monkeypatch, tmp_path):
    """A distinct judge endpoint is used for scoring, not the generator."""
    golden = tmp_path / "mini_golden.yaml"
    golden.write_text(
        "cases:\n"
        '  - question: "How much notice to terminate?"\n'
        "    doc: msa_service\n"
        '    section: "Termination for Convenience"\n'
    )
    monkeypatch.setenv("RR_JUDGE_BASE_URL", "http://judge.local/v1")
    monkeypatch.setenv("RR_JUDGE_MODEL", "judge-model")
    from ragrs.llm import judge_from_env

    generator = ScriptedLLM(["unused"])
    judge, kind = judge_from_env(generator)
    assert kind == "separate"
    assert judge is not generator
    assert getattr(judge, "_model", None) == "judge-model"


def test_judge_unparseable_score_counts_as_zero(tmp_path):
    from ragrs.evals.judge import judge_faithfulness

    assert judge_faithfulness(ScriptedLLM(["no idea"]), "q", "a", "c") == 0.0
    assert judge_faithfulness(ScriptedLLM(["8 / 10"]), "q", "a", "c") == 0.8


# --- CLI (the README quick-start path, end to end) ---


def test_cli_ask_prints_sources_and_cache_stats(capsys):
    code = cli_main(["ask", "How much notice to terminate for convenience?", "--corpus", FIXTURES])
    assert code == 0
    out = capsys.readouterr().out
    assert "thirty (30) days" in out
    assert "Sources:" in out
    assert "msa_service" in out
    assert "cache: 0 hits / 1 misses" in out


def test_cli_ask_repeats_hit_the_cache(capsys):
    q = "How much notice to terminate for convenience?"
    code = cli_main(["ask", q, q, "--corpus", FIXTURES])
    assert code == 0
    out = capsys.readouterr().out
    assert out.count("cache-hit") == 1
    assert "cache: 1 hits / 1 misses (50%)" in out


def test_cli_eval_gate_passes_with_repo_baseline(capsys):
    code = cli_main(["eval", FIXTURES])
    assert code == 0
    err = capsys.readouterr().err
    assert "eval gate passed" in err


def test_cli_stats(capsys):
    code = cli_main(["stats", "--corpus", FIXTURES])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["documents"] == 3
    assert payload["chunks"] > 0
