import json
import os

from ragrs.caching import QueryCache
from ragrs.chunking import chunk_corpus
from ragrs.evals.runner import load_corpus, run_eval
from ragrs.generation import RAGPipeline
from ragrs.llm import FakeLLM
from ragrs.retrieval import HybridRetriever

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")


def _corpus():
    return load_corpus(_p("fixtures"))


def _p(rel):
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", rel))


def test_chunking_is_structural_and_deterministic():
    docs = load_corpus(_p("fixtures"))
    chunks, fp = chunk_corpus(docs)
    # structure detected: heading paths exist and repeat runs are identical
    assert any("ARTICLE" in " ".join(c.heading_path).upper() for c in chunks)
    chunks2, fp2 = chunk_corpus(docs)
    assert fp == fp2
    assert [c.id for c in chunks] == [c.id for c in chunks2]


def test_chunk_ids_encode_breadcrumb():
    docs = load_corpus(_p("fixtures"))
    chunks, _ = chunk_corpus(docs)
    msa_termination = [c for c in chunks if c.doc_id == "msa_service" and "Termination for Convenience" in " ".join(c.heading_path)]
    assert len(msa_termination) == 1
    assert "termination" in msa_termination[0].id


def test_bm25_retrieves_relevant_section():
    docs = load_corpus(_p("fixtures"))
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

    docs = load_corpus(_p("fixtures"))
    chunks, _ = chunk_corpus(docs)
    retriever = HybridRetriever(chunks, embedder=KeywordEmbedder())
    hits = retriever.retrieve("What is the uptime commitment?", k=3)
    assert any("sla_hosting" == c.doc_id for c, _ in hits)


def test_cache_hits_and_invalidates_on_corpus_change():
    cache = QueryCache()
    cache.put("What is the cap?", "fp1", ["chunk-a"])
    assert cache.get("What is the cap?", "fp1") == ["chunk-a"]
    assert cache.get("what is the CAP ?", "fp1") == ["chunk-a"]  # normalized
    assert cache.hits == 2 and cache.misses == 0
    assert cache.get("What is the cap?", "fp2") is None  # fingerprint change invalidates
    assert cache.hit_rate == 2 / 3


def test_pipeline_offline_end_to_end():
    docs = load_corpus(_p("fixtures"))
    chunks, fingerprint = chunk_corpus(docs)
    retriever = HybridRetriever(chunks)
    pipeline = RAGPipeline(retriever, fingerprint, llm=FakeLLM())
    r1 = pipeline.answer("How much notice is required to terminate for convenience?")
    assert not r1["cache_hit"]
    assert any("msa_service" == doc for _, doc, _ in r1["citations"])
    r2 = pipeline.answer("How much notice is required to terminate for convenience?")
    assert r2["cache_hit"]


def test_eval_runner_scores_and_gates(tmp_path):
    result = run_eval(_p("fixtures"))
    assert result["cases"] >= 10
    assert result["hit_at_k"] >= 0.8, f"retrieval too weak: {result['hit_at_k']}"
    assert result["mrr"] >= 0.6, f"ranking too weak: {result['mrr']}"
    # gate: update baseline, then identical run must pass
    baseline = tmp_path / "baselines.json"
    code = __import__("ragrs.evals.runner", fromlist=["gate"]).gate(result, baseline_path=baseline, update=True)
    assert code == 0
    stored = json.loads(baseline.read_text())
    assert stored["hit_at_k"] == result["hit_at_k"]
    code = __import__("ragrs.evals.runner", fromlist=["gate"]).gate(result, baseline_path=baseline, update=False)
    assert code == 0
    # gate: a degraded run must fail
    degraded = dict(result)
    degraded["hit_at_k"] = stored["hit_at_k"] - 0.2
    code = __import__("ragrs.evals.runner", fromlist=["gate"]).gate(degraded, baseline_path=baseline, update=False)
    assert code == 2
