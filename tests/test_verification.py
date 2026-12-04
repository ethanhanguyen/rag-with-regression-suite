"""Verification, judge de-bias, nDCG, and rerank-stage tests."""

from ragrs.chunking import chunk_document
from ragrs.evals.metrics import ndcg_at_k
from ragrs.retrieval import HybridRetriever, LexicalOverlapReranker
from ragrs.verification import verify_citations


class TestVerification:
    def test_grounded_numbers_pass(self):
        answer = 'The uptime commitment is 99.9% [1] and fees are $1,000 [1].'
        report = verify_citations(answer, ["Monthly Uptime Percentage of at least 99.9 percent. Fees are $1,000 per month."])
        assert report.clean, report.summary()

    def test_ungrounded_number_flagged(self):
        answer = "The uptime commitment is 99.5% [1]."
        report = verify_citations(answer, ["Monthly Uptime Percentage of at least 99.9 percent."])
        assert not report.clean
        assert any("99.5" in v for c in report.violations for v in c.violations)

    def test_uncited_claim_flagged(self):
        answer = "The uptime commitment is 99.9 percent."
        report = verify_citations(answer, ["Uptime is 99.9 percent."])
        assert not report.clean
        assert any("uncited" in v for c in report.violations for v in c.violations)

    def test_quoted_span_must_exist(self):
        answer = 'The agreement states "termination for convenience" applies [1].'
        report = verify_citations(answer, ["Either party may terminate for convenience upon notice."])
        assert report.clean
        report2 = verify_citations('The contract says "termination for luxury" applies [1].', ["terminate for convenience upon notice."])
        assert not report2.clean

    def test_abstention_is_not_a_violation(self):
        report = verify_citations("NOT IN CONTEXT.", ["Some passage."])
        assert report.clean

    def test_citation_out_of_range_ignored_safely(self):
        # cites [9] of 1 source: grounded set is empty -> ungrounded, not crash
        report = verify_citations("Fees are $500 [9].", ["Fees are $500."])
        assert not report.clean


class TestNdCG:
    def test_perfect_ranking(self):
        assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0

    def test_buried_relevant_chunk_scores_lower_than_top(self):
        buried = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
        top = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
        assert top > buried
        assert abs(top - 1.0) < 1e-9

    def test_zero_when_nothing_relevant(self):
        assert ndcg_at_k(["x", "y"], {"a"}, 2) == 0.0


class TestRerankStage:
    def _chunks(self):
        return chunk_document(
            "doc",
            "\n\n".join(
                [
                    "# Service Levels\n\nThe uptime commitment is 99.9 percent monthly.",
                    "# Payment\n\nFees are invoiced quarterly in arrears.",
                    "# Insurance\n\nCertificates of insurance are required annually.",
                ]
            ),
        )

    def test_lexical_reranker_prefers_matching_chunk(self):
        chunks = self._chunks()
        r = LexicalOverlapReranker(chunks)
        scores = r.score("uptime commitment percentage", chunks)
        uptime_idx = [i for i, c in enumerate(chunks) if "uptime" in c.text.lower()][0]
        pay_idx = [i for i, c in enumerate(chunks) if "invoiced" in c.text.lower()][0]
        assert scores[uptime_idx] > scores[pay_idx]

    def test_retriever_applies_rerank_and_traces_it(self):
        chunks = self._chunks()
        retriever = HybridRetriever(chunks, reranker=LexicalOverlapReranker(chunks))
        hits = retriever.retrieve("uptime commitment", k=1)
        assert hits[0][0].heading_path == ["Service Levels"]
        assert retriever.last_trace.reranked

    def test_no_reranker_leaves_fusion_order(self):
        chunks = self._chunks()
        retriever = HybridRetriever(chunks)
        retriever.retrieve("uptime commitment", k=1)
        assert not retriever.last_trace.reranked
