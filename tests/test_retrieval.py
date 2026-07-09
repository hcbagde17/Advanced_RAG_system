"""
test_retrieval.py – Unit tests for src/rag/retrieval.py

Tests use in-memory mocks — no Pinecone, no real embeddings, no API calls.
LangChain imports are deferred to test runtime to keep pytest collection fast.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unittest.mock import MagicMock, patch
from typing import List, Tuple

import pytest


# ── Corpus fixture ─────────────────────────────────────────────────────────────

def _make_chunk(text: str, source: str = "test.pdf", page: int = 1, cid: str = "c0"):
    from langchain_core.documents import Document
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page,
            "section": "Test",
            "year": 2024,
            "document_type": "pdf",
            "chunk_id": cid,
        },
    )


def _make_corpus():
    return [
        _make_chunk("Federated learning reduces communication by gradient compression.", cid="c0"),
        _make_chunk("Quantization and sparsification are key compression techniques.", cid="c1"),
        _make_chunk("FedAvg aggregates client model updates using weighted averaging.", cid="c2"),
        _make_chunk("BM25 is a sparse retrieval method based on term frequency.", cid="c3"),
        _make_chunk("Cross-encoder rerankers score query-document pairs jointly.", cid="c4"),
        _make_chunk("Non-IID data distributions pose challenges in federated settings.", cid="c5"),
        _make_chunk("Privacy preserving differential privacy can be combined with FL.", cid="c6"),
        _make_chunk("Communication overhead is a bottleneck in federated learning.", cid="c7"),
        _make_chunk("FedProx adds a proximal term for heterogeneous federated data.", cid="c8"),
        _make_chunk("Sparse gradient updates reduce uplink communication bandwidth.", cid="c9"),
    ]


# ── BM25 index tests ───────────────────────────────────────────────────────────

class TestBuildBM25Index:

    def test_returns_bm25_okapi(self):
        from rank_bm25 import BM25Okapi
        from src.rag.retrieval import build_bm25_index
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        assert isinstance(idx, BM25Okapi)

    def test_index_has_correct_corpus_size(self):
        from src.rag.retrieval import build_bm25_index
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        assert idx.corpus_size == len(corpus)


# ── Sparse retrieval tests ─────────────────────────────────────────────────────

class TestSparseRetrieve:

    def test_returns_top_k_results(self):
        from src.rag.retrieval import build_bm25_index, sparse_retrieve
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        results = sparse_retrieve("gradient compression", corpus, idx, k=3)
        assert len(results) == 3

    def test_results_are_sorted_descending(self):
        from src.rag.retrieval import build_bm25_index, sparse_retrieve
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        results = sparse_retrieve("federated learning", corpus, idx, k=5)
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_relevant_doc_is_retrieved(self):
        from src.rag.retrieval import build_bm25_index, sparse_retrieve
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        results = sparse_retrieve("BM25 sparse retrieval term frequency", corpus, idx, k=5)
        retrieved_texts = [doc.page_content for doc, _ in results]
        assert any("BM25" in text for text in retrieved_texts)

    def test_k_larger_than_corpus_returns_all(self):
        from src.rag.retrieval import build_bm25_index, sparse_retrieve
        corpus = _make_corpus()
        idx = build_bm25_index(corpus)
        results = sparse_retrieve("query", corpus, idx, k=1000)
        assert len(results) == len(corpus)


# ── Hybrid retrieval tests ─────────────────────────────────────────────────────

class TestHybridRetrieve:

    def _make_mock_vectorstore(self, top_docs):
        mock_vs = MagicMock()
        mock_vs.similarity_search_with_score.return_value = top_docs
        return mock_vs

    def test_returns_at_most_k_results(self):
        from src.rag.retrieval import build_bm25_index, hybrid_retrieve
        corpus = _make_corpus()
        dense_candidates = [(doc, 0.9 - i * 0.05) for i, doc in enumerate(corpus[:5])]
        mock_vs = self._make_mock_vectorstore(dense_candidates)
        idx = build_bm25_index(corpus)
        results = hybrid_retrieve("federated learning", mock_vs, corpus, idx, alpha=0.5, k=5)
        assert len(results) <= 5

    def test_alpha_1_behaves_like_dense_only(self):
        """At alpha=1.0, only dense scores matter. Dense top-1 should be first."""
        from src.rag.retrieval import build_bm25_index, hybrid_retrieve
        corpus = _make_corpus()
        top_dense = corpus[3]  # BM25 chunk — rank it first in dense
        dense_candidates = [(top_dense, 1.0)] + [
            (doc, 0.1) for doc in corpus if doc != top_dense
        ][:4]
        mock_vs = self._make_mock_vectorstore(dense_candidates)
        idx = build_bm25_index(corpus)
        results = hybrid_retrieve("anything", mock_vs, corpus, idx, alpha=1.0, k=3)
        result_ids = [r.metadata["chunk_id"] for r in results]
        assert top_dense.metadata["chunk_id"] in result_ids

    def test_alpha_0_behaves_like_sparse_only(self):
        """At alpha=0.0, only BM25 scores matter."""
        from src.rag.retrieval import build_bm25_index, hybrid_retrieve
        corpus = _make_corpus()
        dense_candidates = [(doc, 0.01) for doc in corpus[:5]]
        mock_vs = self._make_mock_vectorstore(dense_candidates)
        idx = build_bm25_index(corpus)
        results = hybrid_retrieve(
            "BM25 term frequency sparse", mock_vs, corpus, idx, alpha=0.0, k=3
        )
        result_texts = [r.page_content for r in results]
        assert any("BM25" in t for t in result_texts)

    def test_result_documents_have_metadata(self):
        from src.rag.retrieval import build_bm25_index, hybrid_retrieve
        corpus = _make_corpus()
        dense_candidates = [(doc, 0.8) for doc in corpus[:5]]
        mock_vs = self._make_mock_vectorstore(dense_candidates)
        idx = build_bm25_index(corpus)
        results = hybrid_retrieve("test query", mock_vs, corpus, idx, alpha=0.5, k=5)
        for doc in results:
            assert "source" in doc.metadata
            assert "chunk_id" in doc.metadata


# ── Rerank tests ───────────────────────────────────────────────────────────────

class TestRerank:

    def test_rerank_reduces_to_k(self):
        corpus = _make_corpus()
        mock_scores = list(range(len(corpus), 0, -1))
        with patch("src.rag.retrieval.CrossEncoder") as MockCE:
            instance = MockCE.return_value
            instance.predict.return_value = mock_scores
            from src.rag.retrieval import rerank
            results = rerank("test query", corpus, k=3)
        assert len(results) == 3

    def test_rerank_k_larger_than_candidates(self):
        corpus = _make_corpus()
        mock_scores = [float(i) for i in range(len(corpus))]
        with patch("src.rag.retrieval.CrossEncoder") as MockCE:
            instance = MockCE.return_value
            instance.predict.return_value = mock_scores
            from src.rag.retrieval import rerank
            results = rerank("test query", corpus, k=100)
        assert len(results) == len(corpus)

    def test_rerank_orders_by_score_descending(self):
        """Top result should have the highest cross-encoder score."""
        corpus = _make_corpus()
        scores = [0.1] * len(corpus)
        scores[7] = 0.99  # corpus[7] = "Communication overhead …" → chunk_id=c7
        with patch("src.rag.retrieval.CrossEncoder") as MockCE:
            instance = MockCE.return_value
            instance.predict.return_value = scores
            from src.rag.retrieval import rerank
            results = rerank("communication overhead", corpus, k=5)
        assert results[0].metadata["chunk_id"] == "c7"

    def test_rerank_calls_model_with_query_doc_pairs(self):
        """CrossEncoder.predict should be called with (query, doc_text) pairs."""
        corpus = _make_corpus()
        query = "gradient sparsification"
        with patch("src.rag.retrieval.CrossEncoder") as MockCE:
            instance = MockCE.return_value
            instance.predict.return_value = [0.5] * len(corpus)
            from src.rag.retrieval import rerank
            rerank(query, corpus, k=3)
            call_args = instance.predict.call_args[0][0]
            assert all(pair[0] == query for pair in call_args)
            assert all(isinstance(pair[1], str) for pair in call_args)
