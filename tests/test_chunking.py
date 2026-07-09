"""
test_chunking.py – Unit tests for src/rag/chunking.py

Tests use inline Document fixtures — no file I/O, no API calls required.
LangChain imports are deferred to test runtime (not module level) to keep
pytest collection fast.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_doc(text: str, source: str = "test.pdf", page: int = 1):
    """Helper to create a Document with required metadata (deferred import)."""
    from langchain_core.documents import Document
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page,
            "section": "Introduction",
            "year": 2024,
            "document_type": "pdf",
        },
    )


_LONG_TEXT = (
    "Federated learning is a machine learning paradigm where a model is trained "
    "across multiple decentralized devices holding local data samples, without "
    "exchanging raw data. Communication efficiency is a major bottleneck because "
    "clients must transmit model updates (gradients or weights) to a central server "
    "after each local training round. Gradient compression techniques such as "
    "quantization, sparsification, and low-rank approximation have been proposed to "
    "reduce the communication volume. FedAvg is the canonical federated averaging "
    "algorithm. FedProx adds a proximal term to handle heterogeneous data. "
    "Scaffold uses control variates to correct for client drift in non-IID settings. "
    "Communication rounds, local epochs, and batch size all influence convergence. "
    "Privacy-preserving methods such as differential privacy can be combined with "
    "gradient compression. The interplay between compression ratio and model accuracy "
    "is a key trade-off in communication-efficient federated learning research. "
) * 4  # ~800 chars × 4 = ~3200 chars → multiple chunks at chunk_size=512


# ── Tests: chunk count and size ────────────────────────────────────────────────

class TestChunkFixedSize:

    def test_produces_multiple_chunks_for_long_document(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT)
        chunks = chunk_fixed_size([doc], chunk_size=512, overlap=75)
        assert len(chunks) > 1, "Long document should produce multiple chunks."

    def test_single_short_doc_gives_one_chunk(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc("Short text.", source="short.pdf", page=3)
        chunks = chunk_fixed_size([doc], chunk_size=512, overlap=75)
        assert len(chunks) == 1

    def test_chunk_size_is_roughly_respected(self):
        """Each chunk's text should not exceed chunk_size by too much."""
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT)
        chunk_size = 300
        chunks = chunk_fixed_size([doc], chunk_size=chunk_size, overlap=50)
        for chunk in chunks:
            # Allow up to 20% overshoot due to separator logic
            assert len(chunk.page_content) <= chunk_size * 1.2, (
                f"Chunk length {len(chunk.page_content)} exceeds {chunk_size * 1.2}"
            )

    def test_overlap_creates_shared_content(self):
        """
        With overlap > 0, the effective step is (chunk_size - overlap), so we expect
        more chunks than with overlap=0 for the same text.
        RecursiveCharacterTextSplitter splits on separators, so verbatim overlap
        is best-effort; we verify the structural effect instead.
        """
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT)

        chunks_no_overlap = chunk_fixed_size([doc], chunk_size=400, overlap=0)
        chunks_with_overlap = chunk_fixed_size([doc], chunk_size=400, overlap=200)

        # With 50% overlap, we should see at least as many or more chunks
        assert len(chunks_with_overlap) >= len(chunks_no_overlap), (
            "With overlap=200 we expect >= chunks than overlap=0 for the same text."
        )
        # Also verify we don't have a degenerate single chunk when we shouldn't
        assert len(chunks_with_overlap) > 1, "Should have multiple chunks with overlap."


# ── Tests: metadata preservation ───────────────────────────────────────────────

class TestMetadataPreservation:

    def test_all_parent_metadata_keys_present(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT, source="paper.pdf", page=7)
        chunks = chunk_fixed_size([doc], chunk_size=512, overlap=75)
        required_keys = {"source", "page", "section", "year", "document_type", "chunk_id"}
        for chunk in chunks:
            assert required_keys.issubset(chunk.metadata.keys()), (
                f"Missing metadata keys: {required_keys - chunk.metadata.keys()}"
            )

    def test_source_metadata_preserved(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT, source="federated.pdf", page=4)
        chunks = chunk_fixed_size([doc])
        for chunk in chunks:
            assert chunk.metadata["source"] == "federated.pdf"
            assert chunk.metadata["page"] == 4

    def test_chunk_id_is_unique_per_chunk(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT, source="unique.pdf", page=2)
        chunks = chunk_fixed_size([doc], chunk_size=300, overlap=50)
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "chunk_id values must be unique."

    def test_chunk_id_format(self):
        """chunk_id should contain the source filename."""
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc("Some text " * 50, source="myfile.pdf", page=1)
        chunks = chunk_fixed_size([doc])
        for chunk in chunks:
            assert "myfile.pdf" in chunk.metadata["chunk_id"]

    def test_multiple_documents_metadata_not_mixed(self):
        from src.rag.chunking import chunk_fixed_size
        doc1 = _make_doc("Text about FedAvg " * 30, source="doc1.pdf", page=1)
        doc2 = _make_doc("Text about FedProx " * 30, source="doc2.pdf", page=5)
        chunks = chunk_fixed_size([doc1, doc2])
        doc1_chunks = [c for c in chunks if c.metadata["source"] == "doc1.pdf"]
        doc2_chunks = [c for c in chunks if c.metadata["source"] == "doc2.pdf"]
        assert len(doc1_chunks) > 0
        assert len(doc2_chunks) > 0
        for c in doc1_chunks:
            assert c.metadata["page"] == 1
        for c in doc2_chunks:
            assert c.metadata["page"] == 5

    def test_year_metadata_preserved(self):
        from src.rag.chunking import chunk_fixed_size
        doc = _make_doc(_LONG_TEXT)
        doc.metadata["year"] = 2023
        chunks = chunk_fixed_size([doc])
        for chunk in chunks:
            assert chunk.metadata["year"] == 2023

    def test_empty_document_list_returns_empty(self):
        from src.rag.chunking import chunk_fixed_size
        chunks = chunk_fixed_size([])
        assert chunks == []
