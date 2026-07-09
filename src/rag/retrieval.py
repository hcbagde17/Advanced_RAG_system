# retrieval.py - Hybrid retrieval (BM25 + dense) and cross-encoder reranking.

from __future__ import annotations
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.rag.config import settings

if TYPE_CHECKING:
    from langchain_pinecone import PineconeVectorStore

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None


#Dense retrieval (Pinecone) 

def dense_retrieve(query, vs, k=settings.TOP_K_RETRIEVE):
    """Search Pinecone by embedding similarity and return top-k documents."""
    return vs.similarity_search(query, k=k)


#Sparse retrieval (BM25)

def build_bm25_index(chunks):
    """Build a BM25 index from a list of Document chunks. Call once after chunking."""
    tokenized = [chunk.page_content.lower().split() for chunk in chunks]
    return BM25Okapi(tokenized)


def sparse_retrieve(query, chunks, bm25_index, k=settings.TOP_K_RETRIEVE):
    """Search using BM25 and return top-k (document, score) pairs."""
    tokens = query.lower().split()
    scores = bm25_index.get_scores(tokens)

    # Zip each chunk with its score and sort highest first
    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return scored[:k]


#Hybrid retrieval (BM25 + dense combined)

def hybrid_retrieve(query, vs, chunks, bm25_index, alpha=settings.HYBRID_ALPHA, k=settings.TOP_K_RETRIEVE):
    """
    Combine dense and sparse scores:
        final_score = alpha * dense_score + (1 - alpha) * bm25_score

    alpha=1.0 → pure dense, alpha=0.0 → pure BM25.
    Both score lists are min-max normalized before combining.
    """
    # Get top-k from each method
    dense_scored  = vs.similarity_search_with_score(query, k=k)
    sparse_scored = sparse_retrieve(query, chunks, bm25_index, k=k)

    # Helper: use chunk_id as key (fallback: first 80 chars of text)
    def key(doc):
        return doc.metadata.get("chunk_id", doc.page_content[:80])

    # Normalize dense scores to [0, 1]
    d_min   = min((s for _, s in dense_scored), default=0.0)
    d_max   = max((s for _, s in dense_scored), default=1.0)
    d_range = d_max - d_min or 1.0
    dense_map = {key(doc): (doc, (score - d_min) / d_range) for doc, score in dense_scored}

    # Normalize BM25 scores to [0, 1]
    s_min   = min((s for _, s in sparse_scored), default=0.0)
    s_max   = max((s for _, s in sparse_scored), default=1.0)
    s_range = s_max - s_min or 1.0
    sparse_map = {key(doc): (doc, (score - s_min) / s_range) for doc, score in sparse_scored}

    # Merge both candidate sets and compute hybrid score
    all_keys = set(dense_map) | set(sparse_map)
    combined = []
    for k_ in all_keys:
        d_doc, d_score = dense_map.get(k_, (None, 0.0))
        s_doc, s_score = sparse_map.get(k_, (None, 0.0))
        doc   = d_doc or s_doc
        score = alpha * d_score + (1 - alpha) * s_score
        combined.append((doc, score))

    combined.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in combined[:k]]


#Reranking (cross-encoder)

def rerank(query, candidates, k=settings.TOP_K_RERANK, model_name=None):
    """
    Rerank candidate documents with a cross-encoder model and return top-k.
    Runs locally — no API key needed.
    Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
    """
    if CrossEncoder is None:
        raise ImportError(
            "sentence-transformers is required for reranking. "
            "Install it with: pip install sentence-transformers"
        )

    model = model_name or settings.RERANKER_MODEL
    encoder = CrossEncoder(model)

    pairs  = [(query, doc.page_content) for doc in candidates]
    scores = encoder.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:k]]
