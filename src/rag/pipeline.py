# pipeline.py - puts all modules together.
#
# Two public functions:
#  build_index()         - Load docs → chunk → embed → upsert to Pinecone
#  answer_question()     - Hybrid retrieve → rerank → generate answer

import json
import os
from pathlib import Path

from langchain_core.documents import Document

from src.rag.config import settings
from src.rag import chunking, embeddings, generation, ingest, retrieval, vectorstore

# Module-level singletons (created once, reused on every subsequent call)
_vs          = None   # Pinecone vectorstore
_emb_model   = None   # embedding model
_bm25_index  = None   # BM25 index
_corpus      = []     # all chunks (needed for BM25)
_llm         = None   # language model

# Where we cache the corpus so BM25 can be rebuilt without re-hitting Pinecone
CACHE_FILE = Path(settings.DATA_PROCESSED_DIR) / "corpus_chunks_cache.json"


def build_index(data_dir=None, chunk_strategy="fixed"):
    """
    Full indexing pipeline:
      1. Load documents from data/raw/
      2. Chunk them (fixed-size by default, or semantic)
      3. Embed + upsert to Pinecone
      4. Save a local JSON cache of all chunks for BM25 rebuilds
    """
    global _vs, _emb_model, _bm25_index, _corpus

    print("[pipeline] Loading documents ...")
    docs = ingest.DataIngestor(data_directory=data_dir).load_documents()
    print(f"[pipeline] Loaded {len(docs)} pages.")

    print(f"[pipeline] Chunking (strategy='{chunk_strategy}') ...")
    _emb_model = embeddings.get_embedding_model()

    if chunk_strategy == "semantic":
        chunks = chunking.chunk_semantic(docs, _emb_model)
    else:
        chunks = chunking.chunk_fixed_size(docs)

    print(f"[pipeline] Created {len(chunks)} chunks.")

    print("[pipeline] Upserting to Pinecone ...")
    _vs = vectorstore.get_vectorstore(_emb_model)
    vectorstore.upsert_chunks(_vs, chunks)

    _corpus     = chunks
    _bm25_index = retrieval.build_bm25_index(chunks)

    _save_cache(chunks)
    print("[pipeline] Done.")


def answer_question(question, alpha=settings.HYBRID_ALPHA,
                    top_k_retrieve=settings.TOP_K_RETRIEVE,
                    top_k_rerank=settings.TOP_K_RERANK,
                    use_rerank=True):
    _load_if_needed()

    # Step 1: Hybrid retrieve
    candidates = retrieval.hybrid_retrieve(
        query=question,
        vs=_vs,
        chunks=_corpus,
        bm25_index=_bm25_index,
        alpha=alpha,
        k=top_k_retrieve,
    )

    # Step 2: Rerank (or just take the top-k directly)
    if use_rerank:
        top_chunks = retrieval.rerank(question, candidates, k=top_k_rerank)
    else:
        top_chunks = candidates[:top_k_rerank]

    # Step 3: Generate answer
    result = generation.generate_answer(question, top_chunks, llm=_llm)
    result["retrieved_chunks"] = top_chunks
    return result


# Internal helpers

def _load_if_needed():
    # Lazy-initialize the vectorstore, corpus, BM25 index, and LLM
    global _vs, _emb_model, _bm25_index, _corpus, _llm

    if _vs is None:
        print("[pipeline] Connecting to Pinecone ...")
        _emb_model = embeddings.get_embedding_model()
        _vs        = vectorstore.get_vectorstore(_emb_model)

    if not _corpus:
        _corpus = _load_cache()
        if not _corpus:
            raise RuntimeError(
                "No corpus found. Run build_index() first "
                "(or run scripts/build_index.py)."
            )

    if _bm25_index is None:
        print("[pipeline] Building BM25 index from cache ...")
        _bm25_index = retrieval.build_bm25_index(_corpus)

    if _llm is None:
        _llm = generation.get_llm()


def _save_cache(chunks):
    # Save all chunk texts + metadata to a JSON file.
    os.makedirs(settings.DATA_PROCESSED_DIR, exist_ok=True)
    data = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[pipeline] Cache saved → {CACHE_FILE}")


def _load_cache():
    # Load chunks from the JSON cache. Returns [] if file doesn't exist.
    if not CACHE_FILE.exists():
        return []
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]
