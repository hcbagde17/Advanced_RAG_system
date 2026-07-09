# vectorstore.py - Create/connect to Pinecone and upsert chunks.

import time

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.rag.config import settings

# Embedding dimension for each supported model
EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "bge-large-en":           1024,
    "bge-m3":                 1024,
}


def get_vectorstore(embedding_model=None):
    """
    Connect to (or create) the Pinecone index and return a LangChain wrapper.
    If the index doesn't exist yet it will be created automatically.
    """
    from src.rag.embeddings import get_embedding_model
    emb = embedding_model or get_embedding_model()

    pc         = Pinecone(api_key=settings.PINECONE_API_KEY)
    index_name = settings.PINECONE_INDEX_NAME
    dim        = EMBEDDING_DIMS.get(settings.EMBEDDING_MODEL, 1536)

    existing = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing:
        print(f"[vectorstore] Creating index '{index_name}' (dim={dim}) ...")
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION),
        )
        # Wait for the index to become ready
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
        print(f"[vectorstore] Index '{index_name}' is ready.")
    else:
        print(f"[vectorstore] Using existing index '{index_name}'.")

    return PineconeVectorStore(
        index_name=index_name,
        embedding=emb,
        pinecone_api_key=settings.PINECONE_API_KEY,
    )


def upsert_chunks(vs, chunks, batch_size=100):
    """Upload chunks to Pinecone in batches of 100 (Pinecone's recommended limit)."""
    ids = [chunk.metadata.get("chunk_id", f"chunk_{i}") for i, chunk in enumerate(chunks)]

    for start in range(0, len(chunks), batch_size):
        batch     = chunks[start : start + batch_size]
        batch_ids = ids[start : start + batch_size]
        vs.add_documents(batch, ids=batch_ids)
        print(f"[vectorstore] Upserted {start + len(batch)}/{len(chunks)} chunks ...")

    print(f"[vectorstore] Done. Total: {len(chunks)} chunks.")


def as_retriever(vs, k=settings.TOP_K_RETRIEVE):
    """Return a LangChain retriever for dense similarity search."""
    return vs.as_retriever(search_kwargs={"k": k})
