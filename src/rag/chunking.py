# chunking.py - Split documents into smaller chunks for the RAG pipeline.
#
# Strategy A (default): Fixed-size chunks using RecursiveCharacterTextSplitter.
# Strategy B:           Semantic chunks that split on embedding-similarity breakpoints.

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.config import settings


def chunk_fixed_size(docs, chunk_size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP):
    """
    Split each document into fixed-size text chunks.
    Each chunk keeps the parent doc's metadata and gets a unique chunk_id.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in docs:
        texts = splitter.split_text(doc.page_content)
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", 0)

        for i, text in enumerate(texts):
            chunk_id = f"{source}_{page}_{i}"
            chunks.append(Document(
                page_content=text,
                metadata={**doc.metadata, "chunk_id": chunk_id},
            ))

    return chunks


def chunk_semantic(docs, embedding_model, breakpoint_type="percentile"):
    """
    Split documents at semantic similarity breakpoints using SemanticChunker.
    Requires: pip install langchain-experimental
    """
    from langchain_experimental.text_splitter import SemanticChunker

    chunks = []
    for doc in docs:
        chunker = SemanticChunker(
            embedding_model,
            breakpoint_threshold_type=breakpoint_type,
        )
        texts  = chunker.split_text(doc.page_content)
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", 0)

        for i, text in enumerate(texts):
            chunk_id = f"{source}_{page}_sem_{i}"
            chunks.append(Document(
                page_content=text,
                metadata={**doc.metadata, "chunk_id": chunk_id},
            ))

    return chunks
