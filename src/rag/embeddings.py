# embeddings.py - Return the right embedding model based on config.
#
# Supported options (set EMBEDDING_MODEL in .env):
#   "bge-large-en"            -> HuggingFace (runs locally, no API key)
#   "bge-m3"                  -> HuggingFace (runs locally, no API key)

from src.rag.config import settings


def get_embedding_model(name=None):
    """Return a LangChain embeddings object for the given model name."""
    model = name or settings.EMBEDDING_MODEL

    if model in ("bge-large-en", "BAAI/bge-large-en"):
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-en",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    elif model in ("bge-m3", "BAAI/bge-m3"):
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    else:
        raise ValueError(
            f"Unknown embedding model: '{model}'. "
            "Choose one of: bge-large-en, bge-m3"
        )


def embed_documents(chunks, embedding_model):
    """
    Embed a list of chunks and return (document, vector) pairs.
    Note: vectorstore.upsert_chunks() calls the embedder internally,
    so this function is mainly useful in notebooks for exploration.
    """
    texts   = [chunk.page_content for chunk in chunks]
    vectors = embedding_model.embed_documents(texts)
    return list(zip(chunks, vectors))
