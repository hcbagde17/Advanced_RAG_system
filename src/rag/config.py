# config.py - All settings for the RAG pipeline.
# Values are read from .env file in the project root.

import os
from pathlib import Path
from dotenv import load_dotenv

# Find the project root (2 levels up from src/rag/) and load .env
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    # API Keys
    GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "")
    HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")  
    PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY", "")

    # Folder paths
    PROJECT_ROOT     = PROJECT_ROOT
    DATA_RAW_DIR     = str(PROJECT_ROOT / "data" / "raw")
    DATA_PROCESSED_DIR = str(PROJECT_ROOT / "data" / "processed")
    DATA_EVAL_DIR    = str(PROJECT_ROOT / "data" / "eval")

    # Chunking
    CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "75"))

    # Embedding model - change this to switch models
    # Options: "bge-large-en" | "bge-m3" (local)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # Pinecone
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-federated-learning")
    PINECONE_CLOUD      = os.getenv("PINECONE_CLOUD", "aws")
    PINECONE_REGION     = os.getenv("PINECONE_REGION", "us-east-1")

    # Retrieval
    TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "25"))
    TOP_K_RERANK   = int(os.getenv("TOP_K_RERANK", "5"))
    HYBRID_ALPHA   = float(os.getenv("HYBRID_ALPHA", "0.5"))  # 0 = BM25 only, 1 = dense only

    # Reranker model (runs locally, no API key needed)
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # LLM settings
    # Provider options: "huggingface" | "gemini" | "openai"
    LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "huggingface")
    LLM_MODEL       = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS", "1024"))   # max new tokens for HF models


# Single shared instance used everywhere
settings = Settings()
