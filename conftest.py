# conftest.py – Pytest configuration for the RAG project
"""
Sets sys.path and disables LangSmith tracing so tests run offline without
network calls.

KEY FIX: langsmith hangs when LANGSMITH_API_KEY is empty while tracing is
conceptually enabled. Setting it to a dummy value AND disabling tracing
prevents the network call that causes the hang.
"""

import os
import sys
from pathlib import Path

# MUST be set before any langchain/langsmith import
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
# Dummy key so langsmith doesn't make a discovery network call
os.environ.setdefault("LANGSMITH_API_KEY", "ls__test_no_tracing")
os.environ.setdefault("LANGCHAIN_API_KEY", "ls__test_no_tracing")

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
