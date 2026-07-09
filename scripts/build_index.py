"""
build_index.py – CLI script to ingest documents and build the Pinecone index.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --data-dir data/raw --chunk-strategy fixed
    python scripts/build_index.py --chunk-strategy semantic
"""

import argparse
import sys
from pathlib import Path

# Make sure the project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from src.rag.pipeline import build_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs and build the Pinecone vector index."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to the raw data directory (default: settings.DATA_RAW_DIR).",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "semantic"],
        default="fixed",
        help="Chunking strategy: 'fixed' (default) or 'semantic'.",
    )
    args = parser.parse_args()

    print(f"[build_index] Starting index build (strategy='{args.chunk_strategy}') …")
    build_index(data_dir=args.data_dir, chunk_strategy=args.chunk_strategy)
    print("[build_index] Done.")


if __name__ == "__main__":
    main()
