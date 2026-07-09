"""
run_eval.py – CLI script to run the full RAG evaluation suite.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --output data/eval/my_results.csv
"""

import argparse
import sys
from pathlib import Path

# Make sure the project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

import src.rag.pipeline as pipeline_module
from src.rag.evaluation import run_full_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full RAG evaluation suite (10 questions)."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save the results CSV (default: data/eval/results.csv).",
    )
    args = parser.parse_args()

    print("[run_eval] Starting evaluation …")
    df = run_full_evaluation(pipeline_module)

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"[run_eval] Results saved to: {args.output}")

    print("\n=== Evaluation Summary ===")
    print(df[["id", "retrieval_f1", "reranking_improved", "correctness",
               "completeness", "grounding"]].to_string(index=False))
    print(f"\nHybrid beats dense: {df['hybrid_beats_dense'].sum()}/{len(df)} questions")
    print(f"Reranking improved: {df['reranking_improved'].sum()}/{len(df)} questions")


if __name__ == "__main__":
    main()
