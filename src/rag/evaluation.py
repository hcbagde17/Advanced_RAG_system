# evaluation.py - Measure retrieval quality, reranking improvement, and answer accuracy.

import json
import os
import re
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.rag.config import settings

QUESTIONS_FILE = Path(settings.DATA_EVAL_DIR) / "questions.json"
RESULTS_FILE   = Path(settings.DATA_EVAL_DIR) / "results.csv"


def load_questions():
    """Load the evaluation questions from data/eval/questions.json."""
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


#Retrieval quality (precision / recall / F1)

def evaluate_retrieval(question, retrieved_chunks, expected_sources):
    """
    Compute precision, recall, and F1 over retrieved source filenames.
    Returns a dict. If no expected_sources are given, scores are None.
    """
    retrieved_sources = list({doc.metadata.get("source", "") for doc in retrieved_chunks})

    if not expected_sources:
        return {"retrieved_sources": retrieved_sources, "precision": None, "recall": None, "f1": None}

    expected = set(expected_sources)
    retrieved = set(retrieved_sources)

    tp        = len(expected & retrieved)
    precision = tp / len(retrieved) if retrieved else 0.0
    recall    = tp / len(expected)  if expected  else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "retrieved_sources": retrieved_sources,
        "precision": round(precision, 3),
        "recall":    round(recall, 3),
        "f1":        round(f1, 3),
    }


#Reranking improvement

def evaluate_reranking(question, pre_rerank, post_rerank, expected_sources):
    """
    Check whether reranking moved a relevant chunk to a higher position.
    Returns pre/post rank of the first relevant chunk, and whether it improved.
    """
    def first_relevant_rank(docs, sources):
        for i, doc in enumerate(docs, 1):
            if doc.metadata.get("source", "") in sources:
                return i
        return None

    pre_rank  = first_relevant_rank(pre_rerank, expected_sources)
    post_rank = first_relevant_rank(post_rerank, expected_sources)

    improved = False
    if pre_rank is not None and post_rank is not None:
        improved = post_rank < pre_rank
    elif post_rank is not None and pre_rank is None:
        improved = True  # relevant chunk appeared only after reranking

    return {
        "pre_rerank_first_relevant":  pre_rank,
        "post_rerank_first_relevant": post_rank,
        "reranking_improved":         improved,
    }


#Answer accuracy (LLM as judge)

def evaluate_answer(question, answer, expected_answer, llm=None):
    """
    Use the LLM to score the generated answer on three axes (each 1-5):
      - correctness:  Are the facts right?
      - completeness: Are key points covered?
      - grounding:    Are all claims supported by the context?

    Returns a dict with the three scores and the judge's reasoning.
    Falls back to zeros if the LLM call fails.
    """
    from src.rag.generation import get_llm
    judge = llm or get_llm()

    prompt = f"""You are an expert evaluator for a RAG system.

Question: {question}

Reference Answer: {expected_answer}

Generated Answer: {answer}

Score the Generated Answer on three axes (integer 1-5 each):
1. Correctness  (1=completely wrong, 5=fully correct)
2. Completeness (1=missing key facts, 5=covers all key points)
3. Grounding    (1=unsupported claims, 5=all claims grounded in context)

Respond ONLY with a JSON object in this exact format:
{{"correctness": <1-5>, "completeness": <1-5>, "grounding": <1-5>, "reasoning": "<one sentence>"}}"""

    try:
        response = judge.invoke([
            SystemMessage(content="You are a strict evaluation judge."),
            HumanMessage(content=prompt),
        ])
        raw = response.content if hasattr(response, "content") else str(response)

        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            scores = json.loads(match.group())
            return {
                "correctness":  scores.get("correctness", 0),
                "completeness": scores.get("completeness", 0),
                "grounding":    scores.get("grounding", 0),
                "raw_judge":    scores.get("reasoning", raw),
            }
    except Exception as e:
        print(f"[evaluation] Judge failed: {e}")

    return {"correctness": 0, "completeness": 0, "grounding": 0, "raw_judge": "judge_failed"}


#Full evaluation run

def run_full_evaluation(pipeline_module=None):
    """
    Run all evaluation questions through the pipeline and save results to CSV.
    For each question we run:
      - Dense-only retrieval  (alpha=1.0, no rerank)
      - Hybrid retrieval      (alpha=0.5, no rerank)  ← pre-rerank baseline
      - Hybrid + rerank       (alpha=0.5, rerank=True) ← full pipeline

    Returns a pandas DataFrame with all metrics.
    """
    if pipeline_module is None:
        import src.rag.pipeline as pipeline_module

    questions = load_questions()
    rows = []

    for q in questions:
        qid      = q["id"]
        question = q["question"]
        expected_ans  = q.get("expected_answer", "")
        expected_srcs = q.get("expected_sources", [])

        print(f"\n[eval] {qid}: {question[:60]}...")

        # Run the three pipeline variants
        dense_result  = pipeline_module.answer_question(question, alpha=1.0, use_rerank=False)
        hybrid_pre    = pipeline_module.answer_question(question, alpha=0.5, use_rerank=False)
        full_result   = pipeline_module.answer_question(question, alpha=0.5, use_rerank=True)

        dense_chunks      = dense_result["retrieved_chunks"]
        pre_rerank_chunks = hybrid_pre["retrieved_chunks"]
        post_rerank_chunks= full_result["retrieved_chunks"]
        answer            = full_result["answer"]

        # Score each aspect
        ret_scores    = evaluate_retrieval(question, post_rerank_chunks, expected_srcs)
        dense_scores  = evaluate_retrieval(question, dense_chunks,       expected_srcs)
        rerank_scores = evaluate_reranking(question, pre_rerank_chunks, post_rerank_chunks, expected_srcs)
        ans_scores    = evaluate_answer(question, answer, expected_ans)

        rows.append({
            "id":       qid,
            "question": question,
            "answer":   answer[:200] + "..." if len(answer) > 200 else answer,

            # Retrieval
            "retrieval_precision": ret_scores["precision"],
            "retrieval_recall":    ret_scores["recall"],
            "retrieval_f1":        ret_scores["f1"],
            "dense_precision":     dense_scores["precision"],
            "dense_recall":        dense_scores["recall"],
            "hybrid_beats_dense":  (ret_scores["f1"] or 0) > (dense_scores["f1"] or 0),

            # Reranking
            "pre_rerank_first_relevant":  rerank_scores["pre_rerank_first_relevant"],
            "post_rerank_first_relevant": rerank_scores["post_rerank_first_relevant"],
            "reranking_improved":         rerank_scores["reranking_improved"],

            # Answer quality
            "correctness":    ans_scores["correctness"],
            "completeness":   ans_scores["completeness"],
            "grounding":      ans_scores["grounding"],
            "judge_reasoning":ans_scores["raw_judge"],
        })

    df = pd.DataFrame(rows)
    os.makedirs(settings.DATA_EVAL_DIR, exist_ok=True)
    df.to_csv(RESULTS_FILE, index=False)
    print(f"\n[eval] Results saved → {RESULTS_FILE}")
    return df
