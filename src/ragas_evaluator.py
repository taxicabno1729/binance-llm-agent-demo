"""RAGAS-style evaluation: a deterministic, dependency-free stand-in.

Computes faithfulness (are answer sentences grounded in retrieved context),
answer relevance (does the answer use the question's terms) and context
recall (did retrieval surface a gold document). It is *not* the RAGAS
library, but mirrors the metric shape for offline demos and tests.
"""

from __future__ import annotations

from src.agent import Agent
from src.evaluator import citation_groundedness, evaluate_golden
from src.retriever import tokenise


def answer_relevance(answer: str, question: str) -> float:
    """Fraction of question content terms present in the answer."""
    q_terms = [t for t in tokenise(question) if len(t) > 2]
    if not q_terms:
        return 0.0
    a_terms = set(tokenise(answer))
    return round(sum(1 for t in q_terms if t in a_terms) / len(q_terms), 4)


def evaluate_ragas(agent: Agent, golden: list[dict], k: int = 3) -> dict:
    base = evaluate_golden(agent, golden, k=k)
    relevances = []
    faithfulness = []
    for item in base["items"]:
        if item["refused"]:
            continue
        relevances.append(answer_relevance(item["answer"], item["question"]))
        grounded = item["groundedness"]
        if grounded is not None:
            faithfulness.append(grounded)
    return {
        "n_items": base["n_items"],
        "n_answerable": base["n_answerable"],
        "context_recall": base["recall_at_1"],
        "faithfulness": round(sum(faithfulness) / len(faithfulness), 4)
        if faithfulness else 0.0,
        "answer_relevance": round(sum(relevances) / len(relevances), 4)
        if relevances else 0.0,
        "refusal_accuracy": base["refusal_accuracy"],
        "behaviour_accuracy": base["behaviour_accuracy"],
    }
