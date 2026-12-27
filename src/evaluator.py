"""Evaluation metrics for the offline RAG agent demo."""

from __future__ import annotations

import re

from src.agent import Agent, AgentAnswer
from src.retriever import tokenise


def recall_at_k(answer: AgentAnswer, gold_ids: list[str], k: int) -> float:
    """1.0 if any gold document id appears in the top-k hits."""
    if not gold_ids:
        return 0.0
    retrieved = [h.doc.id for h in answer.hits[:k]]
    return 1.0 if any(g in retrieved for g in gold_ids) else 0.0


def mrr(answer: AgentAnswer, gold_ids: list[str]) -> float:
    """Reciprocal rank of the first gold document in the hit list."""
    for hit in answer.hits:
        if hit.doc.id in gold_ids:
            return 1.0 / hit.rank
    return 0.0


def citation_groundedness(answer: AgentAnswer) -> float:
    """Fraction of answer sentences whose terms appear in a cited document."""
    if answer.refused or not answer.citations:
        return 0.0
    cited = {h.doc.id: h.doc for h in answer.hits if h.doc.id in answer.citations}
    if not cited:
        return 0.0
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.answer) if s.strip()]
    if not sentences:
        return 0.0
    cited_terms = set()
    for doc in cited.values():
        cited_terms.update(tokenise(f"{doc.title} {doc.text}"))
    grounded = sum(1 for s in sentences if set(tokenise(s)) <= cited_terms)
    return round(grounded / len(sentences), 4)


def refusal_accuracy(pairs: list[tuple[AgentAnswer, bool]]) -> float:
    """Fraction of (answer, should_refuse) pairs where refusal matches expectation."""
    if not pairs:
        return 0.0
    correct = sum(1 for ans, should in pairs if ans.refused == should)
    return round(correct / len(pairs), 4)


def evaluate_golden(agent: Agent, golden: list[dict], k: int = 3) -> dict:
    """Run the agent over a golden set and aggregate retrieval/answer metrics."""
    items = []
    refusal_pairs = []
    for entry in golden:
        ans = agent.run(entry["question"])
        if entry.get("unanswerable"):
            refusal_pairs.append((ans, True))
            r1 = mrr_val = None
            is_refusal_ok = ans.refused
            grounded = None
        else:
            refusal_pairs.append((ans, False))
            r1 = round(recall_at_k(ans, entry["doc_ids"], 1), 4)
            mrr_val = round(mrr(ans, entry["doc_ids"]), 4)
            is_refusal_ok = not ans.refused
            grounded = citation_groundedness(ans)
        items.append(
            {
                "id": entry["id"],
                "question": entry["question"],
                "answer": ans.answer,
                "citations": ans.citations,
                "refused": ans.refused,
                "recall_at_1": r1,
                "mrr": mrr_val,
                "groundedness": grounded,
                "correct_behaviour": is_refusal_ok,
            }
        )

    answerable = [i for i in items if i["recall_at_1"] is not None]
    grounded_vals = [i["groundedness"] for i in items if i["groundedness"] is not None]

    def mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "n_items": len(items),
        "n_answerable": len(answerable),
        "recall_at_1": mean([i["recall_at_1"] for i in answerable]),
        "mrr": mean([i["mrr"] for i in answerable]),
        "mean_groundedness": mean(grounded_vals),
        "refusal_accuracy": refusal_accuracy(refusal_pairs),
        "behaviour_accuracy": round(
            sum(1 for i in items if i["correct_behaviour"]) / len(items), 4
        ) if items else 0.0,
        "items": items,
    }
