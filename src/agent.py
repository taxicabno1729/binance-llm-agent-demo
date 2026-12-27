"""Deterministic offline agent loop with a mock LLM.

No external LLM calls: the "LLM" composes an extractive answer from retrieved
passages and cites the documents it used. This keeps the demo reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.retriever import BM25Retriever, Hit

REFUSAL = "I do not know based on the demo corpus."


@dataclass
class AgentAnswer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    hits: list[Hit] = field(default_factory=list)


class MockLLM:
    """Deterministic extractive 'LLM': picks the best sentence(s) from hits."""

    def generate(self, question: str, hits: list[Hit]) -> tuple[str, list[str]]:
        if not hits:
            return REFUSAL, []
        top = hits[0].doc
        # Return the title sentence plus a short excerpt from the top document.
        excerpt = top.text.split(". ")[0].strip()
        if not excerpt.endswith("."):
            excerpt += "."
        answer = f"{top.title}: {excerpt}"
        return answer, [top.id]


class Agent:
    """Simple retrieve-then-answer agent with a bounded loop."""

    def __init__(self, retriever: BM25Retriever, llm: MockLLM | None = None, k: int = 3):
        self.retriever = retriever
        self.llm = llm or MockLLM()
        self.k = k

    def run(self, question: str) -> AgentAnswer:
        hits = self.retriever.search(question, k=self.k)
        answer, citations = self.llm.generate(question, hits)
        refused = answer == REFUSAL
        return AgentAnswer(
            question=question,
            answer=answer,
            citations=[] if refused else citations,
            refused=refused,
            hits=hits,
        )
