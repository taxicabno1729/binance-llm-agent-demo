#!/usr/bin/env python3
"""Binance LLM Agent Demo — offline RAG/agent CLI.

Modes:
  --demo        Answer a couple of sample questions with citations
  --benchmark   Evaluate retrieval + behaviour on the golden set
  --ragas       RAGAS-style metrics (faithfulness/relevance/context recall)
  --questions   Answer specific questions (e.g. --questions "how do BNB fees work?")
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.agent import Agent
from src.evaluator import evaluate_golden
from src.ragas_evaluator import evaluate_ragas
from src.retriever import build_default_retriever

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "data" / "golden_set.json"

DEMO_QUESTIONS = [
    "How can BNB reduce trading fees?",
    "What is proof of reserves?",
    "What is the capital of Mongolia?",
]


def load_golden(path: Path | None = None) -> list[dict]:
    data = json.loads((path or GOLDEN_PATH).read_text())
    return data["items"]


def _print_answer(agent: Agent, question: str) -> None:
    ans = agent.run(question)
    print(f"Q: {question}")
    print(f"A: {ans.answer}")
    if ans.citations:
        print(f"   citations: {', '.join(ans.citations)}")
    else:
        print("   (refused: no supporting document found)")
    print()


def demo_mode() -> int:
    agent = Agent(build_default_retriever())
    for q in DEMO_QUESTIONS:
        _print_answer(agent, q)
    return 0


def benchmark_mode() -> int:
    agent = Agent(build_default_retriever())
    report = evaluate_golden(agent, load_golden())
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))
    return 0


def ragas_mode() -> int:
    agent = Agent(build_default_retriever())
    report = evaluate_ragas(agent, load_golden())
    print(json.dumps(report, indent=2))
    return 0


def questions_mode(questions: list[str]) -> int:
    agent = Agent(build_default_retriever())
    for q in questions:
        _print_answer(agent, q)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Binance LLM Agent Demo")
    parser.add_argument("--demo", action="store_true", help="Run demo mode")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode")
    parser.add_argument("--ragas", action="store_true", help="Run RAGAS style metrics")
    parser.add_argument("--questions", nargs="+", help="Answer specific questions")
    args = parser.parse_args(argv)

    if args.demo:
        return demo_mode()
    if args.benchmark:
        return benchmark_mode()
    if args.ragas:
        return ragas_mode()
    if args.questions:
        return questions_mode(args.questions)
    print("No mode specified. Use --demo, --benchmark, or --ragas")
    print("Run 'python -m src.main --help' for usage")
    return 2


if __name__ == "__main__":
    sys.exit(main())
