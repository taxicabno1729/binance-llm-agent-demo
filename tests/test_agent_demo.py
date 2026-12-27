"""Tests for the offline Binance LLM agent demo."""

import json
import subprocess
import sys

from src.agent import REFUSAL, Agent, MockLLM
from src.evaluator import citation_groundedness, evaluate_golden, mrr, recall_at_k
from src.main import load_golden, main
from src.ragas_evaluator import answer_relevance, evaluate_ragas
from src.retriever import BM25Retriever, Document, build_default_retriever, tokenise


def make_retriever():
    docs = [
        Document("fees", "Fee discounts", "Paying fees with BNB can reduce trading fees."),
        Document("kyc", "KYC checks", "Identity verification is required for higher limits."),
        Document("api", "API limits", "The API returns HTTP 429 when rate limits are exceeded."),
    ]
    return BM25Retriever(docs)


def test_tokenise_drops_stopwords():
    assert tokenise("What is the capital of Mongolia?") == ["capital", "mongolia"]


def test_bm25_ranks_matching_document_first():
    hits = make_retriever().search("BNB trading fees", k=2)
    assert hits[0].doc.id == "fees"
    assert hits[0].rank == 1


def test_bm25_returns_no_hits_for_unrelated_query():
    assert make_retriever().search("sourdough starter recipe", k=3) == []


def test_agent_answers_with_citation():
    agent = Agent(make_retriever())
    ans = agent.run("How do BNB fees work?")
    assert not ans.refused
    assert ans.citations == ["fees"]
    assert "fees" in ans.answer.lower()


def test_agent_refuses_unknown_question():
    agent = Agent(make_retriever())
    ans = agent.run("What is the capital of Mongolia?")
    assert ans.refused
    assert ans.answer == REFUSAL
    assert ans.citations == []


def test_mock_llm_without_hits_returns_refusal():
    answer, citations = MockLLM().generate("anything", [])
    assert answer == REFUSAL
    assert citations == []


def test_groundedness_is_one_for_cited_excerpt():
    agent = Agent(make_retriever())
    ans = agent.run("BNB trading fees")
    assert citation_groundedness(ans) == 1.0


def test_recall_and_mrr_metrics():
    agent = Agent(make_retriever())
    ans = agent.run("BNB trading fees")
    assert recall_at_k(ans, ["fees"], 1) == 1.0
    assert recall_at_k(ans, ["kyc"], 1) == 0.0
    assert mrr(ans, ["fees"]) == 1.0
    assert mrr(ans, ["missing"]) == 0.0


def test_evaluate_golden_on_default_agent_scores_well():
    agent = Agent(build_default_retriever())
    golden = load_golden()
    report = evaluate_golden(agent, golden)
    assert report["n_items"] == 10
    assert report["recall_at_1"] >= 0.9
    assert report["mrr"] >= 0.9
    assert report["refusal_accuracy"] >= 0.9


def test_ragas_style_metrics_are_bounded():
    agent = Agent(build_default_retriever())
    report = evaluate_ragas(agent, load_golden())
    for key in ("context_recall", "faithfulness", "answer_relevance", "refusal_accuracy"):
        assert 0.0 <= report[key] <= 1.0


def test_answer_relevance_counts_question_terms():
    assert answer_relevance("BNB reduces trading fees", "How do BNB trading fees work?") > 0.5
    assert answer_relevance("nothing related here", "BNB trading fees") == 0.0


def test_cli_demo_runs_and_prints_citations(capsys):
    assert main(["--demo"]) == 0
    out = capsys.readouterr().out
    assert "citations:" in out
    assert "capital of Mongolia" in out


def test_cli_questions_mode(capsys):
    assert main(["--questions", "What is proof of reserves?"]) == 0
    out = capsys.readouterr().out
    assert "proof-of-reserves" in out


def test_cli_no_mode_returns_usage_error(capsys):
    assert main([]) == 2
    assert "No mode specified" in capsys.readouterr().out


def test_python_m_src_main_benchmark_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "--benchmark"],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["n_items"] == 10
    assert "recall_at_1" in report
