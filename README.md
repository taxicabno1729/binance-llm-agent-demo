# Binance LLM Agent Demo

A small, **offline and deterministic** retrieval-augmented QA demo using a
pure-Python BM25 retriever, an extractive mock "LLM" and a RAGAS-style
evaluator. It is a demonstration of the retrieval/agent/evaluation loop, not a
trained model and not a trading tool.

- No network calls, no API keys and no third-party runtime dependencies
- Answers cite the document they were drawn from and refuse when the corpus
  has no match
- A golden set of answerable and unanswerable questions measures retrieval
  (recall@1, MRR) and behaviour (refusal accuracy, groundedness)

## Quick Start

```bash
pip install -r requirements.txt    # only pytest, for the tests
python -m src.main --demo
python -m src.main --benchmark
python -m src.main --ragas
python -m src.main --questions "How can BNB reduce trading fees?"
pytest -q
```

## Project Structure

```
src/
├── main.py             # CLI entry point (--demo/--benchmark/--ragas/--questions)
├── corpus.py           # built-in demo corpus (8 short documents)
├── retriever.py        # pure-Python BM25 retriever
├── agent.py            # retrieve-then-answer agent + MockLLM
├── evaluator.py        # recall@k, MRR, groundedness, refusal accuracy
└── ragas_evaluator.py  # RAGAS-style metrics (faithfulness/relevance/recall)
data/
└── golden_set.json     # 8 answerable + 2 unanswerable questions
tests/
└── test_agent_demo.py  # pytest suite
```

## What is and is not implemented

Implemented: BM25 lexical retrieval, an extractive mock LLM, citation-based
answering with refusal on no match, golden-set evaluation and RAGAS-style
metrics.

Not implemented: SFT/DPO training, FAISS/sentence-transformer embeddings,
cross-encoder reranking and an external LLM call. Those were listed in an
earlier draft README but were never present in the code.

## Requirements

- Python 3.10+
- pytest (tests only)

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright notice in [NOTICE](NOTICE).
