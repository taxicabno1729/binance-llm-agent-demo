# Binance LLM Agent Demo

Minimal LLM + RAG + Agent demo matching Binance Top Talent spec:
- Hands-on LLM work (SFT/DPO/RAG)
- Hybrid retrieval (FAISS + BM25) with optional cross-encoder reranker
- LangGraph agentic loop
- RAGAS-style evaluation
- Mock LLM for offline reproducibility

## Quick Start

```bash
pip install -r requirements.txt
python -m src.main --demo
python -m src.main --benchmark
python -m src.main --ragas
```

## Project Structure

```
src/
├── main.py          # CLI entry point
├── agent.py         # LangGraph agent
├── retriever.py     # FAISS + BM25 + RRF + CrossEncoderReranker
├── evaluator.py     # Metrics
└── ragas_evaluator.py  # RAGAS evaluation
notebooks/
└── demo.ipynb       # Jupyter demo
```

## Requirements

- Python 3.10+
- langchain, langgraph, faiss-cpu, sentence-transformers
- (Optional) mlx for Apple Silicon

## License

MIT