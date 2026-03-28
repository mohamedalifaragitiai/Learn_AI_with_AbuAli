# Project 01: Document Q&A System

## Problem Statement

Build a production-quality document Q&A system that can:
1. Ingest PDF/text documents
2. Answer questions with source citations
3. Evaluate its own quality automatically

## Architecture

```mermaid
graph TD
    U[User] --> API[FastAPI Endpoint]
    API --> QT[Query Transformer]
    QT --> R[Retriever]
    R --> VDB[(ChromaDB)]
    R --> RR[Reranker]
    RR --> G[LLM Generator]
    G --> API

    D[Documents] --> L[Loader]
    L --> C[Chunker]
    C --> E[Embedder]
    E --> VDB
```

## Features

- PDF and text file ingestion
- Recursive chunking with metadata
- Hybrid search (BM25 + semantic)
- Source citation in answers
- Automated evaluation pipeline
- Cost tracking

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation |
| `README.md` | This file |

## How to Run

```bash
pip install -r ../../requirements.txt
export OPENAI_API_KEY=your_key_here  # Optional, works without it
python main.py
```

## Evaluation Targets

| Metric | Target |
|--------|--------|
| Retrieval Recall@5 | > 0.80 |
| Answer Faithfulness | > 0.85 |
| Answer Relevance | > 0.80 |
| Latency (p95) | < 3 seconds |

## Improvements to Try

1. Add PDF table extraction
2. Implement conversation memory (multi-turn Q&A)
3. Add streaming responses
4. Deploy as a Dockerized API
5. Add metadata filtering (date, source type)


---

*Written by **Mohamed Ali (AbuAli)***
