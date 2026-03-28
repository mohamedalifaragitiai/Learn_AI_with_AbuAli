# Project 02: Multi-Source Enterprise Knowledge Base

## Problem Statement

Build a knowledge base that can:
1. Ingest documents from multiple sources (PDF, Markdown, web)
2. Handle multiple document collections with metadata filtering
3. Route queries to the right collection
4. Provide answers with confidence scores and source citations

## Architecture

```mermaid
graph TD
    U[User Query] --> QR{Query Router}
    QR --> |Technical| TC[(Tech Docs Collection)]
    QR --> |Policy| PC[(Policy Collection)]
    QR --> |General| GC[(General Collection)]

    TC --> M[Merge & Rerank]
    PC --> M
    GC --> M
    M --> LLM[Generator]
    LLM --> R[Response + Sources + Confidence]

    subgraph Ingestion
        PDF[PDFs] --> P[Processor]
        MD[Markdown] --> P
        WEB[Web Pages] --> P
        P --> E[Embed]
        E --> TC
        E --> PC
        E --> GC
    end
```

## Key Concepts Demonstrated

- Multi-collection vector store architecture
- Query routing by topic
- Confidence-based response (high/medium/low)
- Source tracking across collections
- Metadata filtering (date, author, doc type)

## Implementation

See `main.py` for the complete implementation.

## Improvements to Try

1. Add web scraping for live documentation
2. Implement incremental indexing (only re-embed changed docs)
3. Add conversation history for follow-up questions
4. Build a Streamlit or Gradio UI
5. Add admin dashboard for monitoring query patterns


---

*Written by **Mohamed Ali (AbuAli)***
