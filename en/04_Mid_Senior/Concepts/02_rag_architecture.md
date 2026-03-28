# RAG Architecture

## What is RAG?

Retrieval-Augmented Generation (RAG) enhances LLM responses by providing relevant external knowledge at inference time. Instead of relying solely on training data, the model receives retrieved context alongside the user's question.

```mermaid
graph LR
    A[User Query] --> B[Embed Query]
    B --> C[Vector Search]
    C --> D[Retrieve Top-K Docs]
    D --> E[Build Prompt]
    E --> F[LLM Generation]
    F --> G[Response]

    H[Documents] --> I[Chunk]
    I --> J[Embed Chunks]
    J --> K[(Vector DB)]
    C --> K
```

---

## Why RAG?

| Problem | How RAG Solves It |
|---------|-------------------|
| Knowledge cutoff | Retrieve current information |
| Hallucination | Ground responses in real documents |
| Domain specificity | Use your own proprietary data |
| Auditability | Show source documents for each answer |
| Cost | Cheaper than fine-tuning for knowledge injection |

---

## RAG Pipeline Components

### 1. Document Ingestion

```
Raw Documents → Load → Clean → Chunk → Embed → Store
```

**Loading:** PDF, HTML, Markdown, DOCX, databases, APIs
**Cleaning:** Remove headers/footers, normalize whitespace, extract metadata

### 2. Chunking Strategies

| Strategy | How it works | Best for |
|----------|-------------|----------|
| **Fixed-size** | Split every N characters/tokens | Simple, predictable |
| **Recursive** | Split by paragraphs → sentences → words | General purpose |
| **Semantic** | Split at topic boundaries | Technical documents |
| **Document-based** | Respect document structure (headers, sections) | Structured content |

**Critical parameters:**
- **Chunk size:** 256-1024 tokens (experiment!)
- **Chunk overlap:** 10-20% of chunk size (prevents context loss at boundaries)

### 3. Embedding

Convert each chunk to a vector:
```
"RAG combines retrieval with generation..." → [0.12, -0.34, ..., 0.56]
```

### 4. Vector Storage

Store embeddings + metadata + original text for fast similarity search.

### 5. Retrieval

Given a query:
1. Embed the query
2. Find top-K similar chunks via vector search
3. Optionally rerank results
4. Return relevant chunks with metadata

### 6. Generation

Build a prompt with retrieved context and send to LLM:
```
System: Answer based on the provided context. If the context doesn't
contain the answer, say "I don't know."

Context:
{chunk_1}
{chunk_2}
{chunk_3}

Question: {user_query}
```

---

## Design Patterns

### Naive RAG
Query → Embed → Retrieve → Generate
- Simple, works for many cases
- Problems: poor retrieval quality, no query understanding

### Advanced RAG
Query → Transform → Embed → Retrieve → Rerank → Generate
- Query expansion/rewriting
- Hybrid search (keyword + semantic)
- Cross-encoder reranking
- Significantly better quality

### Modular RAG
Pluggable components with routing:
```mermaid
graph TD
    Q[Query] --> R{Router}
    R --> |Simple| A[Direct LLM]
    R --> |Factual| B[RAG Pipeline]
    R --> |Complex| C[Multi-step RAG]
    R --> |Structured| D[SQL/API Query]
```

---

## Vector Database Selection Guide

| Database | Type | Scaling | Best For |
|----------|------|---------|----------|
| **FAISS** | Library (in-memory) | Single machine | Prototyping, <1M vectors |
| **ChromaDB** | Embedded DB | Single machine | Development, small-medium apps |
| **Pinecone** | Managed cloud | Horizontal | Production, large scale |
| **Weaviate** | Self-hosted/cloud | Horizontal | Multi-modal, GraphQL |
| **Qdrant** | Self-hosted/cloud | Horizontal | High-performance, filtering |
| **pgvector** | Postgres extension | Vertical | Already using PostgreSQL |

**Decision flow:**
1. Prototyping? → FAISS or Chroma
2. Production + managed? → Pinecone
3. Production + self-hosted? → Qdrant or Weaviate
4. Already on PostgreSQL? → pgvector

---

## Key Metrics

### Retrieval Quality
- **Recall@K:** What fraction of relevant docs are in top-K?
- **MRR (Mean Reciprocal Rank):** How high is the first relevant result?
- **nDCG:** Accounts for position-weighted relevance

### Generation Quality
- **Faithfulness:** Does the answer only use info from retrieved context?
- **Relevance:** Does the answer address the question?
- **Completeness:** Does it cover all relevant aspects?

### System Performance
- **Latency:** End-to-end response time (target: <3s for interactive)
- **Cost per query:** Embedding + retrieval + generation cost
- **Throughput:** Queries per second


---

*Written by **Mohamed Ali (AbuAli)***
