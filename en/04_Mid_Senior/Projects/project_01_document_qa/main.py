"""
Project 01: Document Q&A System
==================================
Complete RAG system with ingestion, retrieval, generation, and evaluation.
"""

import os
import re
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ============================================================================
# CONFIGURATION
# ============================================================================


@dataclass
class Config:
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.25
    use_llm: bool = False  # Set True if you have OPENAI_API_KEY


# ============================================================================
# DOCUMENT PROCESSING
# ============================================================================


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50,
               metadata: Optional[dict] = None) -> list[Chunk]:
    """Recursively chunk text by paragraphs, then by sentences."""
    metadata = metadata or {}
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(Chunk(
                    text=current.strip(),
                    metadata={**metadata, "chunk_idx": len(chunks)},
                    chunk_id=f"chunk_{len(chunks):04d}",
                ))
            current = para

    if current.strip():
        chunks.append(Chunk(
            text=current.strip(),
            metadata={**metadata, "chunk_idx": len(chunks)},
            chunk_id=f"chunk_{len(chunks):04d}",
        ))

    return chunks


# ============================================================================
# VECTOR STORE
# ============================================================================


class VectorStore:
    """Simple in-memory vector store using numpy."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None

    def add(self, chunks: list[Chunk]):
        """Add chunks to the store."""
        texts = [c.text for c in chunks]
        new_embeddings = self.embedder.encode(texts, normalize_embeddings=True)

        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

    def search(self, query: str, k: int = 5, threshold: float = 0.0) -> list[dict]:
        """Semantic search."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb

        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            if scores[idx] >= threshold:
                results.append({
                    "chunk_id": self.chunks[idx].chunk_id,
                    "text": self.chunks[idx].text,
                    "metadata": self.chunks[idx].metadata,
                    "score": float(scores[idx]),
                })
        return results


# ============================================================================
# Q&A ENGINE
# ============================================================================


class DocumentQA:
    """Complete Document Q&A system."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(self.config.embedding_model)
        self.store = VectorStore(self.embedder)
        self.query_log: list[dict] = []

    def ingest(self, documents: list[dict]):
        """Ingest documents.

        Args:
            documents: list of {"text": str, "source": str}
        """
        all_chunks = []
        for doc in documents:
            chunks = chunk_text(
                doc["text"],
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
                metadata={"source": doc.get("source", "unknown")},
            )
            all_chunks.extend(chunks)

        self.store.add(all_chunks)
        print(f"Ingested {len(documents)} documents → {len(all_chunks)} chunks")

    def ask(self, question: str) -> dict:
        """Ask a question and get an answer with sources."""
        start_time = time.time()

        # Retrieve
        results = self.store.search(
            question,
            k=self.config.top_k,
            threshold=self.config.similarity_threshold,
        )

        if not results:
            return {
                "answer": "I couldn't find relevant information in the documents.",
                "sources": [],
                "latency_ms": (time.time() - start_time) * 1000,
            }

        # Generate answer
        if self.config.use_llm and os.environ.get("OPENAI_API_KEY"):
            answer = self._llm_generate(question, results)
        else:
            answer = self._extractive_answer(question, results)

        latency = (time.time() - start_time) * 1000

        response = {
            "answer": answer,
            "sources": [
                {"text": r["text"][:200], "source": r["metadata"].get("source", ""),
                 "score": r["score"]}
                for r in results[:3]
            ],
            "latency_ms": round(latency, 1),
            "chunks_retrieved": len(results),
        }

        self.query_log.append({"question": question, **response})
        return response

    def _extractive_answer(self, question: str, results: list[dict]) -> str:
        """Simple extractive answer (no LLM needed)."""
        top_chunk = results[0]
        source = top_chunk["metadata"].get("source", "document")
        return (
            f"Based on the documents (source: {source}, "
            f"relevance: {top_chunk['score']:.2f}):\n\n"
            f"{top_chunk['text']}"
        )

    def _llm_generate(self, question: str, results: list[dict]) -> str:
        """Generate answer using LLM."""
        from openai import OpenAI

        context = "\n\n---\n\n".join([
            f"[Source: {r['metadata'].get('source', 'unknown')}]\n{r['text']}"
            for r in results
        ])

        client = OpenAI()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": (
                    "Answer the question using ONLY the provided context. "
                    "Cite sources using [Source: X]. "
                    "If the answer isn't in the context, say so."
                )},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.1,
            max_tokens=300,
        )
        return response.choices[0].message.content


# ============================================================================
# EVALUATION
# ============================================================================


def evaluate_system(qa: DocumentQA, eval_data: list[dict]) -> dict:
    """Evaluate the Q&A system on a test set.

    Args:
        qa: DocumentQA instance
        eval_data: list of {"question": str, "expected_answer": str, "relevant_sources": list}
    """
    results = {
        "total": len(eval_data),
        "latencies": [],
        "retrieval_hits": 0,
        "answer_overlaps": [],
    }

    for item in eval_data:
        response = qa.ask(item["question"])
        results["latencies"].append(response["latency_ms"])

        # Check if relevant source was retrieved
        retrieved_sources = [s["source"] for s in response["sources"]]
        expected_sources = item.get("relevant_sources", [])
        if any(s in retrieved_sources for s in expected_sources):
            results["retrieval_hits"] += 1

        # Token overlap with expected answer
        gen_tokens = set(response["answer"].lower().split())
        exp_tokens = set(item["expected_answer"].lower().split())
        if exp_tokens:
            overlap = len(gen_tokens & exp_tokens) / len(exp_tokens)
            results["answer_overlaps"].append(overlap)

    # Aggregate
    return {
        "retrieval_accuracy": results["retrieval_hits"] / results["total"],
        "avg_answer_overlap": np.mean(results["answer_overlaps"]) if results["answer_overlaps"] else 0,
        "avg_latency_ms": np.mean(results["latencies"]),
        "p95_latency_ms": np.percentile(results["latencies"], 95),
    }


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("=" * 60)
    print("DOCUMENT Q&A SYSTEM")
    print("=" * 60)

    # Sample knowledge base
    documents = [
        {
            "text": """Retrieval-Augmented Generation (RAG) is an AI framework that enhances
large language model outputs by incorporating external knowledge sources. The process involves
three main steps: indexing documents into a searchable format, retrieving relevant documents
based on a query, and generating a response using the retrieved context.

RAG was introduced by Lewis et al. in 2020 and has become the standard approach for building
knowledge-grounded AI systems. Unlike fine-tuning, RAG allows models to access up-to-date
information without retraining.""",
            "source": "rag_overview"
        },
        {
            "text": """Vector databases are specialized systems designed to store, index, and query
high-dimensional vector embeddings. Popular options include FAISS (by Meta), ChromaDB,
Pinecone, Weaviate, and Qdrant.

Key considerations when choosing a vector database:
- Scale: How many vectors do you need to store?
- Latency: What response time do you need?
- Filtering: Do you need metadata-based filtering?
- Managed vs self-hosted: What's your ops capacity?
- Cost: Cloud-managed services charge per query and storage.""",
            "source": "vector_db_guide"
        },
        {
            "text": """Chunking strategies significantly impact RAG quality. The main approaches are:

1. Fixed-size chunking: Split every N characters. Simple but may cut mid-sentence.
2. Recursive chunking: Try splitting by paragraphs, then sentences, then characters.
3. Semantic chunking: Use embeddings to detect topic boundaries.
4. Document-structure: Respect headers, sections, and document hierarchy.

Best practices: Use 256-512 token chunks with 10-20% overlap. Always preserve
sentence boundaries. Include document metadata (title, section) in each chunk.""",
            "source": "chunking_guide"
        },
        {
            "text": """RAG evaluation requires measuring both retrieval and generation quality.

Retrieval metrics: Recall@K, Precision@K, MRR, nDCG
Generation metrics: Faithfulness, Relevance, Completeness

The RAGAS framework provides automated evaluation using LLM-as-judge.
Key insight: Always evaluate retrieval and generation separately to isolate issues.
A faithfulness score below 0.8 usually indicates hallucination problems.""",
            "source": "evaluation_guide"
        },
    ]

    # Build system
    qa = DocumentQA(Config(use_llm=False))
    qa.ingest(documents)

    # Ask questions
    print("\n--- Questions & Answers ---\n")
    questions = [
        "What is RAG and who introduced it?",
        "How should I choose a vector database?",
        "What are the best practices for chunking?",
        "How do I evaluate a RAG system?",
    ]

    for q in questions:
        result = qa.ask(q)
        print(f"Q: {q}")
        print(f"A: {result['answer'][:200]}...")
        print(f"   Latency: {result['latency_ms']:.0f}ms | Sources: {len(result['sources'])}")
        print()

    # Evaluate
    print("--- Evaluation ---\n")
    eval_data = [
        {
            "question": "What is RAG?",
            "expected_answer": "RAG is Retrieval-Augmented Generation, an AI framework that enhances LLM outputs with external knowledge",
            "relevant_sources": ["rag_overview"],
        },
        {
            "question": "What vector databases are available?",
            "expected_answer": "FAISS, ChromaDB, Pinecone, Weaviate, and Qdrant are popular vector databases",
            "relevant_sources": ["vector_db_guide"],
        },
        {
            "question": "What chunk size should I use?",
            "expected_answer": "Use 256-512 token chunks with 10-20% overlap",
            "relevant_sources": ["chunking_guide"],
        },
    ]

    metrics = evaluate_system(qa, eval_data)
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.3f}")

    print("\n✓ Project complete!")


if __name__ == "__main__":
    main()


# ---
# Written by Mohamed Ali (AbuAli)
