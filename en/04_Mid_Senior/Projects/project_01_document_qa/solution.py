"""
Project 01: Document Q&A System
==================================
Complete RAG pipeline for document question answering.
Works locally with sentence-transformers (no API key for basic mode).
"""

import os
import re
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================


@dataclass
class QAConfig:
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 400
    chunk_overlap: int = 50
    top_k: int = 5
    min_similarity: float = 0.25


# ============================================================================
# DOCUMENT LOADER
# ============================================================================


def load_documents(source: str | list[str]) -> list[dict]:
    """Load documents from files or raw text strings.

    Args:
        source: File path(s) or raw text string(s)

    Returns:
        List of {"text": ..., "metadata": {...}}
    """
    if isinstance(source, str):
        source = [source]

    documents = []
    for item in source:
        if os.path.isfile(item):
            with open(item, "r", encoding="utf-8") as f:
                text = f.read()
            documents.append({
                "text": text,
                "metadata": {
                    "source": os.path.basename(item),
                    "path": item,
                }
            })
        else:
            # Raw text
            documents.append({
                "text": item,
                "metadata": {"source": "direct_input"}
            })

    return documents


# ============================================================================
# CHUNKER
# ============================================================================


def chunk_document(text: str, metadata: dict,
                   chunk_size: int = 400, overlap: int = 50) -> list[dict]:
    """Split document into overlapping chunks."""
    # Split by paragraphs first
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current_chunk = ""
    current_start = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += ("\n\n" + para if current_chunk else para)
        else:
            if current_chunk:
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {
                        **metadata,
                        "chunk_index": len(chunks),
                    }
                })
            # Start new chunk with overlap
            if overlap > 0 and current_chunk:
                overlap_text = current_chunk[-overlap:]
                current_chunk = overlap_text + "\n\n" + para
            else:
                current_chunk = para

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append({
            "text": current_chunk.strip(),
            "metadata": {**metadata, "chunk_index": len(chunks)}
        })

    return chunks


# ============================================================================
# VECTOR STORE
# ============================================================================


class SimpleVectorStore:
    """In-memory vector store (no external dependencies beyond numpy)."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None

    def add(self, chunks: list[dict]):
        """Add chunks to the store."""
        texts = [c["text"] for c in chunks]
        new_embeddings = self.embedder.encode(texts, normalize_embeddings=True)

        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

    def search(self, query: str, k: int = 5, min_score: float = 0.0) -> list[dict]:
        """Search for relevant chunks."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                result = self.chunks[idx].copy()
                result["score"] = score
                results.append(result)

        return results

    @property
    def count(self) -> int:
        return len(self.chunks)


# ============================================================================
# ANSWER GENERATOR
# ============================================================================


def format_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """Format an extractive answer from retrieved chunks.
    (No LLM needed — uses the retrieved text directly.)
    """
    if not retrieved_chunks:
        return "I couldn't find any relevant information in the documents."

    answer_parts = [f"**Question:** {query}\n"]
    answer_parts.append("**Based on the documents, here's what I found:**\n")

    for i, chunk in enumerate(retrieved_chunks[:3], 1):
        source = chunk["metadata"].get("source", "Unknown")
        score = chunk.get("score", 0)
        answer_parts.append(
            f"\n**[{i}]** (Source: {source}, Relevance: {score:.2f})\n"
            f"{chunk['text'][:300]}{'...' if len(chunk['text']) > 300 else ''}\n"
        )

    return "\n".join(answer_parts)


# ============================================================================
# FULL PIPELINE
# ============================================================================


class DocumentQA:
    """Complete Document Q&A system."""

    def __init__(self, config: Optional[QAConfig] = None):
        self.config = config or QAConfig()
        self._setup()

    def _setup(self):
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(self.config.embedding_model)
        self.store = SimpleVectorStore(self.embedder)

    def ingest(self, sources: list[str]):
        """Ingest documents from files or raw text."""
        documents = load_documents(sources)

        all_chunks = []
        for doc in documents:
            chunks = chunk_document(
                doc["text"], doc["metadata"],
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
            )
            all_chunks.extend(chunks)

        self.store.add(all_chunks)
        print(f"Ingested {len(documents)} documents → {len(all_chunks)} chunks")

    def ask(self, question: str, k: Optional[int] = None) -> dict:
        """Ask a question and get an answer with sources."""
        k = k or self.config.top_k

        # Retrieve
        results = self.store.search(
            question, k=k, min_score=self.config.min_similarity
        )

        # Format answer
        answer = format_answer(question, results)

        return {
            "answer": answer,
            "sources": results,
            "num_sources": len(results),
        }

    def evaluate(self, test_questions: list[dict]) -> dict:
        """Evaluate the system on test questions.

        Args:
            test_questions: List of {"question": ..., "expected_keywords": [...]}
        """
        results = {"total": 0, "found": 0, "scores": []}

        for item in test_questions:
            question = item["question"]
            expected = item.get("expected_keywords", [])

            response = self.ask(question)
            answer_text = response["answer"].lower()

            # Check if expected keywords appear in the answer
            found = sum(1 for kw in expected if kw.lower() in answer_text)
            total = len(expected) if expected else 1
            score = found / total if total > 0 else 0

            results["total"] += 1
            results["found"] += 1 if score > 0.5 else 0
            results["scores"].append(score)

        results["accuracy"] = results["found"] / results["total"] if results["total"] else 0
        results["avg_score"] = np.mean(results["scores"]) if results["scores"] else 0
        return results


# ============================================================================
# DEMO
# ============================================================================


def main():
    """Run the Document Q&A demo."""
    print("=" * 60)
    print("DOCUMENT Q&A SYSTEM")
    print("=" * 60)

    # Sample documents (in a real system, these would be files)
    documents = [
        """Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval
with text generation. When a user asks a question, the system first retrieves relevant
documents from a knowledge base, then passes them as context to a language model to
generate an accurate answer.

The key components of a RAG system are:
1. Document processing and chunking
2. Embedding model for converting text to vectors
3. Vector database for storing and searching embeddings
4. Language model for generating answers

RAG is particularly useful when you need to answer questions about private or recent
data that wasn't in the model's training set.""",

        """Vector databases are specialized database systems designed to store, index, and search
high-dimensional vectors efficiently. Popular vector databases include:

- FAISS: Facebook AI Similarity Search, an open-source library
- ChromaDB: An open-source embedding database designed for AI applications
- Pinecone: A managed cloud vector database service
- Weaviate: An open-source vector search engine

Vector databases use approximate nearest neighbor (ANN) algorithms like HNSW
to enable fast similarity search even with millions of vectors.""",

        """Chunking strategies determine how documents are split into smaller pieces for embedding.
The main strategies are:

Fixed-size chunking: Split every N characters or tokens. Simple but may cut sentences.
Recursive chunking: Split by natural boundaries (paragraphs, sentences, words).
Semantic chunking: Split at topic boundaries using embedding similarity.

Key parameters:
- Chunk size: Typically 200-1000 tokens. Smaller = more precise, larger = more context.
- Chunk overlap: Usually 10-20% of chunk size to prevent losing context at boundaries.

The best strategy depends on your document type and use case.""",
    ]

    # Initialize and ingest
    qa = DocumentQA(QAConfig(chunk_size=300, chunk_overlap=40))
    qa.ingest(documents)

    # Ask questions
    questions = [
        "What is RAG and what are its key components?",
        "Which vector databases are available?",
        "What chunking strategies can I use?",
        "How do I choose the right chunk size?",
    ]

    for q in questions:
        print(f"\n{'─' * 50}")
        response = qa.ask(q, k=2)
        print(response["answer"])

    # Evaluate
    print(f"\n{'=' * 60}")
    print("EVALUATION")
    print("=" * 60)

    test_set = [
        {"question": "What is RAG?", "expected_keywords": ["retrieval", "generation", "context"]},
        {"question": "Name some vector databases", "expected_keywords": ["FAISS", "ChromaDB", "Pinecone"]},
        {"question": "What is chunking?", "expected_keywords": ["split", "documents", "embedding"]},
    ]

    eval_results = qa.evaluate(test_set)
    print(f"\n  Accuracy: {eval_results['accuracy']:.1%}")
    print(f"  Avg Score: {eval_results['avg_score']:.2f}")
    print(f"  Found: {eval_results['found']}/{eval_results['total']}")

    print("\n✓ Project complete!")


if __name__ == "__main__":
    main()


# ---
# Written by Mohamed Ali (AbuAli)
