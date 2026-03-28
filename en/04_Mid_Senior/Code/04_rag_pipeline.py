"""
RAG Pipeline — End-to-End
===========================
Complete retrieval-augmented generation pipeline.
"""

import os
import numpy as np
from dataclasses import dataclass
from typing import Optional

# ============================================================================
# 1. RAG CONFIGURATION
# ============================================================================


@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline."""
    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.3

    # Generation
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 500

    # System
    system_prompt: str = """You are a precise question-answering assistant.
Answer the question using ONLY the provided context.
If the context doesn't contain the answer, say "I couldn't find this information in the provided documents."
Always cite the source when possible."""


# ============================================================================
# 2. RAG PIPELINE
# ============================================================================


class RAGPipeline:
    """Production-ready RAG pipeline.

    Usage:
        rag = RAGPipeline(config)
        rag.ingest(documents)
        answer = rag.query("What is machine learning?")
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self._setup_components()

    def _setup_components(self):
        """Initialize embedding model and vector store."""
        from sentence_transformers import SentenceTransformer
        import chromadb

        # Embedding model
        self.embedder = SentenceTransformer(self.config.embedding_model)
        self.dimension = self.embedder.get_sentence_embedding_dimension()

        # Vector store
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(
            name="rag_docs",
            metadata={"hnsw:space": "cosine"}
        )

        # Track ingested docs
        self._doc_count = 0

    def ingest(self, texts: list[str], metadatas: Optional[list[dict]] = None):
        """Ingest documents into the pipeline.

        Args:
            texts: Raw document texts
            metadatas: Optional metadata for each document
        """
        from document_processing import RecursiveChunker, Document, DocumentProcessor

        # Create Document objects
        documents = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {"source": f"doc_{i}"}
            documents.append(Document(text=text, metadata=meta))

        # Process (clean + chunk)
        processor = DocumentProcessor(
            chunker=RecursiveChunker(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
        )
        chunks = processor.process(documents)

        if not chunks:
            print("Warning: No chunks generated from input documents")
            return

        # Embed chunks
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(
            chunk_texts, normalize_embeddings=True
        )

        # Store in vector DB
        ids = [f"chunk_{self._doc_count + i}" for i in range(len(chunks))]
        chunk_metadatas = [c.metadata for c in chunks]

        self.collection.add(
            documents=chunk_texts,
            embeddings=embeddings.tolist(),
            metadatas=chunk_metadatas,
            ids=ids,
        )

        self._doc_count += len(chunks)
        print(f"Ingested {len(chunks)} chunks from {len(texts)} documents")

    def retrieve(self, query: str, k: Optional[int] = None) -> list[dict]:
        """Retrieve relevant chunks for a query.

        Returns:
            List of {"text": ..., "metadata": ..., "score": ...}
        """
        k = k or self.config.top_k

        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        )[0]

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
        )

        retrieved = []
        for i in range(len(results["ids"][0])):
            score = 1 - results["distances"][0][i]  # Convert distance to similarity
            if score >= self.config.similarity_threshold:
                retrieved.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": score,
                })

        return retrieved

    def _build_prompt(self, query: str, context_docs: list[dict]) -> list[dict]:
        """Build the LLM prompt with retrieved context."""
        # Format context
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            source = doc["metadata"].get("source", "Unknown")
            section = doc["metadata"].get("section", "")
            source_info = f"[Source: {source}"
            if section:
                source_info += f" > {section}"
            source_info += f", Relevance: {doc['score']:.2f}]"

            context_parts.append(f"{source_info}\n{doc['text']}")

        context = "\n\n---\n\n".join(context_parts)

        return [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]

    def generate(self, query: str, context_docs: list[dict]) -> str:
        """Generate an answer using the LLM."""
        from openai import OpenAI

        messages = self._build_prompt(query, context_docs)

        client = OpenAI()
        response = client.chat.completions.create(
            model=self.config.llm_model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        return response.choices[0].message.content

    def query(self, question: str, return_sources: bool = False) -> dict:
        """Full RAG pipeline: retrieve + generate.

        Args:
            question: User's question
            return_sources: Whether to include source docs in response

        Returns:
            {"answer": str, "sources": list[dict] (optional)}
        """
        # Retrieve
        context_docs = self.retrieve(question)

        if not context_docs:
            return {
                "answer": "I couldn't find any relevant information in the documents.",
                "sources": [],
            }

        # Generate
        answer = self.generate(question, context_docs)

        result = {"answer": answer}
        if return_sources:
            result["sources"] = context_docs

        return result


# ============================================================================
# 3. SIMPLE RAG (No external API needed)
# ============================================================================


class SimpleRAG:
    """RAG pipeline that works without an LLM API.
    Uses extractive approach — returns relevant chunks directly.
    Great for learning and testing.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.chunks: list[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadatas: list[dict] = []

    def ingest(self, texts: list[str], metadatas: Optional[list[dict]] = None):
        """Add documents (simple whole-text storage)."""
        self.chunks.extend(texts)
        self.metadatas.extend(metadatas or [{}] * len(texts))
        self.embeddings = self.model.encode(
            self.chunks, normalize_embeddings=True
        )
        print(f"Indexed {len(self.chunks)} documents")

    def query(self, question: str, k: int = 3) -> list[dict]:
        """Find most relevant chunks."""
        if self.embeddings is None:
            return []

        q_emb = self.model.encode([question], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb
        top_idx = np.argsort(scores)[::-1][:k]

        return [
            {
                "text": self.chunks[i],
                "score": float(scores[i]),
                "metadata": self.metadatas[i],
            }
            for i in top_idx
        ]


# ============================================================================
# 4. DEMO
# ============================================================================


def demo_simple_rag():
    """Demo with SimpleRAG (no API key needed)."""
    print("=" * 60)
    print("SIMPLE RAG DEMO")
    print("=" * 60)

    # Knowledge base
    documents = [
        "RAG stands for Retrieval-Augmented Generation. It combines information retrieval with text generation to produce more accurate and grounded responses.",
        "Vector databases like FAISS and ChromaDB store document embeddings for fast similarity search. They are a core component of RAG systems.",
        "Chunking is the process of splitting documents into smaller pieces for embedding. Common strategies include fixed-size, recursive, and semantic chunking.",
        "Prompt engineering for RAG involves structuring the system prompt, context, and query to get the best answers from the LLM.",
        "RAG evaluation measures both retrieval quality (recall, MRR) and generation quality (faithfulness, relevance, completeness).",
        "The main advantage of RAG over fine-tuning is that RAG can use up-to-date information without retraining the model.",
        "Hybrid search combines keyword-based search (like BM25) with semantic search for better retrieval results.",
        "Reranking uses a cross-encoder model to re-score retrieved documents, often improving precision significantly.",
    ]

    metadatas = [
        {"topic": "rag_basics"},
        {"topic": "vector_db"},
        {"topic": "chunking"},
        {"topic": "prompting"},
        {"topic": "evaluation"},
        {"topic": "rag_vs_finetuning"},
        {"topic": "hybrid_search"},
        {"topic": "reranking"},
    ]

    # Build index
    rag = SimpleRAG()
    rag.ingest(documents, metadatas)

    # Query
    queries = [
        "What is RAG and how does it work?",
        "How should I split my documents?",
        "How do I measure if my RAG system is working well?",
    ]

    for query in queries:
        print(f"\n  Q: {query}")
        results = rag.query(query, k=2)
        for r in results:
            print(f"    [{r['score']:.3f}] ({r['metadata']['topic']}) {r['text'][:100]}...")


if __name__ == "__main__":
    demo_simple_rag()


# ---
# Written by Mohamed Ali (AbuAli)
