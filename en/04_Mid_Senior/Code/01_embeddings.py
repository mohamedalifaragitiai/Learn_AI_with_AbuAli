"""
Embeddings for RAG Systems
============================
Embedding models, similarity search, and practical patterns.
"""

import numpy as np
from typing import Optional

# ============================================================================
# 1. EMBEDDING WITH SENTENCE-TRANSFORMERS (Free, Local)
# ============================================================================


class LocalEmbedder:
    """Embed text using sentence-transformers (runs locally, no API key needed)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Loaded {model_name} (dim={self.dimension})")

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed a list of texts into vectors."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,  # Unit vectors for cosine similarity
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query."""
        return self.embed([query])[0]


# ============================================================================
# 2. EMBEDDING WITH OPENAI API
# ============================================================================


class OpenAIEmbedder:
    """Embed text using OpenAI's API."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def embed(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        """Embed texts in batches (API has limits)."""
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        return np.array(all_embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]


# ============================================================================
# 3. SIMILARITY FUNCTIONS
# ============================================================================


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def batch_cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Compute similarity between a query and all corpus vectors.

    Args:
        query: (d,) query vector
        corpus: (n, d) corpus matrix

    Returns:
        (n,) similarity scores
    """
    # If embeddings are normalized, cosine = dot product
    return corpus @ query


def top_k_similar(query: np.ndarray, corpus: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Find top-K most similar vectors.

    Returns:
        List of (index, similarity_score) tuples, sorted by score descending.
    """
    scores = batch_cosine_similarity(query, corpus)
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


# ============================================================================
# 4. PRACTICAL DEMO
# ============================================================================


def demo_semantic_search():
    """Demonstrate semantic search with sentence-transformers."""
    print("=" * 60)
    print("SEMANTIC SEARCH DEMO")
    print("=" * 60)

    # Knowledge base
    documents = [
        "Python is a high-level programming language used in data science and AI.",
        "Machine learning models learn patterns from data to make predictions.",
        "RAG combines retrieval with LLM generation for accurate answers.",
        "Vector databases store embeddings for fast similarity search.",
        "Neural networks consist of layers of interconnected nodes.",
        "Docker containers package applications with their dependencies.",
        "Kubernetes orchestrates container deployment and scaling.",
        "PostgreSQL is a powerful open-source relational database.",
        "FastAPI is a modern Python web framework for building APIs.",
        "Transformers use self-attention to process sequential data in parallel.",
    ]

    # Embed all documents
    embedder = LocalEmbedder()
    doc_embeddings = embedder.embed(documents)
    print(f"\nEmbedded {len(documents)} documents (shape: {doc_embeddings.shape})")

    # Search
    queries = [
        "How do I build an AI application?",
        "What is the best way to store data?",
        "How does retrieval augmented generation work?",
    ]

    for query in queries:
        query_embedding = embedder.embed_query(query)
        results = top_k_similar(query_embedding, doc_embeddings, k=3)

        print(f"\n  Query: '{query}'")
        for rank, (idx, score) in enumerate(results, 1):
            print(f"    #{rank} (score={score:.3f}): {documents[idx]}")


# ============================================================================
# 5. EMBEDDING CACHE (Production pattern)
# ============================================================================


class EmbeddingCache:
    """Cache embeddings to avoid recomputation.
    Critical for production — saves cost and latency.
    """

    def __init__(self, embedder, cache_path: Optional[str] = None):
        self.embedder = embedder
        self._cache: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed with caching. Only computes uncached embeddings."""
        results = np.zeros((len(texts), self.embedder.dimension))
        uncached_indices = []
        uncached_texts = []

        for i, text in enumerate(texts):
            if text in self._cache:
                results[i] = self._cache[text]
                self.hits += 1
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)
                self.misses += 1

        if uncached_texts:
            new_embeddings = self.embedder.embed(uncached_texts)
            for j, idx in enumerate(uncached_indices):
                results[idx] = new_embeddings[j]
                self._cache[texts[idx]] = new_embeddings[j]

        return results

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    demo_semantic_search()


# ---
# Written by Mohamed Ali (AbuAli)
