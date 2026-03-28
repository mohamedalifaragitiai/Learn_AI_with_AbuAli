"""
Vector Databases for RAG
=========================
FAISS and ChromaDB — the two most common choices for RAG systems.
"""

import numpy as np
from typing import Optional

# ============================================================================
# 1. FAISS — Fast, In-Memory Vector Search
# ============================================================================


class FAISSVectorStore:
    """FAISS-based vector store. Best for: prototyping, single-machine, speed."""

    def __init__(self, dimension: int):
        import faiss
        self.dimension = dimension
        # L2 (Euclidean) index — most common
        self.index = faiss.IndexFlatIP(dimension)  # IP = inner product (cosine if normalized)
        self.documents: list[dict] = []

    def add(self, embeddings: np.ndarray, documents: list[dict]):
        """Add documents with their embeddings.

        Args:
            embeddings: (n, d) normalized float32 vectors
            documents: list of {"text": ..., "metadata": ...} dicts
        """
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)

        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[dict]:
        """Search for top-K similar documents.

        Returns:
            List of {"text": ..., "metadata": ..., "score": ...}
        """
        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )
        # Normalize query
        query = query / (np.linalg.norm(query) + 1e-8)

        scores, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                result = self.documents[idx].copy()
                result["score"] = float(score)
                results.append(result)

        return results

    def save(self, path: str):
        """Persist index to disk."""
        import faiss
        import json
        faiss.write_index(self.index, f"{path}.index")
        with open(f"{path}.docs.json", "w") as f:
            json.dump(self.documents, f)

    def load(self, path: str):
        """Load index from disk."""
        import faiss
        import json
        self.index = faiss.read_index(f"{path}.index")
        with open(f"{path}.docs.json") as f:
            self.documents = json.load(f)


# ============================================================================
# 2. CHROMADB — Embedded Database with Metadata Filtering
# ============================================================================


class ChromaVectorStore:
    """ChromaDB-based vector store. Best for: development, metadata filtering."""

    def __init__(self, collection_name: str = "documents",
                 persist_directory: Optional[str] = None):
        import chromadb

        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def add(self, texts: list[str], embeddings: np.ndarray,
            metadatas: Optional[list[dict]] = None, ids: Optional[list[str]] = None):
        """Add documents with embeddings and metadata."""
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(texts))]
        if metadatas is None:
            metadatas = [{}] * len(texts)

        self.collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            ids=ids,
        )

    def search(self, query_embedding: np.ndarray, k: int = 5,
               where: Optional[dict] = None) -> list[dict]:
        """Search with optional metadata filtering.

        Args:
            query_embedding: Query vector
            k: Number of results
            where: Metadata filter, e.g. {"source": "api_docs"}

        Returns:
            List of results with text, metadata, and distance
        """
        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": k,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else None,
            })
        return output

    @property
    def count(self) -> int:
        return self.collection.count()


# ============================================================================
# 3. DEMO
# ============================================================================


def demo_vector_stores():
    """Compare FAISS and ChromaDB with the same data."""
    from sentence_transformers import SentenceTransformer

    print("=" * 60)
    print("VECTOR DATABASE DEMO")
    print("=" * 60)

    # Sample documents with metadata
    documents = [
        {"text": "Python is the most popular language for machine learning.",
         "metadata": {"source": "programming", "year": 2024}},
        {"text": "TensorFlow and PyTorch are the leading deep learning frameworks.",
         "metadata": {"source": "ml_tools", "year": 2024}},
        {"text": "RAG improves LLM accuracy by providing relevant context.",
         "metadata": {"source": "llm", "year": 2024}},
        {"text": "Vector databases enable fast similarity search over embeddings.",
         "metadata": {"source": "infrastructure", "year": 2024}},
        {"text": "Fine-tuning adapts a pre-trained model to a specific domain.",
         "metadata": {"source": "llm", "year": 2023}},
        {"text": "FAISS is Facebook's library for efficient similarity search.",
         "metadata": {"source": "infrastructure", "year": 2023}},
        {"text": "Prompt engineering is the art of crafting effective LLM inputs.",
         "metadata": {"source": "llm", "year": 2024}},
        {"text": "Kubernetes manages containerized application deployment at scale.",
         "metadata": {"source": "infrastructure", "year": 2023}},
    ]

    # Embed
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [d["text"] for d in documents]
    embeddings = model.encode(texts, normalize_embeddings=True)
    dimension = embeddings.shape[1]

    query = "How can I make LLM responses more accurate?"
    query_embedding = model.encode([query], normalize_embeddings=True)[0]

    # --- FAISS ---
    print("\n--- FAISS Results ---")
    faiss_store = FAISSVectorStore(dimension)
    faiss_store.add(embeddings, documents)
    faiss_results = faiss_store.search(query_embedding, k=3)
    for r in faiss_results:
        print(f"  [{r['score']:.3f}] {r['text']}")

    # --- ChromaDB ---
    print("\n--- ChromaDB Results (all) ---")
    chroma_store = ChromaVectorStore("demo")
    chroma_store.add(
        texts=texts,
        embeddings=embeddings,
        metadatas=[d["metadata"] for d in documents],
    )
    chroma_results = chroma_store.search(query_embedding, k=3)
    for r in chroma_results:
        print(f"  [{r['distance']:.3f}] {r['text']}")

    # ChromaDB with metadata filter
    print("\n--- ChromaDB Results (filtered: source=llm) ---")
    filtered_results = chroma_store.search(
        query_embedding, k=3, where={"source": "llm"}
    )
    for r in filtered_results:
        print(f"  [{r['distance']:.3f}] {r['text']}")
        print(f"    Metadata: {r['metadata']}")


if __name__ == "__main__":
    demo_vector_stores()


# ---
# Written by Mohamed Ali (AbuAli)
