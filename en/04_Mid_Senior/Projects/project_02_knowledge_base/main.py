"""
Project 02: Multi-Source Enterprise Knowledge Base
=====================================================
Multi-collection RAG with query routing and confidence scoring.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ============================================================================
# CONFIGURATION
# ============================================================================


@dataclass
class KBConfig:
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 400
    top_k: int = 5
    confidence_thresholds: dict = field(default_factory=lambda: {
        "high": 0.6,
        "medium": 0.4,
        "low": 0.2,
    })


# ============================================================================
# MULTI-COLLECTION STORE
# ============================================================================


class Collection:
    """A named collection of documents with embeddings."""

    def __init__(self, name: str, description: str, embedder):
        self.name = name
        self.description = description
        self.embedder = embedder
        self.chunks: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None

    def add(self, texts: list[str], metadatas: Optional[list[dict]] = None):
        metadatas = metadatas or [{}] * len(texts)
        new_embeddings = self.embedder.encode(texts, normalize_embeddings=True)

        for text, meta in zip(texts, metadatas):
            self.chunks.append({"text": text, "metadata": {**meta, "collection": self.name}})

        self.embeddings = (
            np.vstack([self.embeddings, new_embeddings])
            if self.embeddings is not None else new_embeddings
        )

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[dict]:
        if self.embeddings is None:
            return []

        scores = self.embeddings @ query_embedding
        top_idx = np.argsort(scores)[::-1][:k]

        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in top_idx if scores[i] > 0.1
        ]


# ============================================================================
# QUERY ROUTER
# ============================================================================


class QueryRouter:
    """Route queries to the most relevant collection(s)."""

    def __init__(self, collections: dict[str, Collection], embedder):
        self.collections = collections
        self.embedder = embedder

        # Embed collection descriptions for routing
        descs = [c.description for c in collections.values()]
        self.desc_embeddings = embedder.encode(descs, normalize_embeddings=True)
        self.collection_names = list(collections.keys())

    def route(self, query: str, top_k: int = 2) -> list[str]:
        """Determine which collections to search."""
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.desc_embeddings @ q_emb

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [self.collection_names[i] for i in top_idx if scores[i] > 0.2]


# ============================================================================
# KNOWLEDGE BASE
# ============================================================================


class KnowledgeBase:
    """Multi-source knowledge base with routing and confidence."""

    def __init__(self, config: Optional[KBConfig] = None):
        self.config = config or KBConfig()

        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(self.config.embedding_model)

        self.collections: dict[str, Collection] = {}
        self.router: Optional[QueryRouter] = None

    def create_collection(self, name: str, description: str) -> Collection:
        """Create a new document collection."""
        collection = Collection(name, description, self.embedder)
        self.collections[name] = collection
        return collection

    def build_router(self):
        """Build the query router (call after adding all collections)."""
        self.router = QueryRouter(self.collections, self.embedder)

    def ingest(self, collection_name: str, documents: list[dict]):
        """Ingest documents into a specific collection."""
        if collection_name not in self.collections:
            raise ValueError(f"Collection '{collection_name}' not found")

        collection = self.collections[collection_name]

        # Simple chunking
        all_texts, all_metas = [], []
        for doc in documents:
            text = doc["text"]
            meta = {k: v for k, v in doc.items() if k != "text"}
            # Split by paragraphs
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

            current_chunk = ""
            for para in paragraphs:
                if len(current_chunk) + len(para) <= self.config.chunk_size:
                    current_chunk = f"{current_chunk}\n\n{para}" if current_chunk else para
                else:
                    if current_chunk:
                        all_texts.append(current_chunk)
                        all_metas.append(meta)
                    current_chunk = para
            if current_chunk:
                all_texts.append(current_chunk)
                all_metas.append(meta)

        collection.add(all_texts, all_metas)
        print(f"  [{collection_name}] Added {len(all_texts)} chunks from {len(documents)} documents")

    def query(self, question: str) -> dict:
        """Query the knowledge base with automatic routing."""
        if not self.router:
            self.build_router()

        # Route to relevant collections
        target_collections = self.router.route(question)

        if not target_collections:
            target_collections = list(self.collections.keys())

        # Search across collections
        q_emb = self.embedder.encode([question], normalize_embeddings=True)[0]
        all_results = []

        for coll_name in target_collections:
            results = self.collections[coll_name].search(q_emb, k=self.config.top_k)
            all_results.extend(results)

        # Sort by score across collections
        all_results.sort(key=lambda x: x["score"], reverse=True)
        top_results = all_results[:self.config.top_k]

        # Determine confidence
        if not top_results:
            confidence = "none"
        else:
            max_score = top_results[0]["score"]
            thresholds = self.config.confidence_thresholds
            if max_score >= thresholds["high"]:
                confidence = "high"
            elif max_score >= thresholds["medium"]:
                confidence = "medium"
            elif max_score >= thresholds["low"]:
                confidence = "low"
            else:
                confidence = "very_low"

        return {
            "answer": top_results[0]["text"] if top_results else "No relevant information found.",
            "confidence": confidence,
            "collections_searched": target_collections,
            "sources": [
                {
                    "text": r["text"][:150] + "...",
                    "collection": r["metadata"].get("collection", ""),
                    "source": r["metadata"].get("source", ""),
                    "score": round(r["score"], 3),
                }
                for r in top_results[:3]
            ],
        }


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("=" * 60)
    print("MULTI-SOURCE KNOWLEDGE BASE")
    print("=" * 60)

    kb = KnowledgeBase()

    # Create collections
    kb.create_collection("technical", "Technical documentation, API references, code examples, engineering guides")
    kb.create_collection("policy", "Company policies, HR guidelines, compliance rules, procedures")
    kb.create_collection("product", "Product features, pricing, roadmap, release notes")

    # Ingest documents
    print("\n--- Ingesting Documents ---")

    kb.ingest("technical", [
        {"text": "The REST API uses OAuth 2.0 for authentication. All requests must include a Bearer token in the Authorization header. Tokens expire after 1 hour and can be refreshed using the /auth/refresh endpoint.", "source": "api_docs"},
        {"text": "Rate limits are enforced at 100 requests per minute for free tier, 1000 for pro tier, and 10000 for enterprise. Rate limit headers (X-RateLimit-Remaining) are included in every response.", "source": "api_docs"},
        {"text": "The Python SDK supports async operations using asyncio. Install with pip install our-sdk[async]. Use the AsyncClient class for concurrent requests.", "source": "sdk_docs"},
    ])

    kb.ingest("policy", [
        {"text": "Remote work policy: Employees may work remotely up to 3 days per week. Manager approval required for fully remote arrangements. All remote employees must be available during core hours (10am-3pm local time).", "source": "hr_handbook"},
        {"text": "Data retention policy: Customer data must be retained for 7 years per regulatory requirements. Data deletion requests must be processed within 30 days. All PII must be encrypted at rest.", "source": "compliance"},
    ])

    kb.ingest("product", [
        {"text": "Pro plan features: Unlimited API calls, priority support, custom model fine-tuning, SSO integration, and dedicated account manager. Pricing starts at $499/month.", "source": "pricing_page"},
        {"text": "Q2 2024 roadmap: Launch multi-modal support, improve latency by 40%, add streaming API, release mobile SDK, and introduce usage-based billing option.", "source": "roadmap"},
    ])

    # Build router
    kb.build_router()

    # Query
    print("\n--- Queries ---\n")
    questions = [
        "What is the API rate limit?",
        "Can I work from home?",
        "What features are in the pro plan?",
        "How do I authenticate API requests?",
        "What is the data retention policy?",
    ]

    for q in questions:
        result = kb.query(q)
        print(f"Q: {q}")
        print(f"   Confidence: {result['confidence']}")
        print(f"   Collections: {result['collections_searched']}")
        print(f"   Top source: {result['sources'][0]['source'] if result['sources'] else 'N/A'} "
              f"(score: {result['sources'][0]['score'] if result['sources'] else 0})")
        print(f"   Answer: {result['answer'][:120]}...")
        print()

    print("✓ Project complete!")


if __name__ == "__main__":
    main()


# ---
# Written by Mohamed Ali (AbuAli)
