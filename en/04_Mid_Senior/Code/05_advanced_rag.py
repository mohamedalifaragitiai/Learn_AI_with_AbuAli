"""
Advanced RAG Patterns
=======================
Hybrid search, reranking, query transformation, and multi-step RAG.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ============================================================================
# 1. HYBRID SEARCH (Keyword + Semantic)
# ============================================================================


class BM25Index:
    """Simple BM25 keyword search implementation."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[str] = []
        self.doc_freqs: dict[str, int] = {}
        self.doc_lengths: list[int] = []
        self.avg_dl: float = 0
        self.idf: dict[str, float] = {}

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenizer with lowercasing."""
        import re
        return re.findall(r'\w+', text.lower())

    def fit(self, documents: list[str]):
        """Build BM25 index."""
        self.docs = documents
        n = len(documents)

        # Compute document frequencies
        doc_tokens = []
        for doc in documents:
            tokens = self._tokenize(doc)
            doc_tokens.append(tokens)
            self.doc_lengths.append(len(tokens))
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

        self.avg_dl = sum(self.doc_lengths) / n if n > 0 else 0

        # Compute IDF
        for term, df in self.doc_freqs.items():
            self.idf[term] = np.log((n - df + 0.5) / (df + 0.5) + 1)

        self._doc_tokens = doc_tokens

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Search and return (doc_index, score) tuples."""
        query_tokens = self._tokenize(query)
        scores = np.zeros(len(self.docs))

        for term in query_tokens:
            if term not in self.idf:
                continue
            for i, tokens in enumerate(self._doc_tokens):
                tf = tokens.count(term)
                dl = self.doc_lengths[i]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                scores[i] += self.idf[term] * numerator / denominator

        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


class HybridSearch:
    """Combine BM25 keyword search with semantic vector search.

    Reciprocal Rank Fusion (RRF) merges results from both:
    score = sum(1 / (k + rank)) for each system
    """

    def __init__(self, embedder, rrf_k: int = 60):
        self.embedder = embedder
        self.bm25 = BM25Index()
        self.rrf_k = rrf_k
        self.documents: list[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def index(self, documents: list[str]):
        """Build both keyword and semantic indices."""
        self.documents = documents
        self.bm25.fit(documents)
        self.embeddings = self.embedder.encode(
            documents, normalize_embeddings=True
        )
        print(f"Indexed {len(documents)} documents (hybrid)")

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Hybrid search with Reciprocal Rank Fusion."""
        # Keyword search
        bm25_results = self.bm25.search(query, k=k * 2)

        # Semantic search
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        sem_scores = self.embeddings @ q_emb
        sem_top = np.argsort(sem_scores)[::-1][:k * 2]
        sem_results = [(int(i), float(sem_scores[i])) for i in sem_top]

        # Reciprocal Rank Fusion
        rrf_scores: dict[int, float] = {}

        for rank, (idx, _) in enumerate(bm25_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (self.rrf_k + rank + 1)

        for rank, (idx, _) in enumerate(sem_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (self.rrf_k + rank + 1)

        # Sort by RRF score
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        return [
            {"text": self.documents[idx], "score": score, "index": idx}
            for idx, score in sorted_results
        ]


# ============================================================================
# 2. CROSS-ENCODER RERANKING
# ============================================================================


class CrossEncoderReranker:
    """Rerank results using a cross-encoder model.
    Cross-encoders process (query, document) pairs jointly — more accurate
    than bi-encoder similarity but slower (use after initial retrieval).
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        """Rerank documents by relevance to query.

        Args:
            query: User query
            documents: List of {"text": ...} dicts
            top_k: Return top-K after reranking

        Returns:
            Reranked list of documents with updated scores
        """
        pairs = [(query, doc["text"]) for doc in documents]
        scores = self.model.predict(pairs)

        for i, doc in enumerate(documents):
            doc["rerank_score"] = float(scores[i])

        reranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]


# ============================================================================
# 3. QUERY TRANSFORMATION
# ============================================================================


class QueryTransformer:
    """Transform user queries to improve retrieval quality."""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def expand_query(self, query: str) -> list[str]:
        """Generate multiple query variants for better recall.
        Uses LLM to rephrase the query from different angles.
        """
        if not self.llm_client:
            # Simple fallback: keyword extraction
            return [query]

        response = self.llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Generate 3 different versions of this search query.
Each version should capture a different aspect or phrasing.
Return ONLY the queries, one per line.

Query: {query}"""
            }],
            temperature=0.7,
            max_tokens=200,
        )

        variants = response.choices[0].message.content.strip().split("\n")
        return [query] + [v.strip().lstrip("0123456789.)- ") for v in variants if v.strip()]

    def decompose_query(self, query: str) -> list[str]:
        """Break a complex query into simpler sub-queries."""
        if not self.llm_client:
            return [query]

        response = self.llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Break this complex question into 2-3 simpler sub-questions.
Return ONLY the sub-questions, one per line.

Question: {query}"""
            }],
            temperature=0.3,
            max_tokens=200,
        )

        sub_queries = response.choices[0].message.content.strip().split("\n")
        return [q.strip().lstrip("0123456789.)- ") for q in sub_queries if q.strip()]

    def generate_hypothetical_answer(self, query: str) -> str:
        """HyDE: Generate a hypothetical answer and use IT for retrieval.
        The hypothetical answer often matches document embeddings better
        than the question does.
        """
        if not self.llm_client:
            return query

        response = self.llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Write a brief, factual answer to this question.
If you're not sure, write what a good answer WOULD look like.
Keep it under 100 words.

Question: {query}"""
            }],
            temperature=0.3,
            max_tokens=150,
        )

        return response.choices[0].message.content


# ============================================================================
# 4. ADVANCED RAG PIPELINE
# ============================================================================


class AdvancedRAGPipeline:
    """RAG pipeline with hybrid search, reranking, and query transformation."""

    def __init__(self, embedder, documents: list[str]):
        self.hybrid_search = HybridSearch(embedder)
        self.hybrid_search.index(documents)

        # Optional components (set after init)
        self.reranker: Optional[CrossEncoderReranker] = None
        self.query_transformer: Optional[QueryTransformer] = None

    def query(self, question: str, k: int = 5, use_reranking: bool = True) -> list[dict]:
        """Advanced retrieval with optional reranking."""
        # Step 1: Query transformation
        queries = [question]
        if self.query_transformer:
            queries = self.query_transformer.expand_query(question)

        # Step 2: Retrieve from all query variants
        all_results: dict[int, dict] = {}
        for q in queries:
            results = self.hybrid_search.search(q, k=k * 2)
            for r in results:
                idx = r["index"]
                if idx not in all_results or r["score"] > all_results[idx]["score"]:
                    all_results[idx] = r

        candidates = list(all_results.values())

        # Step 3: Rerank
        if use_reranking and self.reranker and candidates:
            return self.reranker.rerank(question, candidates, top_k=k)

        # Sort by original score and return top-k
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:k]


# ============================================================================
# 5. DEMO
# ============================================================================


def demo_hybrid_search():
    """Demo hybrid search (no API key needed)."""
    from sentence_transformers import SentenceTransformer

    print("=" * 60)
    print("ADVANCED RAG DEMO: HYBRID SEARCH")
    print("=" * 60)

    documents = [
        "FAISS is a library for efficient similarity search and clustering of dense vectors.",
        "BM25 is a bag-of-words retrieval function used in search engines.",
        "Hybrid search combines keyword and semantic approaches for better retrieval.",
        "Cross-encoder reranking improves precision by jointly processing query-document pairs.",
        "Query expansion generates multiple query variants to improve recall.",
        "The HyDE technique generates a hypothetical answer and uses it for retrieval.",
        "Reciprocal Rank Fusion merges results from multiple retrieval systems.",
        "Sentence transformers create dense vector representations of text.",
    ]

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    pipeline = AdvancedRAGPipeline(embedder, documents)

    query = "How can I combine keyword search with vector search?"
    results = pipeline.query(query, k=3)

    print(f"\n  Query: '{query}'")
    for i, r in enumerate(results, 1):
        print(f"    #{i} (score={r['score']:.4f}): {r['text']}")


if __name__ == "__main__":
    demo_hybrid_search()


# ---
# Written by Mohamed Ali (AbuAli)
