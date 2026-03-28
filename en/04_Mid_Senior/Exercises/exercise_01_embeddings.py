"""
Exercise 01: Embedding Similarity and Search
===============================================
"""

import numpy as np


def exercise_1_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.
    Do NOT use sklearn — implement from scratch.
    """
    # YOUR CODE HERE
    pass


def exercise_2_find_most_similar(query: np.ndarray, corpus: np.ndarray) -> int:
    """Return the INDEX of the most similar vector in corpus to query.

    Args:
        query: shape (d,)
        corpus: shape (n, d)
    """
    # YOUR CODE HERE
    pass


def exercise_3_semantic_search(query: str, documents: list[str],
                                embedder, k: int = 3) -> list[dict]:
    """Implement semantic search.

    Args:
        query: Search query
        documents: List of document texts
        embedder: Object with .encode(texts) method returning np.ndarray
        k: Number of results

    Returns:
        List of {"text": str, "score": float, "index": int} sorted by score desc
    """
    # YOUR CODE HERE
    pass


def exercise_4_batch_dedup(texts: list[str], embedder,
                            threshold: float = 0.95) -> list[str]:
    """Remove near-duplicate texts based on embedding similarity.
    Keep the first occurrence of each unique text.

    Args:
        texts: Input texts (may contain near-duplicates)
        embedder: Object with .encode(texts) method
        threshold: Similarity above this = duplicate

    Returns:
        Deduplicated list of texts
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# TESTS
# ============================================================================

if __name__ == "__main__":
    passed = 0
    total = 4

    # Test 1
    try:
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        result = exercise_1_cosine_similarity(a, b)
        assert result is not None
        assert abs(result - 0.0) < 0.01, f"Expected ~0.0, got {result}"

        c = np.array([1.0, 1.0, 0.0])
        d = np.array([1.0, 1.0, 0.0])
        assert abs(exercise_1_cosine_similarity(c, d) - 1.0) < 0.01
        print("✓ Exercise 1 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 1 failed: {e}")

    # Test 2
    try:
        query = np.array([1.0, 0.0, 0.0])
        corpus = np.array([
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
        ])
        result = exercise_2_find_most_similar(query, corpus)
        assert result == 1, f"Expected 1, got {result}"
        print("✓ Exercise 2 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 2 failed: {e}")

    # Test 3 (requires sentence-transformers)
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("all-MiniLM-L6-v2")

        docs = ["Python is great for ML", "Java is used in enterprise", "ML uses Python often"]
        results = exercise_3_semantic_search("machine learning programming", docs, embedder, k=2)
        assert results is not None
        assert len(results) == 2
        assert "score" in results[0]
        assert results[0]["score"] >= results[1]["score"]
        print("✓ Exercise 3 passed")
        passed += 1
    except ImportError:
        print("⊘ Exercise 3 skipped (sentence-transformers not installed)")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 3 failed: {e}")

    # Test 4
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("all-MiniLM-L6-v2")

        texts = [
            "Machine learning is great",
            "ML is wonderful",  # Near-duplicate
            "I like pizza",
            "Pizza is my favorite food",  # Near-duplicate
            "The weather is nice today",
        ]
        result = exercise_4_batch_dedup(texts, embedder, threshold=0.85)
        assert result is not None
        assert len(result) < len(texts), "Should remove some duplicates"
        assert texts[0] in result, "Should keep first occurrence"
        print(f"✓ Exercise 4 passed (kept {len(result)}/{len(texts)})")
        passed += 1
    except ImportError:
        print("⊘ Exercise 4 skipped (sentence-transformers not installed)")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 4 failed: {e}")

    print(f"\nResults: {passed}/{total} passed")


# ---
# Written by Mohamed Ali (AbuAli)
