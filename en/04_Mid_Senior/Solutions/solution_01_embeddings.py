"""
Solutions for Exercise 01: Embedding Similarity and Search
"""

import numpy as np


def exercise_1_cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def exercise_2_find_most_similar(query, corpus):
    similarities = corpus @ query / (
        np.linalg.norm(corpus, axis=1) * np.linalg.norm(query) + 1e-8
    )
    return int(np.argmax(similarities))


def exercise_3_semantic_search(query, documents, embedder, k=3):
    doc_embeddings = embedder.encode(documents, normalize_embeddings=True)
    q_embedding = embedder.encode([query], normalize_embeddings=True)[0]

    scores = doc_embeddings @ q_embedding
    top_indices = np.argsort(scores)[::-1][:k]

    return [
        {"text": documents[i], "score": float(scores[i]), "index": int(i)}
        for i in top_indices
    ]


def exercise_4_batch_dedup(texts, embedder, threshold=0.95):
    embeddings = embedder.encode(texts, normalize_embeddings=True)
    keep = [True] * len(texts)

    for i in range(len(texts)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(texts)):
            if not keep[j]:
                continue
            sim = float(np.dot(embeddings[i], embeddings[j]))
            if sim >= threshold:
                keep[j] = False

    return [t for t, k in zip(texts, keep) if k]


# ---
# Written by Mohamed Ali (AbuAli)
