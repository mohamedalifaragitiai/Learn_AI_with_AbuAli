"""
RAG Evaluation Pipeline
=========================
Systematic evaluation of retrieval and generation quality.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ============================================================================
# 1. EVALUATION DATA MODEL
# ============================================================================


@dataclass
class EvalSample:
    """A single evaluation example."""
    question: str
    ground_truth_answer: str
    relevant_doc_ids: list[str]  # Ground truth relevant document IDs
    generated_answer: Optional[str] = None
    retrieved_doc_ids: Optional[list[str]] = None
    retrieved_docs: Optional[list[dict]] = None


# ============================================================================
# 2. RETRIEVAL METRICS
# ============================================================================


class RetrievalMetrics:
    """Compute retrieval quality metrics."""

    @staticmethod
    def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
        """What fraction of relevant docs appear in top-K?"""
        retrieved_set = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        if not relevant_set:
            return 0.0
        return len(retrieved_set & relevant_set) / len(relevant_set)

    @staticmethod
    def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
        """What fraction of top-K results are relevant?"""
        retrieved_set = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        if not retrieved_set:
            return 0.0
        return len(retrieved_set & relevant_set) / len(retrieved_set)

    @staticmethod
    def mrr(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
        """Mean Reciprocal Rank — 1/position of first relevant result."""
        relevant_set = set(relevant_ids)
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_set:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
        """Normalized Discounted Cumulative Gain."""
        relevant_set = set(relevant_ids)

        # DCG
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k]):
            relevance = 1.0 if doc_id in relevant_set else 0.0
            dcg += relevance / np.log2(i + 2)

        # Ideal DCG
        n_relevant = min(len(relevant_set), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant))

        return dcg / idcg if idcg > 0 else 0.0


# ============================================================================
# 3. GENERATION METRICS
# ============================================================================


class GenerationMetrics:
    """Evaluate generation quality."""

    @staticmethod
    def semantic_similarity(text_a: str, text_b: str, embedder) -> float:
        """Cosine similarity between two texts using embeddings."""
        emb_a = embedder.encode([text_a], normalize_embeddings=True)[0]
        emb_b = embedder.encode([text_b], normalize_embeddings=True)[0]
        return float(np.dot(emb_a, emb_b))

    @staticmethod
    def answer_contains_ground_truth(generated: str, ground_truth: str) -> float:
        """Simple token overlap between generated and ground truth."""
        gen_tokens = set(generated.lower().split())
        truth_tokens = set(ground_truth.lower().split())
        if not truth_tokens:
            return 0.0
        return len(gen_tokens & truth_tokens) / len(truth_tokens)

    @staticmethod
    def llm_judge(question: str, answer: str, context: str,
                  ground_truth: str, llm_client) -> dict:
        """Use an LLM to evaluate answer quality.

        Returns:
            dict with faithfulness, relevance, completeness scores (1-5)
        """
        import json

        eval_prompt = f"""Evaluate the following answer on a scale of 1-5 for each criterion.

Question: {question}
Context provided to the system: {context[:1000]}
Generated answer: {answer}
Reference answer: {ground_truth}

Criteria:
1. Faithfulness (1-5): Is the answer supported ONLY by the context?
2. Relevance (1-5): Does the answer address the question?
3. Completeness (1-5): Does it cover all important aspects?
4. Correctness (1-5): Is the answer factually correct vs the reference?

Respond ONLY with JSON:
{{"faithfulness": X, "relevance": X, "completeness": X, "correctness": X}}"""

        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0,
            max_tokens=100,
        )

        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return {"faithfulness": 0, "relevance": 0, "completeness": 0, "correctness": 0}


# ============================================================================
# 4. EVALUATION PIPELINE
# ============================================================================


class RAGEvaluator:
    """End-to-end RAG evaluation pipeline."""

    def __init__(self, embedder=None):
        self.retrieval_metrics = RetrievalMetrics()
        self.generation_metrics = GenerationMetrics()
        self.embedder = embedder

    def evaluate_retrieval(self, eval_samples: list[EvalSample],
                           k_values: list[int] = None) -> dict:
        """Evaluate retrieval quality across all samples."""
        k_values = k_values or [1, 3, 5, 10]
        results = {f"recall@{k}": [] for k in k_values}
        results.update({f"precision@{k}": [] for k in k_values})
        results["mrr"] = []

        for sample in eval_samples:
            if sample.retrieved_doc_ids is None:
                continue

            for k in k_values:
                recall = self.retrieval_metrics.recall_at_k(
                    sample.retrieved_doc_ids, sample.relevant_doc_ids, k
                )
                precision = self.retrieval_metrics.precision_at_k(
                    sample.retrieved_doc_ids, sample.relevant_doc_ids, k
                )
                results[f"recall@{k}"].append(recall)
                results[f"precision@{k}"].append(precision)

            mrr = self.retrieval_metrics.mrr(
                sample.retrieved_doc_ids, sample.relevant_doc_ids
            )
            results["mrr"].append(mrr)

        # Average
        return {k: np.mean(v) for k, v in results.items() if v}

    def evaluate_generation(self, eval_samples: list[EvalSample]) -> dict:
        """Evaluate generation quality across all samples."""
        similarities = []
        overlaps = []

        for sample in eval_samples:
            if sample.generated_answer is None:
                continue

            if self.embedder:
                sim = self.generation_metrics.semantic_similarity(
                    sample.generated_answer, sample.ground_truth_answer, self.embedder
                )
                similarities.append(sim)

            overlap = self.generation_metrics.answer_contains_ground_truth(
                sample.generated_answer, sample.ground_truth_answer
            )
            overlaps.append(overlap)

        results = {"token_overlap": np.mean(overlaps) if overlaps else 0}
        if similarities:
            results["semantic_similarity"] = np.mean(similarities)
        return results

    def full_evaluation(self, eval_samples: list[EvalSample]) -> dict:
        """Run complete evaluation."""
        retrieval = self.evaluate_retrieval(eval_samples)
        generation = self.evaluate_generation(eval_samples)
        return {"retrieval": retrieval, "generation": generation}


# ============================================================================
# 5. DEMO
# ============================================================================


def demo_evaluation():
    """Demonstrate evaluation with mock data."""
    print("=" * 60)
    print("RAG EVALUATION DEMO")
    print("=" * 60)

    # Create evaluation samples
    eval_data = [
        EvalSample(
            question="What is RAG?",
            ground_truth_answer="RAG is Retrieval-Augmented Generation, combining retrieval with LLM generation.",
            relevant_doc_ids=["doc_0", "doc_1"],
            retrieved_doc_ids=["doc_0", "doc_3", "doc_1", "doc_5", "doc_7"],
            generated_answer="RAG stands for Retrieval-Augmented Generation. It combines information retrieval with text generation.",
        ),
        EvalSample(
            question="What is a vector database?",
            ground_truth_answer="A vector database stores and indexes high-dimensional vectors for similarity search.",
            relevant_doc_ids=["doc_2"],
            retrieved_doc_ids=["doc_2", "doc_4", "doc_6", "doc_0", "doc_1"],
            generated_answer="A vector database is a specialized database that stores vectors and enables fast similarity search.",
        ),
        EvalSample(
            question="How does chunking work?",
            ground_truth_answer="Chunking splits documents into smaller pieces for embedding, using strategies like fixed-size or recursive splitting.",
            relevant_doc_ids=["doc_3", "doc_4"],
            retrieved_doc_ids=["doc_5", "doc_3", "doc_0", "doc_4", "doc_2"],
            generated_answer="Chunking is the process of breaking documents into smaller segments before embedding them.",
        ),
    ]

    evaluator = RAGEvaluator()
    results = evaluator.full_evaluation(eval_data)

    print("\n--- Retrieval Metrics ---")
    for metric, value in results["retrieval"].items():
        print(f"  {metric}: {value:.3f}")

    print("\n--- Generation Metrics ---")
    for metric, value in results["generation"].items():
        print(f"  {metric}: {value:.3f}")


if __name__ == "__main__":
    demo_evaluation()


# ---
# Written by Mohamed Ali (AbuAli)
