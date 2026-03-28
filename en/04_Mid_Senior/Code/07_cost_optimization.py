"""
Cost Optimization for LLM/RAG Systems
========================================
Token management, caching, and model selection strategies.
"""

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

# ============================================================================
# 1. TOKEN COUNTING AND COST ESTIMATION
# ============================================================================


@dataclass
class ModelPricing:
    """Pricing per 1M tokens (USD)."""
    name: str
    input_cost: float    # per 1M input tokens
    output_cost: float   # per 1M output tokens
    context_window: int  # max tokens


# Current pricing (check for updates)
MODELS = {
    "gpt-4o": ModelPricing("gpt-4o", 2.50, 10.00, 128_000),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", 0.15, 0.60, 128_000),
    "claude-sonnet": ModelPricing("claude-sonnet-4-6", 3.00, 15.00, 200_000),
    "claude-haiku": ModelPricing("claude-haiku-4-5", 0.80, 4.00, 200_000),
}


class TokenCounter:
    """Count tokens for cost estimation."""

    def __init__(self, model: str = "gpt-4o"):
        import tiktoken
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.encoding.encode(text))

    def count_messages(self, messages: list[dict]) -> int:
        """Count tokens in chat messages (approximate)."""
        total = 0
        for msg in messages:
            total += 4  # message overhead
            total += self.count(msg.get("content", ""))
        total += 2  # priming tokens
        return total


class CostEstimator:
    """Estimate API costs for RAG operations."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model = MODELS.get(model_name, MODELS["gpt-4o-mini"])
        self.counter = TokenCounter(model_name)
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def estimate_query_cost(self, system_prompt: str, context: str,
                            query: str, expected_output_tokens: int = 200) -> dict:
        """Estimate cost for a single RAG query."""
        input_tokens = self.counter.count(system_prompt + context + query) + 10
        output_tokens = expected_output_tokens

        input_cost = (input_tokens / 1_000_000) * self.model.input_cost
        output_cost = (output_tokens / 1_000_000) * self.model.output_cost

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": input_cost + output_cost,
        }

    def estimate_monthly_cost(self, queries_per_day: int,
                              avg_input_tokens: int = 2000,
                              avg_output_tokens: int = 200) -> dict:
        """Estimate monthly operational cost."""
        daily_input = queries_per_day * avg_input_tokens
        daily_output = queries_per_day * avg_output_tokens
        monthly_input = daily_input * 30
        monthly_output = daily_output * 30

        input_cost = (monthly_input / 1_000_000) * self.model.input_cost
        output_cost = (monthly_output / 1_000_000) * self.model.output_cost

        return {
            "model": self.model.name,
            "queries_per_month": queries_per_day * 30,
            "total_tokens_monthly": monthly_input + monthly_output,
            "monthly_cost": input_cost + output_cost,
            "daily_cost": (input_cost + output_cost) / 30,
        }

    def track(self, input_tokens: int, output_tokens: int):
        """Track actual usage."""
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

    @property
    def total_cost(self) -> float:
        input_cost = (self.total_input_tokens / 1_000_000) * self.model.input_cost
        output_cost = (self.total_output_tokens / 1_000_000) * self.model.output_cost
        return input_cost + output_cost


# ============================================================================
# 2. RESPONSE CACHING
# ============================================================================


class ResponseCache:
    """Cache LLM responses to avoid duplicate API calls.
    In production: use Redis or similar.
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self._cache: dict[str, tuple[str, float]] = {}
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _make_key(self, query: str, context_hash: str = "") -> str:
        """Create cache key from query and context."""
        import hashlib
        raw = f"{query}||{context_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, query: str, context_hash: str = "") -> Optional[str]:
        """Get cached response if available and not expired."""
        key = self._make_key(query, context_hash)
        if key in self._cache:
            response, timestamp = self._cache[key]
            if time.time() - timestamp < self.ttl:
                self.hits += 1
                return response
            else:
                del self._cache[key]

        self.misses += 1
        return None

    def set(self, query: str, response: str, context_hash: str = ""):
        """Cache a response."""
        if len(self._cache) >= self.max_size:
            # Evict oldest entry
            oldest_key = min(self._cache, key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]

        key = self._make_key(query, context_hash)
        self._cache[key] = (response, time.time())

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ============================================================================
# 3. MODEL ROUTING
# ============================================================================


class ModelRouter:
    """Route queries to appropriate model based on complexity.
    Simple queries → cheap model. Complex queries → expensive model.
    """

    def __init__(self):
        self.simple_model = "gpt-4o-mini"
        self.complex_model = "gpt-4o"

    def classify_complexity(self, query: str, context_length: int) -> str:
        """Determine if a query needs the expensive model."""
        # Heuristics for routing
        complex_indicators = [
            len(query.split()) > 30,                    # Long query
            context_length > 5000,                       # Lots of context
            any(w in query.lower() for w in [            # Complex reasoning
                "compare", "analyze", "explain why",
                "step by step", "differences between",
                "pros and cons", "evaluate"
            ]),
            query.count("?") > 1,                        # Multi-part question
        ]

        complexity_score = sum(complex_indicators)
        return self.complex_model if complexity_score >= 2 else self.simple_model

    def get_model(self, query: str, context: str = "") -> str:
        """Return the appropriate model for this query."""
        return self.classify_complexity(query, len(context))


# ============================================================================
# 4. CONTEXT COMPRESSION
# ============================================================================


def compress_context(chunks: list[str], max_tokens: int = 3000,
                     counter: Optional[TokenCounter] = None) -> str:
    """Compress retrieved context to fit within token budget.

    Strategies:
    1. Take as many full chunks as fit
    2. Truncate the last chunk if needed
    """
    if counter is None:
        counter = TokenCounter()

    selected = []
    current_tokens = 0

    for chunk in chunks:
        chunk_tokens = counter.count(chunk)
        if current_tokens + chunk_tokens <= max_tokens:
            selected.append(chunk)
            current_tokens += chunk_tokens
        else:
            # Truncate last chunk to fit
            remaining = max_tokens - current_tokens
            if remaining > 50:  # Only include if meaningful
                words = chunk.split()
                truncated = " ".join(words[:remaining])
                selected.append(truncated + "...")
            break

    return "\n\n---\n\n".join(selected)


# ============================================================================
# 5. DEMO
# ============================================================================


def demo_cost_optimization():
    """Demonstrate cost estimation and optimization."""
    print("=" * 60)
    print("COST OPTIMIZATION DEMO")
    print("=" * 60)

    # Compare model costs
    print("\n--- Monthly Cost Comparison (1000 queries/day) ---")
    print(f"{'Model':<20} {'Monthly Cost':>12} {'Per Query':>10}")
    print("-" * 45)

    for model_name in MODELS:
        estimator = CostEstimator(model_name)
        monthly = estimator.estimate_monthly_cost(
            queries_per_day=1000,
            avg_input_tokens=2000,
            avg_output_tokens=200,
        )
        per_query = monthly["monthly_cost"] / monthly["queries_per_month"]
        print(f"{model_name:<20} ${monthly['monthly_cost']:>10.2f} ${per_query:>9.5f}")

    # Model routing demo
    print("\n--- Model Routing Demo ---")
    router = ModelRouter()

    queries = [
        ("What is RAG?", "short context"),
        ("Compare and analyze the differences between FAISS and Pinecone for production RAG systems, considering scalability, cost, and maintenance overhead", "very long context" * 100),
        ("When was it founded?", "short"),
    ]

    for query, context in queries:
        model = router.get_model(query, context)
        print(f"  Query: '{query[:60]}...' → {model}")

    # Cache savings
    print("\n--- Cache Savings Estimate ---")
    cache = ResponseCache()
    # Simulate 1000 queries with 30% repeat rate
    import random
    random.seed(42)
    unique_queries = [f"query_{i}" for i in range(700)]
    all_queries = unique_queries + random.choices(unique_queries, k=300)
    random.shuffle(all_queries)

    for q in all_queries:
        cached = cache.get(q)
        if cached is None:
            cache.set(q, f"response_for_{q}")

    print(f"  Hit rate: {cache.hit_rate:.1%}")
    print(f"  API calls saved: {cache.hits}")
    savings = cache.hits * 0.0005  # Estimated cost per query
    print(f"  Estimated savings: ${savings:.2f}")


if __name__ == "__main__":
    demo_cost_optimization()


# ---
# Written by Mohamed Ali (AbuAli)
