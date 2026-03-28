# RAG Evaluation

## Why Evaluation Matters

Without proper evaluation, you're flying blind. RAG systems fail silently — they produce plausible-sounding but wrong answers. You need systematic evaluation at every stage.

---

## Evaluation Framework

```mermaid
graph TD
    A[RAG System] --> B[Retrieval Evaluation]
    A --> C[Generation Evaluation]
    A --> D[End-to-End Evaluation]

    B --> B1[Recall@K]
    B --> B2[MRR]
    B --> B3[nDCG]

    C --> C1[Faithfulness]
    C --> C2[Relevance]
    C --> C3[Completeness]

    D --> D1[Answer Correctness]
    D --> D2[Latency]
    D --> D3[Cost per Query]
```

---

## Stage 1: Retrieval Evaluation

**Question:** Does the system retrieve the right documents?

### Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Recall@K** | % of relevant docs in top-K retrieved | >0.8 |
| **Precision@K** | % of top-K that are actually relevant | >0.6 |
| **MRR** | 1/rank of first relevant result, averaged | >0.7 |
| **nDCG** | Position-weighted relevance score | >0.7 |

### How to compute:

```python
def recall_at_k(retrieved_ids, relevant_ids, k):
    """What fraction of relevant docs are in top-K?"""
    retrieved_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(retrieved_k & relevant) / len(relevant)

def mrr(retrieved_ids, relevant_ids):
    """Mean Reciprocal Rank — how high is the first relevant result?"""
    relevant = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0
```

### Creating a Retrieval Test Set

You need: (query, relevant_document_ids) pairs.

Methods:
1. **Manual annotation** — gold standard but expensive
2. **LLM-generated** — use GPT-4 to generate questions from chunks
3. **User logs** — mine real queries and their clicked/helpful docs

---

## Stage 2: Generation Evaluation

**Question:** Does the LLM produce a good answer from the retrieved context?

### Faithfulness
Does the answer contain ONLY information from the context?

```
Context: "The API supports OAuth 2.0 and API keys."
Question: "What auth methods are supported?"

Faithful: "The API supports OAuth 2.0 and API keys."
Unfaithful: "The API supports OAuth 2.0, API keys, and SAML SSO."
                                                    ^^^^^^^^^ hallucinated
```

### Relevance
Does the answer address the question?

### Completeness
Does it cover all relevant aspects from the context?

### LLM-as-Judge

Use a strong LLM to evaluate answers:

```python
EVAL_PROMPT = """Rate the following answer on a scale of 1-5.

Context: {context}
Question: {question}
Answer: {answer}

Criteria:
- Faithfulness (1-5): Does the answer only use info from context?
- Relevance (1-5): Does it address the question?
- Completeness (1-5): Does it cover all relevant info?

Respond as JSON: {"faithfulness": X, "relevance": X, "completeness": X, "reasoning": "..."}
"""
```

---

## Stage 3: End-to-End Evaluation

### Answer Correctness
Compare generated answer against a reference answer:
- Exact match (too strict for most cases)
- Semantic similarity (embed both, compute cosine similarity)
- LLM-based comparison (most flexible)

### RAGAS Framework

RAGAS provides automated evaluation:
- **Faithfulness** — is the answer grounded in context?
- **Answer Relevance** — does the answer address the question?
- **Context Precision** — are retrieved docs relevant?
- **Context Recall** — are all needed docs retrieved?

---

## Building an Evaluation Pipeline

### Step 1: Create Evaluation Dataset
```python
eval_dataset = [
    {
        "question": "What is the rate limit for free tier?",
        "ground_truth": "100 requests per minute",
        "relevant_doc_ids": ["api_ref_section_5"],
    },
    # ... 50-100 examples minimum
]
```

### Step 2: Run Pipeline on Eval Set
For each question:
1. Run retrieval → record retrieved docs
2. Run generation → record answer
3. Compute all metrics

### Step 3: Track Over Time
- Store metrics in a dashboard
- Set quality gates: "Don't deploy if faithfulness < 0.8"
- Track regression when changing chunking, prompts, or models

---

## Common Failure Modes

| Failure | Symptom | Fix |
|---------|---------|-----|
| Bad retrieval | Right answer exists but not retrieved | Improve chunking, add hybrid search |
| Context overload | Too many docs, model gets confused | Reduce K, add reranking |
| Lost in the middle | Model ignores middle context | Put important docs first/last |
| Wrong granularity | Chunks too big or too small | Experiment with chunk sizes |
| Hallucination | Model adds info not in context | Strengthen grounding prompt, lower temp |
| Abstention failure | Says "I don't know" when answer IS in context | Improve retrieval recall |


---

*Written by **Mohamed Ali (AbuAli)***
