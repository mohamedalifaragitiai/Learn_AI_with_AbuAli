# LLM Fundamentals

## What Are Large Language Models?

LLMs are neural networks trained on massive text corpora to predict the next token. They learn language patterns, reasoning, and world knowledge through this simple objective.

**Key insight:** LLMs don't "understand" — they predict. But prediction at scale produces emergent capabilities that look like understanding.

---

## Transformer Architecture (Intuition)

```mermaid
graph TD
    A[Input Tokens] --> B[Embedding Layer]
    B --> C[Positional Encoding]
    C --> D[Self-Attention Blocks x N]
    D --> E[Feed-Forward Layers]
    E --> F[Output Probabilities]
```

### Key Components

| Component | What it does | Why it matters |
|-----------|-------------|----------------|
| **Tokenizer** | Splits text into subword tokens | Determines input format and cost |
| **Embeddings** | Maps tokens to vectors | Captures semantic meaning |
| **Self-Attention** | Lets each token attend to all others | Captures long-range dependencies |
| **Context Window** | Maximum input length | Limits how much info model can use |

### Tokenization

```
Input:  "Machine learning is transformative"
Tokens: ["Machine", " learning", " is", " transform", "ative"]
IDs:    [22883, 6975, 374, 5276, 1413]
```

**Token ≠ Word**. Common words = 1 token. Rare words = multiple tokens.

Cost implication: You pay per token, not per word.

### Self-Attention (Simplified)

For each token, attention computes:
1. How relevant is every other token? (Query × Key)
2. Weight the values by these relevance scores
3. Sum to get a context-aware representation

This is why transformers can connect "it" to its referent 500 tokens earlier.

---

## Key Concepts for Practitioners

### Context Window

| Model | Context Window | ~Pages of Text |
|-------|---------------|----------------|
| GPT-3.5 | 16K tokens | ~25 pages |
| GPT-4o | 128K tokens | ~200 pages |
| Claude 3.5 Sonnet | 200K tokens | ~300 pages |
| Llama 3 | 128K tokens | ~200 pages |

**Practical implication:** Context window determines how much retrieved content you can include in RAG.

### Temperature

Controls randomness of output:
- **Temperature 0:** Deterministic, always picks highest probability token
- **Temperature 0.7:** Balanced creativity and coherence
- **Temperature 1.0+:** More random, creative, may hallucinate more

**For RAG:** Use low temperature (0-0.3) for factual Q&A.

### Prompting vs Fine-tuning vs RAG

| Approach | When to use | Cost | Effort |
|----------|-------------|------|--------|
| **Prompting** | General tasks, rapid iteration | API cost only | Low |
| **RAG** | Need up-to-date/private knowledge | API + infra | Medium |
| **Fine-tuning** | Specific style/format, domain adaptation | Training + API | High |

**Decision rule:** Start with prompting → add RAG if knowledge is needed → fine-tune only if format/style must change.

---

## Embeddings Deep Dive

Embeddings convert text to dense vectors that capture semantic meaning.

```
"king" → [0.23, -0.45, 0.12, ..., 0.78]    (768 dimensions)
"queen" → [0.25, -0.42, 0.14, ..., 0.80]   (very similar vector!)
"banana" → [-0.55, 0.33, 0.67, ..., -0.12] (very different)
```

### Embedding Models

| Model | Dimensions | Quality | Speed | Cost |
|-------|-----------|---------|-------|------|
| all-MiniLM-L6-v2 | 384 | Good | Fast | Free |
| text-embedding-3-small | 1536 | Great | API | $0.02/1M tokens |
| text-embedding-3-large | 3072 | Excellent | API | $0.13/1M tokens |
| BGE-large | 1024 | Excellent | Medium | Free |

### Similarity Metrics

| Metric | Range | Best for |
|--------|-------|----------|
| Cosine Similarity | [-1, 1] | Most common, normalized |
| Dot Product | (-∞, +∞) | When magnitude matters |
| Euclidean Distance | [0, +∞) | When absolute distance matters |

**For RAG:** Cosine similarity is the default choice.

---

## API Usage Patterns

```python
# OpenAI
from openai import OpenAI
client = OpenAI()  # Uses OPENAI_API_KEY env var

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain RAG in one sentence."},
    ],
    temperature=0.3,
    max_tokens=200,
)
answer = response.choices[0].message.content

# Anthropic
from anthropic import Anthropic
client = Anthropic()  # Uses ANTHROPIC_API_KEY env var

response = client.messages.create(
    model="claude-sonnet-4-6-20250514",
    max_tokens=200,
    messages=[
        {"role": "user", "content": "Explain RAG in one sentence."},
    ],
)
answer = response.content[0].text
```

---

## Cost Awareness

| Operation | Typical Cost | Optimization |
|-----------|-------------|--------------|
| Embedding 1M tokens | $0.02-0.13 | Batch + cache |
| GPT-4o input (1M tokens) | $2.50 | Reduce context |
| GPT-4o output (1M tokens) | $10.00 | Limit max_tokens |
| Claude Sonnet input (1M) | $3.00 | Prompt compression |

**Rule of thumb:** Embedding is cheap. Generation is expensive. Optimize generation.


---

*Written by **Mohamed Ali (AbuAli)***
