# Prompt Engineering for RAG Systems

## Core Principles

1. **Be specific** — vague prompts get vague answers
2. **Provide structure** — tell the model exactly what format you want
3. **Set boundaries** — define what the model should NOT do
4. **Give examples** — few-shot prompting dramatically improves quality

---

## Prompt Anatomy for RAG

```
┌─────────────────────────────────────┐
│ SYSTEM PROMPT                       │
│ - Role definition                   │
│ - Behavior rules                    │
│ - Output format                     │
├─────────────────────────────────────┤
│ CONTEXT                             │
│ - Retrieved documents/chunks        │
│ - Metadata (source, date, etc.)     │
├─────────────────────────────────────┤
│ USER QUERY                          │
│ - The actual question               │
├─────────────────────────────────────┤
│ (Optional) FEW-SHOT EXAMPLES       │
│ - Example question-answer pairs     │
└─────────────────────────────────────┘
```

---

## Techniques

### 1. System Prompt Design

**Bad:**
```
You are a helpful assistant.
```

**Good:**
```
You are a technical documentation assistant for the Acme API.
Rules:
- Answer ONLY using the provided context
- If the context doesn't contain the answer, say "I couldn't find this in the documentation"
- Include the source section name in your answer
- Use code examples when relevant
- Keep answers concise (under 200 words)
```

### 2. Context Formatting

**Bad:**
```
Context: {all_chunks_concatenated}
```

**Good:**
```
Context:
[Source: API Reference > Authentication, Page 12]
OAuth 2.0 is the recommended authentication method...

[Source: Getting Started Guide, Page 3]
To authenticate, first obtain an API key from the dashboard...
```

Why: Source attribution helps the model cite its sources and helps users verify.

### 3. Chain-of-Thought (CoT)

Force the model to reason step by step:
```
Given the context above, answer the question step by step:
1. Identify which parts of the context are relevant
2. Synthesize the relevant information
3. Provide a clear, concise answer
4. Cite the source documents used
```

### 4. Structured Output

Request JSON or specific formats:
```
Respond in the following JSON format:
{
    "answer": "your concise answer",
    "confidence": "high|medium|low",
    "sources": ["source1", "source2"],
    "follow_up_questions": ["q1", "q2"]
}
```

### 5. Few-Shot Examples

```
Example 1:
Context: "The rate limit is 100 requests per minute for free tier..."
Question: "What is the rate limit?"
Answer: "The rate limit for free tier is 100 requests per minute. [Source: Rate Limits]"

Example 2:
Context: "Premium users can access the batch API endpoint..."
Question: "What features do premium users get?"
Answer: "Premium users have access to the batch API endpoint. [Source: Premium Features]"

Now answer the following:
Context: {retrieved_context}
Question: {user_question}
Answer:
```

---

## Anti-Hallucination Strategies

| Strategy | Implementation |
|----------|---------------|
| Explicit grounding | "Answer ONLY from the provided context" |
| Confidence flagging | "If unsure, say 'Based on available context...'" |
| Source citation | "Always cite [Source: X] for each claim" |
| Abstention | "If the context doesn't help, say 'I don't know'" |
| Temperature control | Use temperature=0 for factual Q&A |

---

## Common Patterns

### Query Expansion
Transform the user query to improve retrieval:
```
Original: "How do I fix the auth error?"
Expanded: "authentication error troubleshooting fix OAuth token expired invalid credentials"
```

### Hypothetical Document Embedding (HyDE)
Generate a hypothetical answer, embed it, use it for retrieval:
```
Query: "What is the rate limit?"
HyDE: "The rate limit for the API is X requests per minute..."
→ Embed the hypothetical answer (often matches docs better than the question)
```

### Multi-Query Retrieval
Generate multiple query variants, retrieve for each, merge results:
```
Original: "How does authentication work?"
Variant 1: "What authentication methods are supported?"
Variant 2: "How to authenticate API requests?"
Variant 3: "Authentication setup guide"
```

---

## Prompt Templates (Production Patterns)

### Q&A Template
```python
QA_PROMPT = """You are a precise question-answering system.
Use ONLY the context below. Do not use prior knowledge.

Context:
{context}

Question: {question}

Instructions:
- If the answer is in the context, provide it concisely
- If the answer is NOT in the context, respond: "Not found in provided documents"
- Always mention which source document(s) you used

Answer:"""
```

### Summarization Template
```python
SUMMARY_PROMPT = """Summarize the following documents for the topic: {topic}

Documents:
{context}

Provide:
1. A 2-3 sentence executive summary
2. Key points (bullet list)
3. Any contradictions between sources

Summary:"""
```


---

*Written by **Mohamed Ali (AbuAli)***
