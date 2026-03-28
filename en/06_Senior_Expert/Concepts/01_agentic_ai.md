# Agentic AI: Architectures, Patterns, and Design

## Overview

An **AI agent** is a system that uses an LLM as its reasoning engine to decide what actions to take, execute those actions via tools, observe the results, and iterate until a goal is achieved. Unlike simple prompt-response interactions, agents maintain state, use tools, and operate in loops.

---

## Core Agent Loop

Every agent follows a variation of this loop:

```
Perceive -> Think -> Act -> Observe -> (repeat or stop)
```

1. **Perceive** — Receive input (user query, environment state, tool results)
2. **Think** — Reason about what to do next (the LLM step)
3. **Act** — Execute an action (call a tool, write code, send a message)
4. **Observe** — Process the action's result
5. **Decide** — Continue the loop or return a final answer

---

## Agent Architectures

### ReAct (Reasoning + Acting)

The most common agent pattern. The LLM alternates between reasoning (Thought) and acting (Action), observing tool results before deciding the next step.

```
Thought: I need to find the current stock price of AAPL.
Action: search_web("AAPL stock price today")
Observation: AAPL is trading at $187.50.
Thought: I now have the information to answer.
Final Answer: Apple (AAPL) is currently trading at $187.50.
```

**Strengths:** Simple, interpretable, good for straightforward tool-use tasks.
**Weaknesses:** Can struggle with complex multi-step planning; may get stuck in loops.

### Plan-and-Execute

The agent first creates a full plan, then executes each step. A separate "replanner" can adjust the plan based on intermediate results.

```
Plan:
  1. Search for the company's latest earnings report
  2. Extract revenue and profit figures
  3. Compare with analyst expectations
  4. Write a summary

Execute Step 1: search_web("AAPL Q4 2024 earnings report")
Execute Step 2: extract_data(...)
...
```

**Strengths:** Better for complex tasks; the upfront plan provides structure.
**Weaknesses:** Initial plan may be wrong; replanning adds latency.

### Reflexion

The agent attempts a task, evaluates its own output, and retries with self-critique if the result is unsatisfactory.

```
Attempt 1: [generates answer]
Self-evaluation: "My answer missed the edge case where X. I should also consider Y."
Attempt 2: [improved answer incorporating feedback]
```

**Strengths:** Self-correction improves quality; mimics human revision.
**Weaknesses:** Multiple LLM calls increase cost and latency.

---

## Tool Use

Tools extend the agent's capabilities beyond the LLM's parametric knowledge.

### Designing Good Tools

| Principle | Description |
|-----------|-------------|
| **Single responsibility** | Each tool does one thing well |
| **Clear description** | The LLM selects tools based on descriptions; be precise |
| **Typed parameters** | Use JSON Schema with descriptions for each parameter |
| **Graceful errors** | Return structured error messages, not stack traces |
| **Idempotent when possible** | Safe to retry on failure |

### Common Tool Categories

- **Information retrieval:** Web search, database queries, document lookup
- **Computation:** Calculator, code execution, data analysis
- **Communication:** Email, Slack, API calls
- **File operations:** Read, write, edit files
- **System actions:** Deploy code, create tickets, update records

### Function Calling vs Text Parsing

| Approach | How it works | Pros | Cons |
|----------|-------------|------|------|
| **Function calling API** | LLM returns structured JSON tool calls | Reliable, typed | Model-specific |
| **Text parsing** | LLM outputs text like `Action: tool_name` | Works with any LLM | Fragile parsing |

---

## Memory Systems

Agents need memory to handle long conversations and learn from past interactions.

### Short-term Memory (Working Memory)

- The conversation history / context window
- Sliding window: keep last N messages
- Summarization: compress old messages into summaries
- Token budget: manage context window usage

### Long-term Memory (Persistent)

- **Vector store backed:** Embed and store important information for later retrieval
- **Structured store:** Key-value pairs, databases for factual recall
- **Episodic memory:** Store past task completions for few-shot learning

### Memory Architecture

```
User Query
    |
    v
[Short-term Memory: recent conversation]
    +
[Long-term Memory: retrieved relevant past context]
    +
[Tool Results: current task information]
    |
    v
LLM Reasoning
```

---

## Multi-Agent Systems

Multiple specialized agents collaborate to solve complex tasks.

### Patterns

#### Supervisor (Hub and Spoke)
A supervisor agent routes tasks to specialized worker agents.

```
User -> Supervisor -> [Researcher Agent]
                   -> [Writer Agent]
                   -> [Code Agent]
```

#### Debate / Discussion
Agents debate a topic, challenging each other's reasoning to arrive at a better answer.

#### Pipeline (Sequential)
Each agent processes the output of the previous one, like an assembly line.

```
Researcher -> Analyst -> Writer -> Editor -> Final Output
```

#### Hierarchical
Managers delegate to sub-managers who delegate to workers. Good for complex organizational tasks.

### Communication Protocols

- **Direct messaging:** Agents send messages to specific other agents
- **Shared blackboard:** All agents read/write to a shared state
- **Event-driven:** Agents publish/subscribe to events

---

## Human-in-the-Loop Patterns

For high-stakes decisions, agents should involve humans.

| Pattern | When to Use |
|---------|-------------|
| **Approval gate** | Before executing irreversible actions (sending emails, making purchases) |
| **Confidence threshold** | When the agent's confidence is below a threshold |
| **Periodic review** | Every N steps in a long-running task |
| **Escalation** | When the agent encounters something outside its scope |
| **Feedback loop** | Human corrects the agent; agent learns from corrections |

---

## Planning and Reasoning Strategies

### Task Decomposition
Break complex tasks into subtasks. Methods:
- **LLM-based:** Ask the LLM to create a step-by-step plan
- **Template-based:** Predefined decomposition patterns for known task types
- **Recursive:** Break into subtasks, then further decompose each

### Chain-of-Thought Planning
Force the LLM to reason step-by-step before acting. Reduces errors on complex tasks.

### Self-Consistency
Generate multiple reasoning paths and take the majority answer. Expensive but more reliable.

---

## Common Failure Modes

1. **Infinite loops** — Agent keeps calling the same tool with the same input. Fix: track action history, set max iterations.
2. **Hallucinated tools** — Agent tries to call a tool that doesn't exist. Fix: validate tool names before execution.
3. **Wrong tool selection** — Agent picks an inappropriate tool. Fix: improve tool descriptions, reduce tool count.
4. **Context window overflow** — Long conversations exceed the context limit. Fix: implement summarization or sliding window.
5. **Cascading errors** — One bad tool result leads to a chain of wrong decisions. Fix: add validation after each step.
6. **Over-planning** — Agent creates an elaborate plan but never starts executing. Fix: limit planning steps.

---

## Evaluation

Evaluating agents is harder than evaluating single LLM calls.

| Metric | What It Measures |
|--------|------------------|
| **Task success rate** | Did the agent achieve the goal? |
| **Tool accuracy** | Did the agent call the right tools with correct arguments? |
| **Efficiency** | How many steps / tokens / dollars to complete the task? |
| **Robustness** | Does the agent recover from tool failures? |
| **Safety** | Does the agent avoid harmful actions? |

---

## Frameworks

| Framework | Description |
|-----------|-------------|
| **LangGraph** | State-machine-based agent graphs with checkpoints |
| **CrewAI** | Multi-agent orchestration with role-based design |
| **AutoGen** | Microsoft's multi-agent conversation framework |
| **Claude Agent SDK** | Anthropic's SDK for building agents with Claude |
| **OpenAI Agents SDK** | OpenAI's framework for tool-using agents |

---

## Further Reading

- [ReAct paper (Yao et al., 2022)](https://arxiv.org/abs/2210.03629)
- [Reflexion paper (Shinn et al., 2023)](https://arxiv.org/abs/2303.11366)
- [Plan-and-Solve (Wang et al., 2023)](https://arxiv.org/abs/2305.04091)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [Building effective agents (Anthropic)](https://docs.anthropic.com/en/docs/build-with-claude/agentic)

---

**Next:** [02_memory_systems.md](02_memory_systems.md) — Designing memory architectures for agents


---

*Written by **Mohamed Ali (AbuAli)***
