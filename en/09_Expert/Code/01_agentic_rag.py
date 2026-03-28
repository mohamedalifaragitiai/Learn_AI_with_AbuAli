"""
Agentic RAG Implementation Skeleton
======================================
A framework for building agentic RAG systems where an LLM agent
autonomously plans retrieval, selects tools, evaluates results,
and iterates toward a high-quality answer.

This is a structural skeleton — plug in your LLM provider, vector store,
and tools to create a working system.

Prerequisites:
    pip install openai chromadb  # or your preferred LLM + vector DB
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ============================================================================
# 1. Data Models
# ============================================================================


class ActionType(Enum):
    RETRIEVE = "retrieve"
    TOOL_USE = "tool_use"
    RESPOND = "respond"
    REFLECT = "reflect"
    REPLAN = "replan"


@dataclass
class Document:
    """A retrieved document with content and metadata."""

    content: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    relevance_score: float = 0.0


@dataclass
class AgentAction:
    """A single action the agent decides to take."""

    action_type: ActionType
    query: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    reasoning: str = ""


@dataclass
class AgentStep:
    """One step in the agent's execution trace."""

    step_number: int
    action: AgentAction
    result: Any = None
    documents: list[Document] = field(default_factory=list)
    duration_seconds: float = 0.0


@dataclass
class AgentResult:
    """Final result from the agentic RAG pipeline."""

    answer: str
    confidence: float  # 0.0 to 1.0
    sources: list[Document]
    steps: list[AgentStep]
    total_tokens: int = 0
    total_duration_seconds: float = 0.0


# ============================================================================
# 2. Abstract Interfaces
# ============================================================================


class LLMProvider(ABC):
    """Interface for LLM calls. Implement for OpenAI, Anthropic, local, etc."""

    @abstractmethod
    def generate(self, messages: list[dict], temperature: float = 0.0) -> str:
        """Generate a completion given a message history."""
        ...

    @abstractmethod
    def generate_structured(
        self, messages: list[dict], schema: dict, temperature: float = 0.0
    ) -> dict:
        """Generate a structured (JSON) completion matching the given schema."""
        ...


class Retriever(ABC):
    """Interface for document retrieval."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[Document]:
        """Retrieve documents matching the query."""
        ...


class Tool(ABC):
    """Interface for external tools the agent can use."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool and return a string result."""
        ...


# ============================================================================
# 3. Example Implementations (Stubs)
# ============================================================================


class StubLLMProvider(LLMProvider):
    """Stub LLM provider for demonstration. Replace with real implementation.

    Example real implementation with OpenAI:

        from openai import OpenAI

        class OpenAIProvider(LLMProvider):
            def __init__(self, model="gpt-4o"):
                self.client = OpenAI()
                self.model = model

            def generate(self, messages, temperature=0.0):
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature
                )
                return response.choices[0].message.content

            def generate_structured(self, messages, schema, temperature=0.0):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                return json.loads(response.choices[0].message.content)
    """

    def generate(self, messages: list[dict], temperature: float = 0.0) -> str:
        return "[Stub LLM response — replace with real provider]"

    def generate_structured(
        self, messages: list[dict], schema: dict, temperature: float = 0.0
    ) -> dict:
        return {"action": "respond", "reasoning": "stub", "query": None}


class StubRetriever(Retriever):
    """Stub retriever for demonstration. Replace with real vector store.

    Example real implementation with ChromaDB:

        import chromadb

        class ChromaRetriever(Retriever):
            def __init__(self, collection_name="documents"):
                self.client = chromadb.PersistentClient()
                self.collection = self.client.get_collection(collection_name)

            def search(self, query, top_k=5):
                results = self.collection.query(query_texts=[query], n_results=top_k)
                return [
                    Document(
                        content=doc,
                        source=meta.get("source", "unknown"),
                        metadata=meta,
                        relevance_score=1 - dist,  # chroma returns distances
                    )
                    for doc, meta, dist in zip(
                        results["documents"][0],
                        results["metadatas"][0],
                        results["distances"][0],
                    )
                ]
    """

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        return [
            Document(
                content=f"[Stub document for query: {query}]",
                source="stub",
                relevance_score=0.9,
            )
        ]


class CalculatorTool(Tool):
    """Example tool: evaluates mathematical expressions."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Evaluate a mathematical expression. Input: a math expression string."

    def execute(self, expression: str = "") -> str:
        try:
            # WARNING: In production, use a safe math parser instead of eval
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"Error: {e}"


class WebSearchTool(Tool):
    """Example tool: web search (stub)."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for current information. Input: search query."

    def execute(self, query: str = "") -> str:
        # Replace with real web search API (Brave, Serper, Tavily, etc.)
        return f"[Stub web results for: {query}]"


# ============================================================================
# 4. Query Planner
# ============================================================================

PLANNING_PROMPT = """You are a query planning agent. Given a user question,
create an execution plan.

Analyze the question and decide:
1. Is this a simple factual lookup (single retrieval)?
2. Is this a multi-hop question (needs decomposition)?
3. Does this require comparison (parallel retrieval)?
4. Does this need tools (calculator, web search, etc.)?

Respond in JSON:
{
    "query_type": "simple|multi_hop|comparison|tool_required",
    "sub_queries": ["list of sub-queries to execute"],
    "tools_needed": ["list of tool names if any"],
    "reasoning": "why this plan"
}"""


class QueryPlanner:
    """Decomposes complex queries into executable plans."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def plan(self, query: str) -> dict:
        """Create an execution plan for the given query."""
        messages = [
            {"role": "system", "content": PLANNING_PROMPT},
            {"role": "user", "content": query},
        ]
        plan = self.llm.generate_structured(messages, schema={})
        # Ensure required fields
        plan.setdefault("query_type", "simple")
        plan.setdefault("sub_queries", [query])
        plan.setdefault("tools_needed", [])
        plan.setdefault("reasoning", "")
        return plan


# ============================================================================
# 5. Self-Evaluator
# ============================================================================

EVALUATION_PROMPT = """You are evaluating whether retrieved information is
sufficient to answer a question.

Question: {question}
Retrieved Information:
{context}

Evaluate:
1. Relevance: Is the information relevant to the question?
2. Sufficiency: Is there enough information to give a complete answer?
3. Conflicts: Do any sources contradict each other?

Respond in JSON:
{{
    "is_sufficient": true/false,
    "relevance_score": 0.0-1.0,
    "missing_information": "what's still needed (if any)",
    "conflicts": "any contradictions found",
    "suggested_next_query": "refined search query if not sufficient"
}}"""


class SelfEvaluator:
    """Evaluates retrieval quality and decides whether to continue searching."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def evaluate(self, question: str, documents: list[Document]) -> dict:
        """Evaluate whether retrieved documents sufficiently answer the question."""
        context = "\n\n".join(
            f"[Source: {d.source}] {d.content}" for d in documents
        )
        prompt = EVALUATION_PROMPT.format(question=question, context=context)
        messages = [{"role": "user", "content": prompt}]
        result = self.llm.generate_structured(messages, schema={})
        result.setdefault("is_sufficient", True)
        result.setdefault("relevance_score", 0.5)
        return result


# ============================================================================
# 6. Answer Synthesizer
# ============================================================================

SYNTHESIS_PROMPT = """You are a precise, helpful assistant. Answer the question
using ONLY the provided context. If the context doesn't contain enough
information, say so clearly.

Context:
{context}

Question: {question}

Provide a comprehensive answer with citations to the sources used.
Also rate your confidence from 0.0 to 1.0.

Respond in JSON:
{{
    "answer": "your detailed answer with [Source: X] citations",
    "confidence": 0.0-1.0,
    "sources_used": ["list of source identifiers"]
}}"""


class AnswerSynthesizer:
    """Generates the final answer from retrieved documents."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def synthesize(self, question: str, documents: list[Document]) -> dict:
        """Generate a final answer from the collected documents."""
        context = "\n\n".join(
            f"[Source: {d.source}] {d.content}" for d in documents
        )
        prompt = SYNTHESIS_PROMPT.format(context=context, question=question)
        messages = [{"role": "user", "content": prompt}]
        result = self.llm.generate_structured(messages, schema={})
        result.setdefault("answer", "Unable to generate answer.")
        result.setdefault("confidence", 0.0)
        return result


# ============================================================================
# 7. Agentic RAG Agent
# ============================================================================


class AgenticRAGAgent:
    """An autonomous RAG agent that plans, retrieves, evaluates, and iterates.

    The agent loop:
    1. Plan: Decompose the query into sub-queries
    2. Retrieve: Search for each sub-query
    3. Evaluate: Check if retrieved info is sufficient
    4. Iterate: Refine queries or use tools if needed
    5. Synthesize: Generate the final answer

    Usage:
        llm = OpenAIProvider(model="gpt-4o")
        retriever = ChromaRetriever(collection_name="my_docs")
        tools = [CalculatorTool(), WebSearchTool()]

        agent = AgenticRAGAgent(
            llm=llm,
            retriever=retriever,
            tools=tools,
            max_iterations=5,
        )

        result = agent.run("What was the YoY revenue growth for Acme Corp?")
        print(result.answer)
        print(f"Confidence: {result.confidence}")
        print(f"Steps taken: {len(result.steps)}")
    """

    def __init__(
        self,
        llm: LLMProvider,
        retriever: Retriever,
        tools: list[Tool] | None = None,
        max_iterations: int = 5,
        min_confidence: float = 0.7,
    ):
        self.llm = llm
        self.retriever = retriever
        self.tools = {t.name: t for t in (tools or [])}
        self.max_iterations = max_iterations
        self.min_confidence = min_confidence

        self.planner = QueryPlanner(llm)
        self.evaluator = SelfEvaluator(llm)
        self.synthesizer = AnswerSynthesizer(llm)

    def run(self, query: str) -> AgentResult:
        """Execute the full agentic RAG pipeline for the given query."""
        start_time = time.perf_counter()
        steps: list[AgentStep] = []
        all_documents: list[Document] = []
        step_count = 0

        # --- Step 1: Plan ---
        step_count += 1
        plan_start = time.perf_counter()
        plan = self.planner.plan(query)
        steps.append(
            AgentStep(
                step_number=step_count,
                action=AgentAction(
                    action_type=ActionType.REPLAN,
                    reasoning=plan.get("reasoning", ""),
                ),
                result=plan,
                duration_seconds=time.perf_counter() - plan_start,
            )
        )

        sub_queries = plan.get("sub_queries", [query])

        # --- Step 2: Iterative Retrieval Loop ---
        for iteration in range(self.max_iterations):
            if not sub_queries:
                break

            # Retrieve for each sub-query
            for sq in sub_queries:
                step_count += 1
                retrieve_start = time.perf_counter()
                docs = self.retriever.search(sq, top_k=5)
                all_documents.extend(docs)
                steps.append(
                    AgentStep(
                        step_number=step_count,
                        action=AgentAction(
                            action_type=ActionType.RETRIEVE,
                            query=sq,
                            reasoning=f"Retrieving for sub-query: {sq}",
                        ),
                        documents=docs,
                        duration_seconds=time.perf_counter() - retrieve_start,
                    )
                )

            # Execute any tools from the plan
            for tool_name in plan.get("tools_needed", []):
                if tool_name in self.tools:
                    step_count += 1
                    tool_start = time.perf_counter()
                    tool_result = self.tools[tool_name].execute(query=query)
                    steps.append(
                        AgentStep(
                            step_number=step_count,
                            action=AgentAction(
                                action_type=ActionType.TOOL_USE,
                                tool_name=tool_name,
                                reasoning=f"Using tool: {tool_name}",
                            ),
                            result=tool_result,
                            duration_seconds=time.perf_counter() - tool_start,
                        )
                    )

            # --- Step 3: Evaluate sufficiency ---
            step_count += 1
            eval_start = time.perf_counter()
            evaluation = self.evaluator.evaluate(query, all_documents)
            steps.append(
                AgentStep(
                    step_number=step_count,
                    action=AgentAction(
                        action_type=ActionType.REFLECT,
                        reasoning=f"Evaluation: sufficient={evaluation.get('is_sufficient')}",
                    ),
                    result=evaluation,
                    duration_seconds=time.perf_counter() - eval_start,
                )
            )

            if evaluation.get("is_sufficient", True):
                break

            # Refine: use the suggested next query
            next_query = evaluation.get("suggested_next_query")
            sub_queries = [next_query] if next_query else []

        # --- Step 4: Synthesize Answer ---
        step_count += 1
        synth_start = time.perf_counter()
        synthesis = self.synthesizer.synthesize(query, all_documents)
        steps.append(
            AgentStep(
                step_number=step_count,
                action=AgentAction(
                    action_type=ActionType.RESPOND,
                    reasoning="Generating final answer",
                ),
                result=synthesis,
                duration_seconds=time.perf_counter() - synth_start,
            )
        )

        # Deduplicate documents by source
        seen_sources = set()
        unique_docs = []
        for doc in all_documents:
            if doc.source not in seen_sources:
                seen_sources.add(doc.source)
                unique_docs.append(doc)

        return AgentResult(
            answer=synthesis.get("answer", "Unable to generate answer."),
            confidence=synthesis.get("confidence", 0.0),
            sources=unique_docs,
            steps=steps,
            total_duration_seconds=time.perf_counter() - start_time,
        )


# ============================================================================
# 8. Self-Improving Agent Extension
# ============================================================================


@dataclass
class Experience:
    """A recorded experience for the agent's memory."""

    query: str
    plan: dict
    answer: str
    feedback_score: float  # 0.0 to 1.0
    successful_strategies: list[str] = field(default_factory=list)
    failed_strategies: list[str] = field(default_factory=list)


class ExperienceMemory:
    """Simple in-memory experience store. Replace with a persistent store
    (database, vector store) for production use."""

    def __init__(self):
        self.experiences: list[Experience] = []

    def add(self, experience: Experience):
        self.experiences.append(experience)

    def find_similar(self, query: str, top_k: int = 3) -> list[Experience]:
        """Find similar past experiences. In production, use embedding similarity."""
        # Stub: return most recent experiences
        return self.experiences[-top_k:]

    def get_successful_strategies(self) -> list[str]:
        """Aggregate strategies that worked well."""
        strategies = []
        for exp in self.experiences:
            if exp.feedback_score >= 0.8:
                strategies.extend(exp.successful_strategies)
        return list(set(strategies))


class SelfImprovingAgenticRAG(AgenticRAGAgent):
    """Extends AgenticRAGAgent with self-improvement through experience memory.

    After each query, record feedback. The agent uses past experiences
    to inform future planning and retrieval strategies.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory = ExperienceMemory()

    def run(self, query: str) -> AgentResult:
        """Run with experience-informed planning."""
        # Look up similar past experiences
        similar = self.memory.find_similar(query)
        successful_strategies = self.memory.get_successful_strategies()

        # TODO: Inject past experiences into the planning prompt
        # to inform strategy selection. For example:
        #
        #   "Past successful strategies for similar queries:"
        #   + "\n".join(successful_strategies)
        #
        # This requires modifying the PLANNING_PROMPT to accept
        # historical context.

        result = super().run(query)
        return result

    def record_feedback(
        self,
        query: str,
        result: AgentResult,
        feedback_score: float,
        successful_strategies: list[str] | None = None,
        failed_strategies: list[str] | None = None,
    ):
        """Record feedback on a completed query for future improvement."""
        experience = Experience(
            query=query,
            plan={},  # Extract from steps if needed
            answer=result.answer,
            feedback_score=feedback_score,
            successful_strategies=successful_strategies or [],
            failed_strategies=failed_strategies or [],
        )
        self.memory.add(experience)


# ============================================================================
# 9. Example Usage
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Agentic RAG — Skeleton Demo")
    print("=" * 60)

    # Initialize with stub implementations
    llm = StubLLMProvider()
    retriever = StubRetriever()
    tools = [CalculatorTool(), WebSearchTool()]

    # Basic agentic RAG
    print("\n--- Basic Agentic RAG ---")
    agent = AgenticRAGAgent(
        llm=llm,
        retriever=retriever,
        tools=tools,
        max_iterations=3,
    )

    result = agent.run("What is the market size for AI in healthcare in 2025?")
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence}")
    print(f"Steps taken: {len(result.steps)}")
    print(f"Sources: {len(result.sources)}")
    print(f"Duration: {result.total_duration_seconds:.2f}s")

    print("\nExecution trace:")
    for step in result.steps:
        print(f"  Step {step.step_number}: {step.action.action_type.value}"
              f" ({step.duration_seconds:.3f}s) — {step.action.reasoning}")

    # Self-improving agent
    print("\n--- Self-Improving Agentic RAG ---")
    smart_agent = SelfImprovingAgenticRAG(
        llm=llm,
        retriever=retriever,
        tools=tools,
        max_iterations=3,
    )

    result = smart_agent.run("Compare transformer vs Mamba architectures")
    smart_agent.record_feedback(
        query="Compare transformer vs Mamba architectures",
        result=result,
        feedback_score=0.85,
        successful_strategies=["parallel_retrieval", "comparison_synthesis"],
    )

    print(f"Answer: {result.answer}")
    print(f"Experiences stored: {len(smart_agent.memory.experiences)}")

    print("\n" + "=" * 60)
    print("To build a real system, replace the Stub* classes with:")
    print("  - OpenAIProvider or AnthropicProvider for LLM")
    print("  - ChromaRetriever or PineconeRetriever for search")
    print("  - Real tool implementations for your use case")
    print("=" * 60)


# ---
# Written by Mohamed Ali (AbuAli)
