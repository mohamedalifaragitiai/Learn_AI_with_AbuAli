"""
Level 06 — Basic Agent with Tool Use
=====================================
Build a ReAct (Reasoning + Acting) agent from scratch that can call tools
to answer questions it cannot answer from parametric knowledge alone.

Prerequisites:
    pip install openai httpx

Key Concepts:
    - ReAct loop: Think -> Act -> Observe -> repeat
    - Tool definitions with JSON schemas
    - Parsing and executing tool calls
    - Stopping conditions and safety limits
"""

import json
import math
import datetime
import httpx
from openai import OpenAI


# ---------------------------------------------------------------------------
# 1. Define tools the agent can use
# ---------------------------------------------------------------------------

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    allowed_names = {
        "abs": abs, "round": round, "min": min, "max": max,
        "pow": pow, "sqrt": math.sqrt, "log": math.log,
        "pi": math.pi, "e": math.e,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return json.dumps({"result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return json.dumps({
        "datetime": now.isoformat(),
        "timezone": timezone,
    })


def search_web(query: str) -> str:
    """Simulate a web search (replace with real API in production)."""
    # In production, use a real search API (Tavily, Brave, SerpAPI, etc.)
    mock_results = {
        "population of france": "The population of France is approximately 68 million (2024).",
        "capital of japan": "The capital of Japan is Tokyo.",
    }
    query_lower = query.lower()
    for key, value in mock_results.items():
        if key in query_lower:
            return json.dumps({"results": [value]})
    return json.dumps({"results": [f"No results found for: {query}"]})


# ---------------------------------------------------------------------------
# 2. Tool registry — maps names to functions and schemas
# ---------------------------------------------------------------------------

TOOLS = {
    "calculator": {
        "function": calculator,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate a mathematical expression. Supports basic arithmetic, sqrt, log, pow, abs, round, min, max.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "The math expression to evaluate, e.g. 'sqrt(144) + 10'",
                        }
                    },
                    "required": ["expression"],
                },
            },
        },
    },
    "get_current_time": {
        "function": get_current_time,
        "schema": {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current date and time in UTC.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timezone": {
                            "type": "string",
                            "description": "Timezone (currently only UTC is supported)",
                            "default": "UTC",
                        }
                    },
                    "required": [],
                },
            },
        },
    },
    "search_web": {
        "function": search_web,
        "schema": {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web for current information. Use this when you need facts you don't know.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query",
                        }
                    },
                    "required": ["query"],
                },
            },
        },
    },
}


# ---------------------------------------------------------------------------
# 3. Execute a tool call
# ---------------------------------------------------------------------------

def execute_tool(tool_name: str, arguments: dict) -> str:
    """Look up a tool by name and execute it with the given arguments."""
    if tool_name not in TOOLS:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    tool_fn = TOOLS[tool_name]["function"]
    try:
        return tool_fn(**arguments)
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {str(e)}"})


# ---------------------------------------------------------------------------
# 4. The ReAct Agent
# ---------------------------------------------------------------------------

class ReActAgent:
    """
    A simple ReAct agent that uses OpenAI's function calling API.

    The agent loop:
        1. Send the conversation (with tool schemas) to the LLM
        2. If the LLM returns a tool call -> execute it, add result to conversation
        3. If the LLM returns a final text response -> return it
        4. Repeat until done or max iterations reached
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_iterations: int = 10,
        system_prompt: str | None = None,
    ):
        self.client = OpenAI()  # Uses OPENAI_API_KEY env var
        self.model = model
        self.max_iterations = max_iterations
        self.system_prompt = system_prompt or (
            "You are a helpful assistant with access to tools. "
            "Use tools when you need to look up information or perform calculations. "
            "Always explain your reasoning before and after using tools."
        )
        self.tool_schemas = [tool["schema"] for tool in TOOLS.values()]

    def run(self, user_message: str) -> str:
        """Run the agent on a user message and return the final response."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]

        for iteration in range(self.max_iterations):
            print(f"\n--- Iteration {iteration + 1} ---")

            # Call the LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tool_schemas,
                tool_choice="auto",
            )

            message = response.choices[0].message

            # If the model wants to call tools
            if message.tool_calls:
                # Add the assistant message (with tool calls) to history
                messages.append(message)

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    arguments = json.loads(tool_call.function.arguments)

                    print(f"  Tool call: {tool_name}({arguments})")
                    result = execute_tool(tool_name, arguments)
                    print(f"  Result: {result}")

                    # Add the tool result to the conversation
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                # No tool calls — the model has a final answer
                final_response = message.content
                print(f"  Final answer: {final_response[:200]}...")
                return final_response

        return "Agent reached maximum iterations without a final answer."


# ---------------------------------------------------------------------------
# 5. A manual ReAct implementation (no framework, no function calling API)
# ---------------------------------------------------------------------------

class ManualReActAgent:
    """
    ReAct agent that works with any LLM by parsing structured text output
    instead of relying on native function calling.

    This shows the core ReAct pattern without API-specific features.
    """

    REACT_PROMPT = """You are an assistant that answers questions by thinking step-by-step
and using tools when needed.

Available tools:
- calculator(expression): Evaluate a math expression
- search_web(query): Search the web for information
- get_current_time(timezone): Get current date and time

You MUST follow this exact format for each step:

Thought: [your reasoning about what to do next]
Action: [tool_name]
Action Input: [input to the tool as JSON]

After receiving a tool result, continue with:

Thought: [your reasoning about the result]

When you have the final answer, respond with:

Thought: I now have enough information to answer.
Final Answer: [your complete answer]

IMPORTANT: Always start with a Thought. Never skip the Thought step."""

    def __init__(self, model: str = "gpt-4o-mini", max_iterations: int = 10):
        self.client = OpenAI()
        self.model = model
        self.max_iterations = max_iterations

    def run(self, question: str) -> str:
        """Run the manual ReAct loop."""
        prompt = f"{self.REACT_PROMPT}\n\nQuestion: {question}\n"
        full_scratchpad = prompt

        for iteration in range(self.max_iterations):
            print(f"\n--- Iteration {iteration + 1} ---")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": full_scratchpad}],
                temperature=0.0,
                max_tokens=500,
            )

            output = response.choices[0].message.content.strip()
            full_scratchpad += output + "\n"
            print(output)

            # Check for final answer
            if "Final Answer:" in output:
                return output.split("Final Answer:")[-1].strip()

            # Parse and execute action
            if "Action:" in output and "Action Input:" in output:
                action = output.split("Action:")[-1].split("\n")[0].strip()
                action_input_raw = output.split("Action Input:")[-1].split("\n")[0].strip()

                try:
                    action_input = json.loads(action_input_raw)
                except json.JSONDecodeError:
                    # Handle simple string inputs
                    action_input = {"expression": action_input_raw}
                    if action == "search_web":
                        action_input = {"query": action_input_raw.strip("'\"")}

                result = execute_tool(action, action_input)
                observation = f"Observation: {result}\n"
                full_scratchpad += observation
                print(observation)
            else:
                # Model didn't follow format — nudge it
                full_scratchpad += "Observation: Please follow the format: Thought/Action/Action Input or Thought/Final Answer.\n"

        return "Agent could not find an answer within the iteration limit."


# ---------------------------------------------------------------------------
# Main — Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("ReAct Agent Demo")
    print("=" * 60)

    # --- Demo 1: Function-calling agent ---
    print("\n[Demo 1] Function-calling ReAct Agent")
    agent = ReActAgent(model="gpt-4o-mini", max_iterations=5)

    questions = [
        "What is the square root of 1764 plus 15% of 340?",
        "What is the population of France?",
        "What time is it right now?",
    ]

    for q in questions:
        print(f"\nQuestion: {q}")
        answer = agent.run(q)
        print(f"Answer: {answer}\n")
        print("-" * 40)

    # --- Demo 2: Manual ReAct agent ---
    print("\n[Demo 2] Manual ReAct Agent (text parsing)")
    manual_agent = ManualReActAgent(model="gpt-4o-mini", max_iterations=5)

    answer = manual_agent.run("What is sqrt(256) * 3 + 10?")
    print(f"\nFinal: {answer}")


# ---
# Written by Mohamed Ali (AbuAli)
