"""Lesson 3: an agent loop written step by step.

The model can request tools. Python runs them and sends the results back until
the model answers or the loop reaches its limit. LangChain formats the messages.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# --- Data (hardcoded — no database needed) ---

EXPENSES = {
    "travel":    [120, 340, 89, 450],   # total: 999  | budget: 800  → OVER
    "software":  [99, 199, 49],         # total: 347  | budget: 400  → ok
    "meals":     [45, 30, 80, 60, 55],  # total: 270  | budget: 200  → OVER
    "equipment": [1200, 350],           # total: 1550 | budget: 1000 → OVER
}

BUDGETS = {
    "travel":    800,
    "software":  400,
    "meals":     200,
    "equipment": 1000,
}


# --- Tools ---
# These are the only actions the agent can take.
# The docstring is what the LLM reads to decide when to use each tool.

@tool
def list_categories() -> list[str]:
    """Returns all expense categories available to check."""
    return list(EXPENSES.keys())


@tool
def get_total_spent(category: str) -> str:
    """Returns the total amount spent for a given expense category."""
    items = EXPENSES.get(category.lower())
    if items is None:
        return f"Unknown category '{category}'. Use list_categories() to see available ones."
    total = sum(items)
    return f"{category}: spent ${total} across {len(items)} expenses {items}"


@tool
def get_budget(category: str) -> str:
    """Returns the budget limit for a given expense category."""
    limit = BUDGETS.get(category.lower())
    if limit is None:
        return f"No budget set for '{category}'."
    return f"{category}: budget limit is ${limit}"


@tool
def flag_over_budget(category: str, spent: float, budget: float) -> str:
    """Flags a category as over budget. Call this when spent exceeds budget."""
    over_by = spent - budget
    return f"⚠️  FLAGGED: {category} is over budget by ${over_by:.0f} (spent ${spent:.0f}, limit ${budget:.0f})"


# --- Tool executor ---
# Maps tool names to functions and runs them with the arguments the LLM chose.

TOOLS = [list_categories, get_total_spent, get_budget, flag_over_budget]
TOOL_MAP = {available_tool.name: available_tool for available_tool in TOOLS}


def execute_tool(tool_call: dict) -> str:
    # The model gives us a tool name and arguments; Python runs that function.
    tool_name = tool_call["name"]
    tool_arguments = tool_call["args"]
    tool_function = TOOL_MAP[tool_name]
    print(f"    → running {tool_name}({tool_arguments})")
    result = tool_function.invoke(tool_arguments)
    print(f"    ← result: {result}")
    return str(result)


# --- The agent loop ---

def run_agent_loop(message: str) -> str:
    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    messages = [
        SystemMessage(content=(
            "You are an expense auditor. "
            "When asked to check budgets, use the tools to inspect every category "
            "and flag any that are over budget. "
            "Always start by listing the categories, then check each one."
        )),
        HumanMessage(content=message),
    ]

    # Stop after 10 model calls if the agent has not finished.
    for step in range(1, 11):
        print(f"\nStep {step}: calling the LLM")

        # Send the conversation so the model can see previous tool results.
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # This is the loop's stopping condition:
        # an empty tool_calls list means the LLM is answering the user now,
        # rather than asking Python to run another tool.
        if not response.tool_calls:
            content = response.content

            # The LLM can return either one text string or a list of content
            # blocks, so we handle the list form separately.
            if type(content) is list:
                # Each content block may be represented as a dictionary.
                content = " ".join(
                    block.get("text", "")
                    for block in content
                    if type(block) is dict
                )
            print("No tool calls requested → this is the final answer. \nReturning the answer → leaving the for loop.")
            return content

        print(f"Tool calls found ({len(response.tool_calls)}) → the loop continues after they run.")
        for tool_call in response.tool_calls:
            tool_result = execute_tool(tool_call)
            # Send the tool result back to the model on the next iteration.
            messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))

    return "The agent reached the maximum number of steps without finishing."


# Keep the earlier function name available to existing callers.
run_loop_agent = run_agent_loop
