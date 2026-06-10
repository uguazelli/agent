# =============================================================================
# PATTERN: Raw Agent Loop (no LangGraph, no framework — built from scratch)
# =============================================================================
# This is the simplest possible agent, written by hand.
# No LangGraph. No LangChain abstractions. Just:
#
#   1. Define tools as plain Python functions
#   2. Give the LLM those tools
#   3. Loop:
#        - call the LLM
#        - if it wants to call a tool → run it, send result back, loop again
#        - if it returns plain text → it decided it's done, break
#
# The LLM decides:
#   - which tools to call
#   - in what order
#   - how many times
#   - when it has enough information to stop
#
# You never tell it the steps. Watch the prints to see it reason.
# =============================================================================

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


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
TOOL_MAP = {t.name: t for t in TOOLS}

def execute_tool(tool_call: dict) -> str:
    name = tool_call["name"]
    args = tool_call["args"]
    fn   = TOOL_MAP[name]
    print(f"    → running {name}({args})")
    result = fn.invoke(args)
    print(f"    ← result: {result}")
    return str(result)


# --- The agent loop ---

def run_loop_agent(message: str) -> str:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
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

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              RAW AGENT LOOP  —  no framework                ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  USER: {message}")
    print("╚══════════════════════════════════════════════════════════════╝")

    step = 0

    while True:
        step += 1
        print(f"\n  ┌─ step {step} ───────────────────────────────────────────────────")
        print(f"  │  → LLM  ({len(messages)} messages in context)")

        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls = LLM decided it has enough info and is done
        if not response.tool_calls:
            content = response.content
            if isinstance(content, list):
                content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
            print(f"  │  ← LLM  final answer (no tool calls — loop ends here)")
            print(f"  └────────────────────────────────────────────────────────────")
            print(f"\n  DONE in {step} LLM call(s)")
            return content

        # LLM wants to call tools — run them and loop again
        print(f"  │  ← LLM  wants {len(response.tool_calls)} tool call(s) — looping")
        print(f"  └────────────────────────────────────────────────────────────")
        for tool_call in response.tool_calls:
            result = execute_tool(tool_call)
            # Append the result so the LLM sees it on the next iteration
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))


# --- Entry point ---

def run_agent_loop(message: str) -> str:
    return run_loop_agent(message)
