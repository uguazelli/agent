# =============================================================================
# PATTERN: Pure Agent (ReAct loop)
# =============================================================================
# The LLM controls everything. You give it tools and a goal.
# It decides which tools to call, in what order, how many times,
# and when it has enough information to stop.
#
# There is no graph_builder, no edges, no routing functions.
# The "flow" is not something you draw — it emerges from the LLM's reasoning.
#
# ReAct = Reason + Act
#   Reason: LLM looks at what it knows and decides what to do next
#   Act:    LLM calls a tool
#   ...loop until LLM decides it has enough to answer
# =============================================================================

from langchain_core.tools import tool
from langchain.agents import create_agent
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
import os


class FinalAnswer(BaseModel):
    answer: str


# --- Tools ---
# These are the only things you define. The LLM reads the docstring to decide
# when and why to call each one. The docstring IS the instruction to the LLM.

SYSTEM_INFO = {
    "odoo": "ERP | API: REST + XML-RPC | Open source, self-hosted or cloud.",
    "shopify": "E-commerce | API: REST + GraphQL | Hosted only, large app ecosystem.",
    "hubspot": "CRM | API: REST | Free tier available, strong marketing automation.",
    "stripe": "Payments | API: REST | Event-driven via webhooks, best-in-class.",
    "quickbooks": "Accounting | API: REST (OAuth 2.0) | Common for SMBs, sandbox available.",
}

COMPATIBILITY = {
    "odoo+shopify": "high — well-documented, many existing connectors",
    "odoo+hubspot": "medium — possible via REST, some field mapping needed",
    "shopify+hubspot": "high — native HubSpot integration available",
    "shopify+stripe": "high — Stripe is Shopify's default payment processor",
    "odoo+stripe": "medium — requires custom webhook handling",
    "hubspot+quickbooks": "medium — common combo, third-party connectors exist",
    "odoo+quickbooks": "low — overlapping features; usually one replaces the other",
}


@tool
def get_system_info(system_name: str) -> str:
    """Returns technical info about a software system (API type, notes)."""
    info = SYSTEM_INFO.get(system_name.lower().strip())
    if not info:
        return (
            f"Unknown system '{system_name}'. Known: {', '.join(SYSTEM_INFO.keys())}."
        )
    return f"{system_name.title()}: {info}"


@tool
def check_compatibility(system_a: str, system_b: str) -> str:
    """Checks how compatible two systems are for integration."""
    a, b = system_a.lower().strip(), system_b.lower().strip()
    result = COMPATIBILITY.get(f"{a}+{b}") or COMPATIBILITY.get(f"{b}+{a}")
    if not result:
        return f"No data for {system_a} + {system_b}. A custom integration would be needed."
    return f"{system_a.title()} ↔ {system_b.title()}: {result}"


@tool
def estimate_timeline(complexity: str) -> str:
    """Returns a rough timeline estimate. Use 'low', 'medium', or 'high' as complexity."""
    timelines = {
        "low": "1–2 weeks. Likely a pre-built connector or simple webhook setup.",
        "medium": "3–6 weeks. Custom field mapping, OAuth setup, and testing required.",
        "high": "2–4 months. Multiple systems, custom logic, and staging environment needed.",
    }
    return (
        timelines.get(complexity.lower().strip())
        or "Unknown complexity. Use 'low', 'medium', or 'high'."
    )


# --- Agent ---
# This is the entire "flow". One call. No graph. No routing.
# create_react_agent builds the loop internally — it runs the same while True
# loop you can see in lesson_03_raw_agent_loop.py, just hidden inside the framework.

SYSTEM_PROMPT = """
You are an integration consultant helping SMBs plan software integrations.
When a user asks about integrating systems:
1. Call get_system_info for each system mentioned.
2. Call check_compatibility to evaluate the pairing.
3. Call estimate_timeline based on what you find.
4. Write a clear, practical recommendation.
Always use the tools — don't guess from memory.
"""

agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini", api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", temperature=0.2),
    tools=[get_system_info, check_compatibility, estimate_timeline],
    system_prompt=SYSTEM_PROMPT,
    response_format=FinalAnswer,
)


# --- Entry point ---


def run_agent_tools(message: str, thread_id: str) -> str:
    print(f"\n=== PURE AGENT (ReAct loop hidden inside create_react_agent) ===")
    print(f"  → LLM  message: {message!r}")

    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [("user", message)]}, config=config)

    print("The framework ran the tool loop and returned the final answer.")
    return result["structured_response"].answer
