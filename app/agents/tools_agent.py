# ReAct = Reason + Act.
# The LLM sees the available tools, decides which to call, reads the result,
# then decides again — looping until it has enough to give a final answer.
# No manual routing needed: the LLM controls the flow.

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent


# --- Tool data ---

SYSTEM_INFO = {
    "odoo":       "ERP | API: REST + XML-RPC | Open source, self-hosted or cloud.",
    "shopify":    "E-commerce | API: REST + GraphQL | Hosted only, large app ecosystem.",
    "hubspot":    "CRM | API: REST | Free tier available, strong marketing automation.",
    "stripe":     "Payments | API: REST | Event-driven via webhooks, best-in-class.",
    "quickbooks": "Accounting | API: REST (OAuth 2.0) | Common for SMBs, sandbox available.",
}

COMPATIBILITY = {
    "odoo+shopify":       "high — well-documented, many existing connectors",
    "odoo+hubspot":       "medium — possible via REST, some field mapping needed",
    "shopify+hubspot":    "high — native HubSpot integration available",
    "shopify+stripe":     "high — Stripe is Shopify's default payment processor",
    "odoo+stripe":        "medium — requires custom webhook handling",
    "hubspot+quickbooks": "medium — common combo, third-party connectors exist",
    "odoo+quickbooks":    "low — overlapping features; usually one replaces the other",
}


# --- Tools ---
# The docstring is what the LLM reads to decide when to call each tool.

@tool
def get_system_info(system_name: str) -> str:
    """Returns technical info about a software system (API type, notes)."""
    info = SYSTEM_INFO.get(system_name.lower().strip())
    if not info:
        return f"Unknown system '{system_name}'. Known: {', '.join(SYSTEM_INFO.keys())}."
    return f"{system_name.title()}: {info}"


@tool
def check_compatibility(system_a: str, system_b: str) -> str:
    """Checks how compatible two systems are for integration."""
    # Try both orderings so the LLM doesn't have to worry about order
    a, b = system_a.lower().strip(), system_b.lower().strip()
    result = COMPATIBILITY.get(f"{a}+{b}") or COMPATIBILITY.get(f"{b}+{a}")
    if not result:
        return f"No data for {system_a} + {system_b}. A custom integration would be needed."
    return f"{system_a.title()} ↔ {system_b.title()}: {result}"


@tool
def estimate_timeline(complexity: str) -> str:
    """Returns a rough timeline estimate. Use 'low', 'medium', or 'high' as complexity."""
    timelines = {
        "low":    "1–2 weeks. Likely a pre-built connector or simple webhook setup.",
        "medium": "3–6 weeks. Custom field mapping, OAuth setup, and testing required.",
        "high":   "2–4 months. Multiple systems, custom logic, and staging environment needed.",
    }
    result = timelines.get(complexity.lower().strip())
    return result or "Unknown complexity. Use 'low', 'medium', or 'high'."


# --- Agent ---

SYSTEM_PROMPT = """You are an integration consultant helping SMBs plan software integrations.

When a user asks about integrating systems:
1. Call get_system_info for each system mentioned.
2. Call check_compatibility to evaluate the pairing.
3. Call estimate_timeline based on what you find.
4. Write a clear, practical recommendation.

Always use the tools — don't guess from memory."""

agent = create_react_agent(
    model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2),
    tools=[get_system_info, check_compatibility, estimate_timeline],
    prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(),
)


# --- Entry point ---

def run_tools_agent(message: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [("user", message)]}, config=config)
    return result["messages"][-1].content
