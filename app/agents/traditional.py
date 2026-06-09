# =============================================================================
# PATTERN: Traditional Workflow (fully deterministic — zero LLM)
# =============================================================================
# You control everything. Every decision is pure Python.
# No LLM is called at any point in this flow.
#
# The graph has two paths:
#   HAPPY PATH  → both systems recognised → "yes, we can integrate"
#   SAD PATH    → one or both systems unknown → "passing you to a human"
#
# Fuzzy matching is used so typos like "wocommerce" still resolve to "woocommerce".
# The match threshold is set high (85) — good enough for a demo without false positives.
# =============================================================================

from typing import Literal, Optional
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from rapidfuzz import process, fuzz


# --- Known systems ---

KNOWN_SYSTEMS = [
    "odoo", "shopify", "hubspot", "stripe",
    "salesforce", "woocommerce", "quickbooks", "sap",
]

FUZZY_THRESHOLD = 75   # lower = more lenient; 75 catches single-character typos (e.g. "oddo" → "odoo")


# --- State ---

class AgentState(TypedDict):
    message: str
    matched_systems: list[str]    # systems we recognised from the message
    unmatched_tokens: list[str]   # words that looked like system names but didn't match
    answer: Optional[str]


# --- Fuzzy matcher ---
# Splits the message into tokens and fuzzy-matches each one against KNOWN_SYSTEMS.
# Returns (matched, unmatched) so both paths can give useful feedback.

def _fuzzy_match_systems(message: str) -> tuple[list[str], list[str]]:
    tokens = message.lower().replace(",", " ").replace("+", " ").split()
    matched, unmatched = [], []

    for token in tokens:
        if len(token) < 3:   # skip short words like "I", "to", "my"
            continue
        result = process.extractOne(token, KNOWN_SYSTEMS, scorer=fuzz.ratio)
        if result and result[1] >= FUZZY_THRESHOLD:
            system = result[0]
            if system not in matched:
                matched.append(system)
                print(f"  [fuzzy] '{token}' → matched '{system}' (score: {result[1]})")
        else:
            if result:
                print(f"  [fuzzy] '{token}' → no match (best: '{result[0]}' at {result[1]})")

    return matched, unmatched


# --- Nodes ---

def extract_systems(state: AgentState) -> dict:
    print("\n=== TRADITIONAL AGENT: extract_systems ===")
    matched, unmatched = _fuzzy_match_systems(state["message"])
    print(f"  matched systems  → {matched}")
    return {"matched_systems": matched, "unmatched_tokens": unmatched}


def confirm_integration(state: AgentState) -> dict:
    systems = state["matched_systems"]
    s1, s2 = systems[0].title(), systems[1].title()
    answer = (
        f"Great news! We can integrate {s1} with {s2}. "
        f"Our team has pre-built connectors for both platforms. "
        f"A consultant will reach out within 24 hours to kick off the project."
    )
    print(f"  [happy path] → {answer}")
    return {"answer": answer}


def escalate_to_human(state: AgentState) -> dict:
    matched = state["matched_systems"]
    if matched:
        known = ", ".join(s.title() for s in matched)
        answer = (
            f"We recognised {known} but couldn't identify the other system in your request. "
            f"Unfortunately we cannot proceed automatically — "
            f"a human consultant will reach out to help you."
        )
    else:
        answer = (
            "Unfortunately we couldn't identify your systems from your message. "
            "A human consultant will reach out to understand your needs and help you."
        )
    print(f"  [sad path] → {answer}")
    return {"answer": answer}


# --- Routing ---

def route_after_extraction(state: AgentState) -> Literal["two_systems_found", "cannot_identify"]:
    if len(state["matched_systems"]) >= 2:
        print("[python router] 2+ systems matched → confirm_integration")
        return "two_systems_found"
    print("[python router] fewer than 2 systems matched → escalate_to_human")
    return "cannot_identify"


# --- Graph ---

graph_builder = StateGraph(AgentState)

graph_builder.add_node("extract_systems",     extract_systems)
graph_builder.add_node("confirm_integration", confirm_integration)
graph_builder.add_node("escalate_to_human",   escalate_to_human)

graph_builder.add_edge(START, "extract_systems")
graph_builder.add_conditional_edges("extract_systems", route_after_extraction, {
    "two_systems_found": "confirm_integration",
    "cannot_identify":   "escalate_to_human",
})
graph_builder.add_edge("confirm_integration", END)
graph_builder.add_edge("escalate_to_human",   END)

graph = graph_builder.compile(checkpointer=MemorySaver())

print("\n=== TRADITIONAL: graph structure ===")
print(graph.get_graph().draw_ascii())


# --- Entry point ---

def run_traditional_agent(message: str, thread_id: str) -> str:
    state: AgentState = {
        "message": message,
        "matched_systems": [],
        "unmatched_tokens": [],
        "answer": None,
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(state, config=config)
    return result["answer"]
