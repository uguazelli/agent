# =============================================================================
# PATTERN: Human-in-the-Loop
# =============================================================================
# Same ReAct loop as pure_agent, but with one key addition:
# the agent can pause and ask the user a question before continuing.
#
# How it works:
#   1. User sends a message → agent starts running
#   2. If the LLM needs more info, it calls the `ask_user` tool
#   3. `ask_user` raises an Interrupt — the graph PAUSES and returns the question
#   4. The API returns the question to the user (with status="waiting_for_user")
#   5. User sends their answer with the same thread_id
#   6. The graph RESUMES from where it paused, with the answer injected
#   7. The LLM continues and eventually produces the final answer
#
# The key concept: the graph is not re-run from scratch on the second call.
# MemorySaver saved the exact point where it paused, and it resumes from there.
# =============================================================================

from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
import os


class FinalAnswer(BaseModel):
    answer: str


# --- Tools ---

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
    return timelines.get(complexity.lower().strip()) or "Unknown complexity. Use 'low', 'medium', or 'high'."


@tool
def ask_user(question: str) -> str:
    """
    Pauses the agent and asks the user a question.
    Use this when you are missing information needed to continue.
    The user's answer will be returned so you can proceed.
    """
    # interrupt() is the key concept here:
    # it freezes the entire graph state in memory at this exact line.
    # The HTTP response goes back to the caller with the question.
    # When the user replies with the same thread_id, execution resumes
    # on the next line — user_answer gets the reply, and the loop continues.
    user_answer = interrupt(question)
    return user_answer


# --- Agent ---

SYSTEM_PROMPT = """You are an integration consultant helping SMBs plan software integrations.

When a user asks about integrating systems:
1. Call get_system_info for each system mentioned.
2. Call check_compatibility to evaluate the pairing.
3. Call estimate_timeline based on what you find.
4. Write a clear, practical recommendation.

If the user's message is missing key information (e.g. which systems to integrate),
call ask_user with this exact question: "Please name the systems you'd like to integrate (e.g. Odoo, Shopify, HubSpot)."

Always use the tools — don't guess from memory."""

checkpointer = MemorySaver()

agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini", api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", temperature=0.2),
    tools=[get_system_info, check_compatibility, estimate_timeline, ask_user],
    system_prompt=SYSTEM_PROMPT,
    response_format=FinalAnswer,
    checkpointer=checkpointer,
)


# --- Entry point ---
# Returns either:
#   {"status": "done",              "answer": "..."}   → final answer, conversation complete
#   {"status": "waiting_for_user",  "answer": "..."}   → agent asked a question, send answer back

def run_human_in_the_loop_agent(message: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}

    state = agent.get_state(config)
    is_paused = bool(state.next)

    if is_paused:
        # Thread was frozen by interrupt() — inject the user's answer and resume
        print(f"\n=== HUMAN-IN-THE-LOOP ===")
        print(f"  resuming paused thread")
        print(f"  → LLM  user answered: {message!r}")
        result = agent.invoke(Command(resume=message), config=config)
    else:
        print(f"\n=== HUMAN-IN-THE-LOOP ===")
        print(f"  starting new turn")
        print(f"  → LLM  message: {message!r}")
        result = agent.invoke({"messages": [("user", message)]}, config=config)

    state_after = agent.get_state(config)
    if state_after.next:
        # interrupt() was called — graph is frozen again waiting for user
        interrupts = [i for task in state_after.tasks for i in task.interrupts]
        question = interrupts[0].value if interrupts else "Could you provide more details?"
        print(f"  ← LLM  paused — asking: {question!r}")
        return {"status": "waiting_for_user", "answer": question}

    print(f"  ← LLM  final answer ready")
    return {"status": "done", "answer": result["structured_response"].answer}
