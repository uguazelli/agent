# =============================================================================
# PATTERN: Hybrid (Graph + LLM Supervisor)
# =============================================================================
# You define the graph structure (nodes and possible edges).
# The LLM decides which edge to take at each decision point.
#
# You control: what nodes exist, what the LLM is allowed to decide between.
# LLM controls: which option to pick, based on reasoning about the state.
#
# This is the most common production pattern — you set the boundaries,
# the LLM operates within them.
# =============================================================================

from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# --- Data models ---


class IntegrationAnalysis(BaseModel):
    systems_detected: list[str] = Field(default_factory=list)
    likely_goal: str
    missing_info: list[str] = Field(default_factory=list)
    recommended_questions: list[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"]


class AgentState(TypedDict):
    message: str
    systems: list[str]
    missing_info: list[str]
    analysis: Optional[IntegrationAnalysis]
    answer: Optional[str]


# --- LLM ---


class FinalAnswer(BaseModel):
    answer: str


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
structured_llm = llm.with_structured_output(IntegrationAnalysis)
scoped_llm = llm.with_structured_output(FinalAnswer)


# --- Nodes ---


def extract_systems(state: AgentState) -> dict:
    if state["systems"]:
        return {}
    known_systems = [
        "odoo",
        "shopify",
        "hubspot",
        "stripe",
        "salesforce",
        "woocommerce",
        "quickbooks",
        "sap",
    ]

    found = [s for s in known_systems if s in state["message"].lower()]
    return {"systems": found}


def ask_clarification(_state: AgentState) -> dict:
    return {
        "answer": "Which systems do you want to integrate? For example: Odoo, Shopify, HubSpot, Stripe."
    }


def analyze_integration(state: AgentState) -> dict:
    if state["analysis"] is not None:
        return {}
    print(
        f"  → LLM  analyze_integration | message: {state['message']!r} | systems: {state['systems']}"
    )
    analysis = structured_llm.invoke(
        [
            SystemMessage(
                content="You are an integration consultant. Analyze SMB integration requests. If information is missing, put it in missing_info."
            ),
            HumanMessage(
                content=f"Client message: {state['message']}\nDetected systems: {', '.join(state['systems'])}"
            ),
        ]
    )
    print(
        f"  ← LLM  analysis done | missing_info: {analysis.missing_info} | complexity: {analysis.complexity}"
    )
    return {"analysis": analysis, "missing_info": analysis.missing_info}


def ask_missing_info(state: AgentState) -> dict:
    questions = "\n".join(f"- {q}" for q in state["analysis"].recommended_questions)
    return {"answer": f"I need a few more details:\n\n{questions}"}


def generate_scope(state: AgentState) -> dict:
    analysis = state["analysis"]
    print(
        f"  → LLM  generate_scope | systems: {analysis.systems_detected} | complexity: {analysis.complexity}"
    )
    response = scoped_llm.invoke(
        [
            SystemMessage(
                content="You are an integration consultant. Write concise, practical scope drafts for SMB projects."
            ),
            HumanMessage(
                content=(
                    f"Client message: {state['message']}\n"
                    f"Systems: {analysis.systems_detected}\n"
                    f"Goal: {analysis.likely_goal}\n"
                    f"Complexity: {analysis.complexity}\n\n"
                    "Write a short scope with: Objective, Systems, Integration flow, Assumptions, Risks, Next step."
                )
            ),
        ]
    )
    print(f"  ← LLM  scope generated ({len(response.answer)} chars)")
    return {"answer": response.answer}


# --- Supervisor (LLM decides the route) ---
# The Literal type forces the LLM to pick one of the allowed options.
# The reason field makes it explain its choice — useful for understanding and debugging.


class AfterExtractionDecision(BaseModel):
    next: Literal["systems_found", "no_systems_found"]
    reason: str


class AfterAnalysisDecision(BaseModel):
    next: Literal["info_missing", "ready_to_scope"]
    reason: str


supervisor_after_extraction = llm.with_structured_output(AfterExtractionDecision)
supervisor_after_analysis = llm.with_structured_output(AfterAnalysisDecision)


def route_after_extraction(state: AgentState) -> str:
    decision = supervisor_after_extraction.invoke(
        [
            SystemMessage(
                content="You decide the next step in an integration workflow."
            ),
            HumanMessage(
                content=(
                    f"The user said: '{state['message']}'\n"
                    f"Systems detected: {state['systems']}\n\n"
                    "If no systems were detected, choose no_systems_found.\n"
                    "If systems were detected, choose systems_found."
                )
            ),
        ]
    )
    print(
        f"[llm supervisor] after extraction → {decision.next} | reason: {decision.reason}"
    )
    return decision.next


def route_after_analysis(state: AgentState) -> str:
    decision = supervisor_after_analysis.invoke(
        [
            SystemMessage(
                content="You decide the next step in an integration workflow."
            ),
            HumanMessage(
                content=(
                    f"The analysis is complete. Missing info: {state['analysis'].missing_info}\n\n"
                    "If there is missing info, choose info_missing.\n"
                    "If nothing is missing, choose ready_to_scope."
                )
            ),
        ]
    )
    print(
        f"[llm supervisor] after analysis → {decision.next} | reason: {decision.reason}"
    )
    return decision.next


# --- Graph ---

graph_builder = StateGraph(AgentState)

graph_builder.add_node("extract_systems", extract_systems)
graph_builder.add_node("ask_clarification", ask_clarification)
graph_builder.add_node("analyze_integration", analyze_integration)
graph_builder.add_node("ask_missing_info", ask_missing_info)
graph_builder.add_node("generate_scope", generate_scope)

graph_builder.add_edge(START, "extract_systems")
graph_builder.add_conditional_edges(
    "extract_systems",
    route_after_extraction,
    {
        "systems_found": "analyze_integration",
        "no_systems_found": "ask_clarification",
    },
)
graph_builder.add_conditional_edges(
    "analyze_integration",
    route_after_analysis,
    {
        "info_missing": "ask_missing_info",
        "ready_to_scope": "generate_scope",
    },
)
graph_builder.add_edge("ask_clarification", END)
graph_builder.add_edge("ask_missing_info", END)
graph_builder.add_edge("generate_scope", END)

graph = graph_builder.compile(checkpointer=MemorySaver())

print("\n=== HYBRID: graph compiled ===")


# --- Entry point ---


def run_workflow(message: str, thread_id: str) -> str:
    print("\n=== WORKFLOW (graph + LLM supervisor) ===")
    print(f"  → user message: {message!r}")
    state = {
        "message": message,
        "systems": [],
        "missing_info": [],
        "analysis": None,
        "answer": None,
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(state, config=config)
    print("  ← final answer ready")
    return result["answer"]
