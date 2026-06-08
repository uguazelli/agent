# =============================================================================
# PATTERN: Traditional Workflow
# =============================================================================
# You control everything. The graph structure, the routing, the decisions.
# The LLM is called as a service at specific nodes — it generates content,
# but it never decides where the flow goes next.
#
# Think of it like a Mulesoft flow: you draw the diagram, you write the routes.
# =============================================================================

from typing import Literal, Optional
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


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
    known_systems = ["odoo", "shopify", "hubspot", "stripe", "salesforce", "woocommerce", "quickbooks", "sap"]
    found = [s for s in known_systems if s in state["message"].lower()]
    return {"systems": found}


def ask_clarification(_state: AgentState) -> dict:
    return {"answer": "Which systems do you want to integrate? For example: Odoo, Shopify, HubSpot, Stripe."}


def analyze_integration(state: AgentState) -> dict:
    if state["analysis"] is not None:
        return {}
    analysis = structured_llm.invoke([
        SystemMessage(content="You are an integration consultant. Analyze SMB integration requests. If information is missing, put it in missing_info."),
        HumanMessage(content=f"Client message: {state['message']}\nDetected systems: {', '.join(state['systems'])}"),
    ])
    return {"analysis": analysis, "missing_info": analysis.missing_info}


def ask_missing_info(state: AgentState) -> dict:
    questions = "\n".join(f"- {q}" for q in state["analysis"].recommended_questions)
    return {"answer": f"I need a few more details:\n\n{questions}"}


def generate_scope(state: AgentState) -> dict:
    analysis = state["analysis"]
    response = scoped_llm.invoke([
        SystemMessage(content="You are an integration consultant. Write concise, practical scope drafts for SMB projects."),
        HumanMessage(content=(
            f"Client message: {state['message']}\n"
            f"Systems: {analysis.systems_detected}\n"
            f"Goal: {analysis.likely_goal}\n"
            f"Complexity: {analysis.complexity}\n\n"
            "Write a short scope with: Objective, Systems, Integration flow, Assumptions, Risks, Next step."
        )),
    ])
    return {"answer": response.answer}


# --- Routing (pure Python — YOU decide) ---

def route_after_extraction(state: AgentState) -> str:
    if state["systems"]:
        print("[python router] systems found → going to analyze_integration")
        return "systems_found"
    print("[python router] no systems found → going to ask_clarification")
    return "no_systems_found"


def route_after_analysis(state: AgentState) -> str:
    if state["analysis"].missing_info:
        print("[python router] info is missing → going to ask_missing_info")
        return "info_missing"
    print("[python router] info is complete → going to generate_scope")
    return "ready_to_scope"


# --- Graph ---

graph_builder = StateGraph(AgentState)

graph_builder.add_node("extract_systems", extract_systems)
graph_builder.add_node("ask_clarification", ask_clarification)
graph_builder.add_node("analyze_integration", analyze_integration)
graph_builder.add_node("ask_missing_info", ask_missing_info)
graph_builder.add_node("generate_scope", generate_scope)

graph_builder.add_edge(START, "extract_systems")
graph_builder.add_conditional_edges("extract_systems", route_after_extraction, {
    "systems_found":    "analyze_integration",
    "no_systems_found": "ask_clarification",
})
graph_builder.add_conditional_edges("analyze_integration", route_after_analysis, {
    "info_missing":   "ask_missing_info",
    "ready_to_scope": "generate_scope",
})
graph_builder.add_edge("ask_clarification", END)
graph_builder.add_edge("ask_missing_info", END)
graph_builder.add_edge("generate_scope", END)

graph = graph_builder.compile(checkpointer=MemorySaver())

print("\n=== TRADITIONAL: graph structure ===")
print(graph.get_graph().draw_ascii())


# --- Entry point ---

def run_traditional_agent(message: str, thread_id: str) -> str:
    state = {"message": message, "systems": [], "missing_info": [], "analysis": None, "answer": None}
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(state, config=config)
    return result["answer"]
