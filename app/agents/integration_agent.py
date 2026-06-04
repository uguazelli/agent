from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from app.schemas.chat import AgentState, IntegrationAnalysis

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)

structured_llm = llm.with_structured_output(IntegrationAnalysis)


def run_agent(message: str) -> str:
    initial_state: AgentState = {
        "message": message,
        "systems": [],
        "missing_info": [],
        "analysis": None,
        "answer": None,
    }

    final_state = graph.invoke(initial_state)

    return final_state["answer"]


def extract_systems(state: AgentState) -> dict:
    message = state["message"].lower()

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

    systems = [system for system in known_systems if system in message]

    return {"systems": systems}


def route_after_extraction(state: AgentState) -> str:
    if not state["systems"]:
        return "no_systems"
    else:
        return "has_systems"


def route_after_analysis(state: AgentState) -> str:
    analysis = state["analysis"]

    if analysis is None:
        return "no_analysis"

    if analysis.missing_info:
        return "incomplete"

    return "complete"


def ask_clarification(state: AgentState) -> dict:
    return {
        "answer": (
            "Which systems do you want to integrate? "
            "For example: Odoo, Shopify, HubSpot, Stripe, Salesforce, or another system."
        ),
    }


def analyze_integration(state: AgentState) -> dict:
    systems_text = ", ".join(state["systems"])

    analysis = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an integration consultant. "
                    "Analyze SMB integration requests. "
                    "Do not invent facts. "
                    "If information is missing, put it in missing_info."
                )
            ),
            HumanMessage(
                content=(
                    f"Client message: {state['message']}\n\n"
                    f"Detected systems: {systems_text}\n\n"
                    "Return a structured integration analysis."
                )
            ),
        ]
    )

    return {
        "analysis": analysis,
        "missing_info": analysis.missing_info,
    }


def ask_missing_info(state: AgentState) -> dict:
    analysis = state["analysis"]

    if analysis is None:
        return {
            "answer": "I need more information before I can analyze this integration.",
        }

    questions_text = "\n".join(
        f"- {question}" for question in analysis.recommended_questions
    )

    if not questions_text:
        questions_text = "- What systems do you want to connect?\n- What data should be synchronized?"

    return {
        "answer": (
            f"I can analyze this, but I need a few details first:\n\n{questions_text}"
        ),
    }


def generate_scope(state: AgentState) -> dict:
    analysis = state["analysis"]

    if analysis is None:
        return {
            "answer": "I could not generate a scope because the analysis is missing.",
        }

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an integration consultant. "
                    "Write concise client-facing scope drafts for SMB integration projects. "
                    "Be practical and do not overpromise."
                )
            ),
            HumanMessage(
                content=(
                    f"Client message: {state['message']}\n\n"
                    f"Systems: {analysis.systems_detected}\n"
                    f"Likely goal: {analysis.likely_goal}\n"
                    f"Complexity: {analysis.complexity}\n\n"
                    "Write a short draft scope with:\n"
                    "- Objective\n"
                    "- Systems involved\n"
                    "- Proposed integration flow\n"
                    "- Assumptions\n"
                    "- Risks\n"
                    "- Next step"
                )
            ),
        ]
    )

    return {"answer": response.content}


def write_response(state: AgentState) -> dict:
    analysis = state["analysis"]

    if analysis is None:
        return {"answer": "I could not analyze the request. Please try again."}

    missing_info_text = (
        "\n".join(f"- {item}" for item in analysis.missing_info)
        if analysis.missing_info
        else "- None"
    )

    questions_text = (
        "\n".join(f"- {q}" for q in analysis.recommended_questions)
        if analysis.recommended_questions
        else "- None"
    )

    systems_text = (
        ", ".join(analysis.systems_detected)
        if analysis.systems_detected
        else "Not clearly detected"
    )

    answer = (
        f"Systems detected: {systems_text}\n\n"
        f"Likely goal: {analysis.likely_goal}\n\n"
        f"Missing information:\n"
        f"{missing_info_text}\n\n"
        f"Recommended questions:\n"
        f"{questions_text}\n\n"
        f"Complexity: {analysis.complexity}"
    )

    return {"answer": answer}


graph_builder = StateGraph(AgentState)

graph_builder.add_node("extract_systems", extract_systems)
graph_builder.add_node("ask_clarification", ask_clarification)
graph_builder.add_node("analyze_integration", analyze_integration)
graph_builder.add_node("ask_missing_info", ask_missing_info)
graph_builder.add_node("generate_scope", generate_scope)
graph_builder.add_node("write_response", write_response)

graph_builder.add_edge(START, "extract_systems")

# Router returns a fact about state ("has_systems"/"no_systems");
# the mapping dict owns which node handles each case.
graph_builder.add_conditional_edges(
    "extract_systems",
    route_after_extraction,
    {
        "no_systems": "ask_clarification",
        "has_systems": "analyze_integration",
    },
)

graph_builder.add_conditional_edges(
    "analyze_integration",
    route_after_analysis,
    {
        "no_analysis": "write_response",
        "incomplete": "ask_missing_info",
        "complete": "generate_scope",
    },
)

graph_builder.add_edge("ask_clarification", END)
graph_builder.add_edge("ask_missing_info", END)
graph_builder.add_edge("generate_scope", END)
graph_builder.add_edge("write_response", END)

graph = graph_builder.compile()
