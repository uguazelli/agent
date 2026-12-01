"""Lesson 6: an agent that pauses while collecting project requirements.

The agent can pause for a human answer and resume using the same thread_id.

MemorySaver stores the conversation and paused state in the application's
memory. The state is lost when the application stops or restarts.

Other checkpointers can save state in a SQLite file or a database such as
PostgreSQL or MongoDB, so it can survive application restarts.
"""

import os
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from pydantic import BaseModel


class FinalAnswer(BaseModel):
    answer: str


@tool
def suggest_project_timeline(project_type: str) -> str:
    """Suggest a simple timeline for a project type."""
    timelines = {
        "mobile app": "8-12 weeks for a first version.",
        "web app": "6-10 weeks for a first version.",
        "internal tool": "3-6 weeks for a first version.",
    }
    return timelines.get(project_type.lower().strip(), "4-12 weeks, depending on scope.")


@tool
def ask_user(question: str) -> str:
    """Pause and ask the human for information needed to continue."""
    return interrupt(question)


SYSTEM_PROMPT = """You help plan software projects.
Ask for missing information before making a plan. You usually need:
1. What kind of project is it (mobile app, web app, or internal tool)?
2. Who will use it?
3. What is the deadline?
Use ask_user when any of these details are missing. Then use
suggest_project_timeline and write a short practical plan."""


agent = create_agent(
    model=ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.2,
    ),
    tools=[suggest_project_timeline, ask_user],
    system_prompt=SYSTEM_PROMPT,
    response_format=FinalAnswer,
    checkpointer=MemorySaver(),  # Stores the paused conversation for this example.
)


def run_human_in_the_loop_agent(message: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    state = agent.get_state(config)

    if state.next:
        # Resume the exact point where ask_user paused.
        result = agent.invoke(Command(resume=message), config=config)
    else:
        result = agent.invoke({"messages": [("user", message)]}, config=config)

    state_after = agent.get_state(config)
    if state_after.next:
        interrupts = [i for task in state_after.tasks for i in task.interrupts]
        question = interrupts[0].value if interrupts else "Could you provide more details?"
        return {"status": "waiting_for_user", "answer": question}

    return {"status": "done", "answer": result["structured_response"].answer}
