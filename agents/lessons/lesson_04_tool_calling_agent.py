"""Lesson 4: the same budget agent, with LangChain running the loop.

This teaches the practical framework version of an agent: the behavior is
the same as Lesson 3, but the framework manages the repeated tool calls.

Compare this file with lesson_03_manual_agent_loop.py. The tools and data are
the same. The important difference is that LangChain now handles the loop.
"""

import os

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class FinalAnswer(BaseModel):
    answer: str


EXPENSES = {
    "travel": [120, 340, 89, 450],
    "software": [99, 199, 49],
    "meals": [45, 30, 80, 60, 55],
    "equipment": [1200, 350],
}

BUDGETS = {
    "travel": 800,
    "software": 400,
    "meals": 200,
    "equipment": 1000,
}


@tool
def list_categories() -> list[str]:
    """Returns all expense categories available to check."""
    return list(EXPENSES.keys())


@tool
def get_total_spent(category: str) -> str:
    """Returns the total amount spent for a category."""
    items = EXPENSES.get(category.lower())
    if items is None:
        return f"Unknown category: {category}"
    return f"{category}: spent ${sum(items)} across {len(items)} expenses"


@tool
def get_budget(category: str) -> str:
    """Returns the budget limit for a category."""
    limit = BUDGETS.get(category.lower())
    return f"{category}: budget limit is ${limit}" if limit else f"No budget for {category}"


@tool
def flag_over_budget(category: str, spent: float, budget: float) -> str:
    """Flags a category when spending is higher than its budget."""
    return f"FLAGGED: {category} is over budget by ${spent - budget:.0f}"


SYSTEM_PROMPT = """You are an expense auditor.
Use the tools to inspect every category and flag categories over budget.
Always start with list_categories, then check each category."""


agent = create_agent(
    # LangChain creates the tool-calling loop for us.
    model=ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    ),
    tools=[list_categories, get_total_spent, get_budget, flag_over_budget],
    system_prompt=SYSTEM_PROMPT,
    response_format=FinalAnswer,
)


def run_agent_tools(message: str, thread_id: str) -> str:
    print("\n=== LANGCHAIN AGENT LOOP ===")
    print("LangChain will call tools until the agent has an answer.")
    result = agent.invoke({"messages": [("user", message)]})
    return result["structured_response"].answer
