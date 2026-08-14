"""Lesson 2: the LLM chooses between two workflow paths.

The only new idea is that the LLM returns the route instead of Python
choosing it with an if/else.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import os

router = ChatOpenAI(model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini", api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", temperature=0)


def run_workflow(message: str) -> str:
    response = router.invoke([
        SystemMessage(content=(
            "Choose integration when the message names at least two software systems. "
            "Choose clarification otherwise. Reply with exactly one word: "
            "integration or clarification."
        )),
        HumanMessage(content=message),
    ])
    route = str(response.content).strip().lower()
    if "integration" in route:
        return "I found two systems. We can start planning the integration."
    return "Which systems do you want to integrate? For example: Odoo and Shopify."
