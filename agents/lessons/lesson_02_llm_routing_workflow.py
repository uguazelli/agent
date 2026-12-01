"""Lesson 2: the LLM chooses between two workflow paths.

This teaches the first agent-like decision: the LLM interprets the request
and selects a route, while Python still executes the workflow.

The only new idea is that the LLM returns the route instead of Python
choosing it with an if/else.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


# ChatOpenAI is used because OpenRouter accepts the OpenAI API format.
model = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)


KNOWN_SYSTEMS = ["odoo", "shopify", "hubspot", "stripe"]


def run_workflow(message: str) -> str:
    # Ask the model to make one routing decision.
    response = model.invoke([
        SystemMessage(content=(
            "Known systems are Odoo, Shopify, HubSpot, and Stripe. "
            "Choose integration only when the message names at least two of these known systems. "
            "Unknown names such as DAPP or DMS do not count. "
            "Choose clarification otherwise. Reply with exactly one word: "
            "integration or clarification."
        )),
        HumanMessage(content=message),
    ])

    route = str(response.content).strip().lower()

    known_systems_found = [name for name in KNOWN_SYSTEMS if name in message.lower()]

    # Python reads the model's answer and chooses the next message.
    if "integration" in route and len(known_systems_found) >= 2:
        return "I found two systems. We can start planning the integration."
    return "Which systems do you want to integrate? For example: Odoo and Shopify."
