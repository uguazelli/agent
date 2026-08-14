"""Lesson 1: a workflow controlled entirely by normal Python.

This is the baseline: learn what a predictable workflow looks like before
adding an LLM. Python decides every step, so the result is easy to test.

There is no LLM here. The program extracts systems and uses an if/else
decision to choose the answer.
"""

from rapidfuzz import fuzz, process

KNOWN_SYSTEMS = ["odoo", "shopify", "hubspot", "stripe", "salesforce", "woocommerce", "quickbooks", "sap"]
MATCH_SCORE = 75


def find_systems(message: str) -> list[str]:
    """Find known system names, including small typos."""
    systems = []
    # Compare each word in the message with the names in KNOWN_SYSTEMS.
    for word in message.lower().replace(",", " ").replace("+", " ").split():
        match = process.extractOne(word, KNOWN_SYSTEMS, scorer=fuzz.ratio)
        if match and match[1] >= MATCH_SCORE and match[0] not in systems:
            systems.append(match[0])
    return systems


def run_traditional_agent(message: str) -> str:
    # This lesson is stateless: there is no conversation to remember.
    systems = find_systems(message)

    # This is the entire decision: Python chooses the path.
    if len(systems) >= 2:
        first, second = systems[0].title(), systems[1].title()
        return f"Great news! We can integrate {first} with {second}."
    if systems:
        return f"We recognised {systems[0].title()}, but not the other system. A human consultant will help."
    return "We couldn't identify your systems. A human consultant will help."
