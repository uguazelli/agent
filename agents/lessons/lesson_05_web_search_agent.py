# =============================================================================
# PATTERN: Web Search Agent
# =============================================================================
# The simplest possible real-world agent: one tool, one job.
# The LLM gets a question, decides to search the web, gets results, answers.
#
# New concept here: the tool hits an external API (Tavily) instead of a
# local dict. Everything else is identical to the previous tool-calling lesson.
#
# Setup:
#   uv add tavily-python
#   export TAVILY_API_KEY=your_key   (free tier at tavily.com)
# =============================================================================

from langchain_core.tools import tool
from langchain.agents import create_agent
from pydantic import BaseModel
from tavily import TavilyClient

from langchain_openai import ChatOpenAI
import os


class FinalAnswer(BaseModel):
    answer: str


# --- Tool ---

tavily = TavilyClient()  # reads TAVILY_API_KEY from env automatically


@tool
def search_web(query: str) -> str:
    """Search the internet for up-to-date information on any topic."""
    results = tavily.search(query=query, max_results=3)
    # Each result has: title, url, content (snippet)
    return "\n\n".join(
        f"{r['title']}\n{r['url']}\n{r['content']}" for r in results["results"]
    )


# --- Agent ---

SYSTEM_PROMPT = """You are a research assistant with access to the internet.
When asked a question, search the web for current information and give a clear, concise answer.
Always base your answer on what you find — don't rely on your training data."""

agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini", api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", temperature=0.2),
    tools=[search_web],
    system_prompt=SYSTEM_PROMPT,
    response_format=FinalAnswer,
)


# --- Entry point ---


def run_web_search_agent(message: str) -> str:
    result = agent.invoke({"messages": [("user", message)]})

    print("\n=== WEB SEARCH AGENT: steps taken ===")
    for msg in result["messages"]:
        msg_type = type(msg).__name__
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                print(
                    f"  [{msg_type}] → called tool: {tool_call['name']}({tool_call['args']})"
                )
        elif hasattr(msg, "name") and msg.name:
            print(f"  [ToolMessage] ← result from {msg.name}: {msg.content[:80]}...")
        else:
            print(f"  [{msg_type}]: {str(msg.content)[:80]}...")

    return result["structured_response"].answer
