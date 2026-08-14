import os

from langchain_openai import ChatOpenAI

DEFAULT_OPENROUTER_MODEL = "openai/gpt-5.6-luna"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_llm(*, temperature: float) -> ChatOpenAI:
    """Create the OpenRouter-backed chat model used by the agents."""
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
    )
