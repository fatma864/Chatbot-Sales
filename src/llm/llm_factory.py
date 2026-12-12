from functools import lru_cache

from langchain_openai import ChatOpenAI

from src.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)


@lru_cache(maxsize=1)
def create_llm() -> ChatOpenAI:
    """Create and reuse a shared LLM instance."""

    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
    )
