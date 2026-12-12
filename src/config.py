



import os
from pathlib import Path

from dotenv import load_dotenv


# =========================================================
# 1. Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = PROJECT_ROOT / "Data" / "raw"


# =========================================================
# 2. Environment variables
# =========================================================

# Load environment variables from src/.env
ENV_FILE = Path(__file__).resolve().parent / ".env"

load_dotenv(ENV_FILE)


# =========================================================
# 3. OpenRouter configuration
# =========================================================

LLM_API_KEY = os.getenv("OPENROUTER_API_KEY")

LLM_BASE_URL = "https://openrouter.ai/api/v1"

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "openai/gpt-4o-mini",
)


# =========================================================
# 4. Groq configuration for ConversationHandler
# =========================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b",
)


# =========================================================
# 5. OpenRouter LLM factory
# =========================================================

def create_llm():
    """
    Create the chat model configured through OpenRouter.

    Used by existing project components that depend on OpenRouter.
    """

    from langchain_openai import ChatOpenAI

    if not LLM_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY was not found in src/.env"
        )

    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,
        max_tokens=1024,
        max_retries=0,
    )


# =========================================================
# 6. Groq LLM factory
# =========================================================

def create_conversation_llm():
    """
    Create the Groq chat model used by ConversationHandler.
    """

    # pyrefly: ignore[missing-import]
    from langchain_groq import ChatGroq

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY was not found in src/.env"
        )

    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.4,
        max_tokens=1024,
        max_retries=0,
    )
