

"""Central registration point for agent handlers."""

from __future__ import annotations

import logging

from src.config import create_conversation_llm
from src.agent_router.registry import HandlerRegistry
from src.agent_router.handlers.conversation import ConversationHandler
from src.agent_router.handlers.objection import ObjectionHandler
from src.agent_router.handlers.rag import RAGHandler
from src.agent_router.handlers.lead_qualification import (
    LeadQualificationHandler,
)

logger = logging.getLogger(__name__)


def build_registry() -> HandlerRegistry:
    """Create a registry and register the available handlers."""

    registry = HandlerRegistry()

    # Initialize the LLM once and share it between handlers.
    conversation_llm = None

    try:
        conversation_llm = create_conversation_llm()

        logger.info(
            "LLM initialized successfully for conversation, "
            "objection, and lead qualification handlers."
        )

    except Exception:
        logger.exception(
            "Failed to initialize the LLM. "
            "Handlers that support fallback behavior will use it."
        )

    # General conversation.
    registry.register(
        "conversation",
        ConversationHandler(llm=conversation_llm),
    )

    # Customer objections.
    registry.register(
        "objection",
        ObjectionHandler(llm=conversation_llm),
    )

    # Create one RAG handler and reuse the same instance.
    rag_handler = RAGHandler()

    # Retrieval-augmented answers.
    registry.register(
        "rag",
        rag_handler,
    )

    # Consultative sales advice and lead qualification.
    registry.register(
        "lead_qualification",
        LeadQualificationHandler(
            llm=conversation_llm,
            rag_handler=rag_handler,
        ),
    )

    logger.info(
        "Registered agent handlers: %s",
        registry.list_routes(),
    )

    return registry
