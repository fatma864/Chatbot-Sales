"""Application pipeline connecting query understanding, routing, and response generation."""

from __future__ import annotations

import logging
from typing import Any

from src.agent_router.contracts import HandlerResult, RouterRequest
from src.agent_router.router import AgentRouter
from src.answer_generation.orchestrator import ResponseOrchestrator
from src.query_understanding.orchestrator import understand_query

logger = logging.getLogger(__name__)

# CHANGED: customer-facing messages for failures, so the conversation
# manager always has a non-empty assistant response to store.
GENERIC_FAILURE_MESSAGE = (
    "حصلت مشكلة مؤقتة أثناء معالجة رسالتك. من فضلك حاول تاني."
)


class SalesAgentPipeline:
    """Process a customer message from understanding to final response."""

    def __init__(
        self,
        router: AgentRouter,
        response_orchestrator: ResponseOrchestrator | None = None,
    ) -> None:
        self._router = router
        self._response_orchestrator = (
            response_orchestrator or ResponseOrchestrator()
        )

    def handle(
        self,
        message: str,
        conversation_context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> HandlerResult:
        """Process one customer message through the complete pipeline."""

        # Stage 0: Validate the incoming message.
        if not message or not message.strip():
            return HandlerResult(
                response_text="من فضلك اكتب رسالتك علشان أقدر أساعدك.",
                handler_name="sales_agent_pipeline",
                success=False,
                error_code="EMPTY_MESSAGE",
            )

        context = conversation_context or {}
        request_metadata = metadata or {}

        # Stage 1: Understand the customer's message.
        try:
            understanding = understand_query(
                message,
                conversation_context=context,
            )
        except Exception:
            logger.exception("Query understanding failed.")

            return HandlerResult(
                response_text=GENERIC_FAILURE_MESSAGE,
                handler_name="query_understanding",
                success=False,
                error_code="QUERY_UNDERSTANDING_FAILED",
            )

        understanding_metadata = understanding.model_dump(mode="json")

        # CHANGED: the query the rest of the pipeline should use.
        # For follow-ups this is the resolved query (for example
        # "وهل بيدعم المخازن؟ (بخصوص Select POS)"), not the ambiguous
        # original message.
        effective_query = (
            understanding.rewritten_query
            or understanding.normalized_query
            or message
        )

        logger.debug(
            "Understanding result: intent=%s, secondary_intents=%s, "
            "next_action=%s, products=%s, effective_query=%r",
            understanding.intent,
            understanding.secondary_intents,
            understanding.next_action,
            understanding.products,
            effective_query,
        )

        # Stage 2: Ask for clarification if necessary.
        if understanding.needs_clarification:
            return HandlerResult(
                response_text=(
                    understanding.clarification_question
                    or "ممكن توضحلي تقصد إيه بالضبط؟"
                ),
                handler_name="query_understanding",
                success=True,
                handoff_required=False,
                metadata={
                    "stage": "clarification",
                    "output_type": "final_answer",
                    "understanding": understanding_metadata,
                },
            )

        # Stage 3: Build the router request.
        # CHANGED: original_query now carries the resolved query so any
        # handler that searches with it gets the product context.
        # The raw customer text is preserved in the metadata.
        try:
            router_request = RouterRequest(
                original_query=effective_query,
                understanding=understanding,
                conversation_context=context,
                metadata={
                    **request_metadata,
                    "raw_user_message": message,
                },
            )
        except Exception:
            logger.exception("Failed to build RouterRequest.")

            return HandlerResult(
                response_text=GENERIC_FAILURE_MESSAGE,
                handler_name="sales_agent_pipeline",
                success=False,
                error_code="INVALID_ROUTER_REQUEST",
                metadata={
                    "understanding": understanding_metadata,
                },
            )

        # Stage 4: Route the request and execute the selected handler.
        try:
            result = self._router.route(router_request)
        except Exception:
            logger.exception("Agent router execution failed.")

            return HandlerResult(
                response_text=GENERIC_FAILURE_MESSAGE,
                handler_name="agent_router",
                success=False,
                error_code="ROUTER_EXECUTION_FAILED",
                metadata={
                    "understanding": understanding_metadata,
                },
            )

        # Stage 5: Convert handler output into a customer-facing response.
        # CHANGED: generation also works on the resolved query.
        try:
            final_result = self._response_orchestrator.process(
                result=result,
                original_query=effective_query,
                understanding_metadata=understanding_metadata,
            )
        except Exception:
            logger.exception("Response orchestration failed.")

            return HandlerResult(
                response_text=(
                    "معلش، مش قادر أأكد الإجابة من المعلومات المتاحة دلوقتي. "
                    "ممكن نراجع النقطة دي مع فريق المبيعات."
                ),
                handler_name="response_orchestrator",
                success=False,
                handoff_required=result.handoff_required,
                metadata={
                    **result.metadata,
                    "understanding": understanding_metadata,
                    "output_type": "generation_fallback",
                    "response_orchestration_failed": True,
                },
                error_code="RESPONSE_ORCHESTRATION_FAILED",
            )

        # Stage 6: Preserve metadata from all pipeline stages.
        combined_metadata = {
            **final_result.metadata,
            "understanding": understanding_metadata,
        }

        # Stage 7: Acknowledge a greeting accompanying another request.
        if (
            final_result.success
            and combined_metadata.get("output_type") == "final_answer"
            and self._has_secondary_greeting(understanding_metadata)
            # CHANGED: the answer generator already replied to the greeting.
            and not combined_metadata.get("greeting_handled_by_generator")
        ):
            response_text = self._prepend_greeting(
                final_result.response_text,
                message,
            )

            combined_metadata["greeting_acknowledged"] = (
                response_text != final_result.response_text
            )

            return HandlerResult(
                response_text=response_text,
                handler_name=final_result.handler_name,
                success=final_result.success,
                handoff_required=final_result.handoff_required,
                metadata=combined_metadata,
                error_code=final_result.error_code,
            )

        return HandlerResult(
            response_text=final_result.response_text,
            handler_name=final_result.handler_name,
            success=final_result.success,
            handoff_required=final_result.handoff_required,
            metadata=combined_metadata,
            error_code=final_result.error_code,
        )

    @staticmethod
    def _has_secondary_greeting(
        understanding_metadata: dict[str, Any],
    ) -> bool:
        """Check whether query understanding detected a secondary greeting."""

        secondary_intents = understanding_metadata.get(
            "secondary_intents",
            [],
        )

        if not isinstance(secondary_intents, (list, tuple, set)):
            return False

        return any(
            str(intent).strip().lower() == "greeting"
            for intent in secondary_intents
        )

    @staticmethod
    def _prepend_greeting(
        response_text: str,
        original_query: str,
    ) -> str:
        """Add a concise Arabic greeting without duplicating an existing one."""

        response = response_text.strip()

        if not response:
            return response

        normalized_response = response.casefold()

        greeting_acknowledgements = (
            "وعليكم السلام",
            "أهلاً",
            "أهلًا",
            "اهلا",
            "أهلا",
            "مرحبا",
            "نورت",
        )

        if any(
            acknowledgement.casefold() in normalized_response[:100]
            for acknowledgement in greeting_acknowledgements
        ):
            return response

        if original_query.strip().startswith("السلام عليكم"):
            greeting = "وعليكم السلام ورحمة الله وبركاته."
        else:
            greeting = "أهلًا بيك!"

        return f"{greeting} {response}"