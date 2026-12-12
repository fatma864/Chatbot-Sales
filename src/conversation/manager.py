

""""Manage conversations, message history, context, and lead profiles."""

from __future__ import annotations

import logging
from typing import Any

from src.agent_router.contracts import HandlerResult
from src.conversation.models import (
    Customer,
    Conversation,
    Message,
    LeadProfile,
)
from src.conversation.storge import ConversationStorage
from src.query_understanding.rules import detect_products  # CHANGED: new import

logger = logging.getLogger(__name__)

# CHANGED: max characters of each history message sent to the LLM prompts.
MAX_CONTEXT_MESSAGE_CHARS = 600


class ConversationManager:
    """Coordinate conversation state and persistent storage."""

    def __init__(
        self,
        pipeline: Any,
        storage: ConversationStorage | None = None,
        history_limit: int = 10,
    ) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1.")

        self.pipeline = pipeline
        self.storage = storage or ConversationStorage()
        self.history_limit = history_limit

    # ---------------------------------------------------------
    # Conversation lifecycle
    # ---------------------------------------------------------

    def start_conversation(
        self,
        channel: str = "streamlit",
        external_id: str | None = None,
    ) -> Conversation:
        """Create and persist a customer and a new conversation."""

        customer = Customer(
            channel=channel,
            external_id=external_id,
        )
        self.storage.create_customer(customer)

        conversation = Conversation(
            customer_id=customer.customer_id,
            channel=channel,
        )
        self.storage.create_conversation(conversation)

        logger.info(
            "Started conversation %s",
            conversation.conversation_id,
        )
        return conversation

    def get_conversation(
        self,
        conversation_id: str,
    ) -> Conversation | None:
        return self.storage.get_conversation(conversation_id)

    def get_history(
        self,
        conversation_id: str,
    ) -> list[Message]:
        return self.storage.get_messages(conversation_id)

    def get_lead(
        self,
        conversation_id: str,
    ) -> LeadProfile | None:
        return self.storage.get_lead(conversation_id)

    def update_conversation_status(
        self,
        conversation_id: str,
        status: str,
    ) -> None:
        self.storage.update_conversation_status(
            conversation_id,
            status,
        )

    # ---------------------------------------------------------
    # Message handling
    # ---------------------------------------------------------

    def handle_message(
        self,
        conversation_id: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> HandlerResult:
        """Persist a user message, call the pipeline, and save its result."""

        if not isinstance(message, str) or not message.strip():
            return HandlerResult(
                response_text="من فضلك اكتب رسالتك علشان أقدر أساعدك.",
                handler_name="conversation_manager",
                success=False,
                error_code="EMPTY_MESSAGE",
            )

        conversation = self.storage.get_conversation(conversation_id)

        if conversation is None:
            return HandlerResult(
                response_text="المحادثة المطلوبة مش موجودة.",
                handler_name="conversation_manager",
                success=False,
                error_code="CONVERSATION_NOT_FOUND",
            )

        if conversation.status == "closed":
            return HandlerResult(
                response_text=(
                    "المحادثة دي اتقفلت. ابدأ محادثة جديدة من فضلك."
                ),
                handler_name="conversation_manager",
                success=False,
                error_code="CONVERSATION_CLOSED",
            )

        if conversation.status == "handed_off":
            return HandlerResult(
                response_text="المحادثة دي اتحولت لفريق المبيعات.",
                handler_name="conversation_manager",
                success=False,
                handoff_required=True,
                error_code="CONVERSATION_HANDED_OFF",
            )

        incoming_metadata = metadata or {}
        clean_message = message.strip()

        # CHANGED: build the context BEFORE saving the current message,
        # so recent_messages contains only the previous turns and the
        # current message is not duplicated inside the prompt.
        context = self._build_context(conversation_id)

        # Save the incoming message before processing it.
        self.storage.add_message(
            Message(
                conversation_id=conversation_id,
                role="user",
                content=clean_message,
                metadata=incoming_metadata,
            )
        )

        try:
            result = self.pipeline.handle(
                clean_message,
                conversation_context=context,
                metadata=incoming_metadata,
            )

            if not isinstance(result, HandlerResult):
                raise TypeError(
                    "Pipeline.handle() must return HandlerResult."
                )

        except Exception:
            logger.exception(
                "Pipeline failed while handling a message"
            )

            result = HandlerResult(
                response_text=(
                    "حصلت مشكلة مؤقتة أثناء معالجة رسالتك. "
                    "من فضلك حاول تاني."
                ),
                handler_name="conversation_manager",
                success=False,
                error_code="PIPELINE_EXECUTION_FAILED",
            )

        # Save the assistant response when one is available.
        if result.response_text.strip():
            self.storage.add_message(
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=result.response_text,
                    metadata={
                        "handler_name": result.handler_name,
                        "success": result.success,
                        "handoff_required": result.handoff_required,
                        "error_code": result.error_code,
                    },
                )
            )

        # Persist the latest interaction summary without deleting
        # previously saved conversation context.
        self._update_conversation_context(
            conversation_id=conversation_id,
            user_message=clean_message,
            result=result,
        )

        # Persist structured lead data and qualification state.
        self._apply_lead_update(
            conversation_id=conversation_id,
            metadata=result.metadata,
        )

        if result.handoff_required:
            self.storage.update_conversation_status(
                conversation_id,
                "handed_off",
            )

        return result

    # ---------------------------------------------------------
    # Context management
    # ---------------------------------------------------------

    def _build_context(
        self,
        conversation_id: str,
    ) -> dict[str, Any]:
        """Build the complete context required by the sales pipeline."""

        conversation = self.storage.get_conversation(conversation_id)

        if conversation is None:
            raise ValueError(
                f"Conversation {conversation_id!r} was not found."
            )

        history = self.storage.get_messages(conversation_id)
        recent_messages = history[-self.history_limit:]

        lead = self.storage.get_lead(conversation_id)

        # Load existing conversation context first.
        context = dict(conversation.context or {})

        # Build the structured lead profile from SQLite.
        lead_profile = None

        if lead is not None:
            lead_profile = {
                "business_type": lead.business_type,
                "interested_products": lead.interested_products,
                "branch_count": lead.branch_count,
                "warehouse_count": lead.warehouse_count,
                "needs": lead.needs,
                "pending_question": lead.pending_question,
                "status": lead.status,
                "notes": lead.notes,
            }

        # Restore the qualification state saved in conversation context.
        existing_qualification = context.get(
            "lead_qualification",
            {},
        )

        if not isinstance(existing_qualification, dict):
            existing_qualification = {}

        lead_qualification = dict(existing_qualification)

        # Merge persisted lead fields into the qualification context.
        # Existing qualification-only fields, such as demo_offered,
        # remain available unless replaced by new data.
        if lead_profile is not None:
            for key, value in lead_profile.items():
                if value is None:
                    continue

                if value == [] or value == "":
                    continue

                lead_qualification[key] = value

        return {
            **context,
            "recent_messages": [
                {
                    "role": item.role,
                    # CHANGED: truncate long assistant answers so they
                    # do not flood the understanding prompts.
                    "content": item.content[:MAX_CONTEXT_MESSAGE_CHARS],
                }
                for item in recent_messages
            ],
            "lead_profile": lead_profile,
            "lead_qualification": lead_qualification,
        }

    def _update_conversation_context(
        self,
        conversation_id: str,
        user_message: str,
        result: HandlerResult,
    ) -> None:
        """Persist interaction metadata while preserving existing context."""

        conversation = self.storage.get_conversation(conversation_id)

        if conversation is None:
            logger.warning(
                "Cannot update context: conversation %s was not found",
                conversation_id,
            )
            return

        # Do not replace the entire context with a small summary.
        context = dict(conversation.context or {})

        result_metadata = result.metadata or {}
        understanding = result_metadata.get("understanding", {})

        if not isinstance(understanding, dict):
            understanding = {}

        context.update(
            {
                "last_user_message": user_message,
                "last_handler": result.handler_name,
                "last_success": result.success,
                "last_handoff_required": result.handoff_required,
                "last_intent": understanding.get("intent"),
                "last_domain": understanding.get("domain"),
                "last_next_action": understanding.get("next_action"),
                "last_output_type": result_metadata.get("output_type"),
            }
        )

        # CHANGED: persist the products and topics of the last turn so the
        # next follow-up question ("وهل بيدعم المخازن؟") can resolve them.
        products = [
            product
            for product in (understanding.get("products") or [])
            if isinstance(product, str)
        ]

        # Fallbacks: user message first, then the assistant response.
        if not products:
            products = detect_products(user_message) or []

        if not products and result.success:
            products = detect_products(result.response_text or "") or []

        if products:
            unique_products = list(dict.fromkeys(products))
            context["last_products"] = unique_products

            if len(unique_products) == 1:
                context["last_product"] = unique_products[0]
            else:
                context.pop("last_product", None)

        topics = [
            topic
            for topic in (understanding.get("topics") or [])
            if isinstance(topic, str) and topic.strip()
        ]

        if topics:
            context["last_topics"] = topics

        self.storage.update_context(
            conversation_id,
            context,
        )

    # ---------------------------------------------------------
    # Lead profile and qualification management
    # ---------------------------------------------------------

    def _apply_lead_update(
        self,
        conversation_id: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Persist structured lead fields and qualification state."""

        if not isinstance(metadata, dict):
            return

        update = metadata.get("lead_qualification_update")

        if not isinstance(update, dict) or not update:
            return

        # Accept both supported formats:
        # {"lead_qualification_update": {"status": "..."}}
        # {"lead_qualification_update": {"fields": {"status": "..."}}}
        fields = update.get("fields", update)

        if not isinstance(fields, dict):
            logger.warning(
                "Ignoring invalid lead qualification update structure"
            )
            return

        allowed_lead_fields = {
            "business_type",
            "interested_products",
            "branch_count",
            "warehouse_count",
            "needs",
            "pending_question",
            "status",
            "notes",
        }

        # Only these fields belong to the LeadProfile model.
        lead_fields = {
            key: value
            for key, value in fields.items()
            if key in allowed_lead_fields
        }

        # These fields describe the sales qualification conversation.
        # They are stored in Conversation.context instead of being
        # assigned to LeadProfile attributes.
        allowed_qualification_fields = {
            "business_type",
            "interested_products",
            "branch_count",
            "warehouse_count",
            "needs",
            "pending_question",
            "status",
            "notes",
            "last_user_query",
            "project_type",
            "demo_offered",
        }

        qualification_update = {
            key: value
            for key, value in fields.items()
            if key in allowed_qualification_fields
        }

        # 1. Save structured lead fields.
        if lead_fields:
            try:
                lead = self.storage.get_lead(conversation_id)

                if lead is None:
                    lead = LeadProfile(
                        conversation_id=conversation_id,
                    )

                for key, value in lead_fields.items():
                    setattr(lead, key, value)

                self.storage.save_lead(lead)

            except (TypeError, ValueError):
                logger.exception(
                    "Could not apply lead profile update for conversation %s",
                    conversation_id,
                )

        # 2. Save qualification state without overwriting other context.
        if qualification_update:
            try:
                conversation = self.storage.get_conversation(
                    conversation_id
                )

                if conversation is None:
                    logger.warning(
                        "Cannot save qualification state: conversation "
                        "%s was not found",
                        conversation_id,
                    )
                    return

                context = dict(conversation.context or {})

                existing_qualification = context.get(
                    "lead_qualification",
                    {},
                )

                if not isinstance(existing_qualification, dict):
                    existing_qualification = {}

                merged_qualification = {
                    **existing_qualification,
                    **qualification_update,
                }

                context["lead_qualification"] = merged_qualification

                self.storage.update_context(
                    conversation_id,
                    context,
                )

            except (TypeError, ValueError):
                logger.exception(
                    "Could not save qualification context for conversation %s",
                    conversation_id,
                )