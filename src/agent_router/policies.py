
"""Routing policies for the modular agent router.

This module decides which handler should process a request.
It does not call an LLM, retrieve documents, or execute handlers.
"""

from src.agent_router.contracts import RouterRequest, RouteDecision
from src.query_understanding.schemas import SubQuery


# Internal route names.
# The registry maps registered routes to handler implementations.

ROUTE_HANDOFF = "handoff"
ROUTE_CLARIFICATION = "clarification"
ROUTE_LEAD_QUALIFICATION = "lead_qualification"
ROUTE_OBJECTION = "objection"
ROUTE_RAG = "rag"
ROUTE_CONVERSATION = "conversation"
ROUTE_OUT_OF_SCOPE = "out_of_scope"


def _route_for_intent(
    *,
    intent: str,
    domain: str,
    requires_retrieval: bool,
    next_action: str | None = None,
    secondary_intents: set[str] | None = None,
    needs_clarification: bool = False,
) -> RouteDecision:
    """Apply shared routing rules to one request or one subquery."""

    secondary_intents = secondary_intents or set()

    # 1. Explicit handoff always has the highest priority.
    if (
        intent == "handoff_request"
        or "handoff_request" in secondary_intents
        or next_action == "handoff"
    ):
        return RouteDecision(
            route_name=ROUTE_HANDOFF,
            reason="The request requires or explicitly asks for human handoff.",
        )

    # 2. Out-of-scope requests must not enter sales qualification.
    if intent == "out_of_scope" or next_action == "out_of_scope":
        return RouteDecision(
            route_name=ROUTE_OUT_OF_SCOPE,
            reason="The request is outside the chatbot's scope.",
        )

    # 3. Explicit sales qualification takes priority over generic clarification.
    # The lead-qualification handler can ask for missing business details.
    if (
        next_action == "lead_qualification"
        or intent in {
            "recommendation",
            "purchase_intent",
            "qualification",
            "demo_request",
        }
        or bool(
            secondary_intents
            & {
                "recommendation",
                "purchase_intent",
                "qualification",
                "demo_request",
            }
        )
    ):
        return RouteDecision(
            route_name=ROUTE_LEAD_QUALIFICATION,
            reason=(
                "The request requires sales qualification, "
                "solution recommendation, or demo handling."
            ),
        )

    # 4. Clarification is for genuinely unclear requests.
    if (
        needs_clarification
        or next_action == "clarify"
        or intent == "unknown"
    ):
        return RouteDecision(
            route_name=ROUTE_CLARIFICATION,
            reason="The request needs clarification before processing.",
        )

    # 5. Customer objections.
    if (
        next_action == "objection"
        or intent == "objection"
        or "objection" in secondary_intents
    ):
        return RouteDecision(
            route_name=ROUTE_OBJECTION,
            reason="The request contains a customer objection.",
        )

    # 6. Retrieval only when the task requires it.
    if requires_retrieval or next_action in {"rag", "faq"}:
        return RouteDecision(
            route_name=ROUTE_RAG,
            reason=(
                f"The request needs knowledge retrieval. "
                f"Domain: {domain}."
            ),
        )

    # 7. Greetings and ordinary conversation.
    if (
        next_action in {"greeting", "direct_response"}
        or intent in {"greeting", "general_conversation"}
    ):
        return RouteDecision(
            route_name=ROUTE_CONVERSATION,
            reason="The request is a greeting or ordinary conversation.",
        )

    # 8. Safe fallback.
    return RouteDecision(
        route_name=ROUTE_CLARIFICATION,
        reason="No routing rule matched the request safely.",
    )


def select_route(request: RouterRequest) -> RouteDecision:
    """Select a route for a normal, non-compound request."""

    understanding = request.understanding

    # A compound request must be orchestrated as multiple tasks.
    # Do not send the entire compound request to RAG.
    if (
        understanding.query_type == "compound"
        or understanding.next_action == "decompose"
    ):
        return RouteDecision(
            route_name="compound",
            reason=(
                "The request contains multiple subqueries that must "
                "be routed independently."
            ),
        )

    return _route_for_intent(
        intent=understanding.intent,
        domain=understanding.domain,
        requires_retrieval=understanding.requires_retrieval,
        next_action=understanding.next_action,
        secondary_intents=set(understanding.secondary_intents),
        needs_clarification=understanding.needs_clarification,
    )


def select_subquery_route(subquery: SubQuery) -> RouteDecision:
    """Select a route independently for one decomposed subquery."""

    return _route_for_intent(
        intent=subquery.intent,
        domain=subquery.domain,
        requires_retrieval=subquery.requires_retrieval,
    )
