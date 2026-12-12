



"""LangGraph workflow for the Agent Router."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent_router.contracts import HandlerResult, RouterRequest
from src.agent_router.policies import select_route, select_subquery_route
from src.agent_router.registry import HandlerNotFoundError, HandlerRegistry
from src.agent_router.state import AgentRouterState
from src.query_understanding.schemas import SubQuery


logger = logging.getLogger(__name__)

ROUTE_COMPOUND = "compound"
ROUTE_LEAD_QUALIFICATION = "lead_qualification"

# Routes that should never be overridden by an active qualification flow.
PRIORITY_ROUTES = {
    "handoff",
    "objection",
    "rag",
    "out_of_scope",
    "compound",
}


# ============================================================
# 1. LEAD QUALIFICATION CONTEXT HELPERS
# ============================================================

def _get_lead_qualification_context(
    request: RouterRequest,
) -> dict[str, Any]:
    """Return the lead qualification context safely."""

    context = request.conversation_context

    if not isinstance(context, dict):
        return {}

    lead_context = context.get("lead_qualification", {})

    if not isinstance(lead_context, dict):
        return {}

    return lead_context


def _has_active_lead_qualification(
    request: RouterRequest,
) -> bool:
    """Check whether a qualification flow is awaiting customer input."""

    lead_context = _get_lead_qualification_context(request)

    status = lead_context.get("status")
    pending_question = lead_context.get("pending_question")

    return (
        status == "in_progress"
        and isinstance(pending_question, str)
        and bool(pending_question.strip())
    )


def _is_likely_qualification_answer(
    request: RouterRequest,
    proposed_route: str,
) -> bool:
    """
    Decide whether a message may be an answer to the pending
    qualification question.

    This is deliberately conservative. Clear requests, objections,
    handoffs, retrieval requests, and compound queries keep their
    original routes.
    """

    if not _has_active_lead_qualification(request):
        return False

    if proposed_route in PRIORITY_ROUTES:
        return False

    understanding = request.understanding

    # Explicit sales or qualification intent can continue the flow.
    if understanding.next_action == ROUTE_LEAD_QUALIFICATION:
        return True

    # Only consider a fallback when the understanding layer could not
    # confidently assign a different action.
    if understanding.next_action not in {
        "clarify",
        "direct_response",
        "greeting",
    }:
        return False

    query = (request.original_query or "").strip()

    if not query:
        return False

    # If the customer asks a clear new question, do not treat it as
    # a qualification answer. The main routing policy handles it.
    question_markers = (
        "سعر",
        "بكام",
        "تكلفه",
        "التكلفه",
        "ايه مميزات",
        "ما هي مميزات",
        "هل يدعم",
        "هل بيدعم",
        "بيشتغل ازاي",
        "ازاي",
        "ممكن اعرف",
        "عايز اعرف",
        "عاوزه اعرف",
        "عايزة اعرف",
        "اشرح",
    )

    normalized_query = query.casefold()

    if any(marker in normalized_query for marker in question_markers):
        return False

    # Very short answers are common during qualification:
    # "3", "3 فروع", "ملابس", "حاليًا Excel".
    # This check is only a fallback; it is not a semantic classifier.
    return len(query) <= 80


def _select_effective_route(
    request: RouterRequest,
) -> tuple[str, str]:
    """
    Select the normal route first, then optionally resume an active
    lead qualification flow for a likely short answer.
    """

    decision = select_route(request)

    if decision.route_name == ROUTE_COMPOUND:
        return decision.route_name, decision.reason

    if _is_likely_qualification_answer(
        request=request,
        proposed_route=decision.route_name,
    ):
        return (
            ROUTE_LEAD_QUALIFICATION,
            (
                "Resuming active lead qualification because the "
                "message appears to answer the pending question."
            ),
        )

    return decision.route_name, decision.reason


# ============================================================
# 2. ROUTING NODE
# ============================================================

def route_node(state: AgentRouterState) -> dict[str, Any]:
    """Choose a route and save the decision in graph state."""

    request = state["request"]

    route_name, routing_reason = _select_effective_route(request)

    return {
        "route_name": route_name,
        "routing_reason": routing_reason,
        "error": None,
    }


def route_branch(state: AgentRouterState) -> str:
    """Choose between normal execution and compound orchestration."""

    if state["route_name"] == ROUTE_COMPOUND:
        return "compound"

    return "single"


# ============================================================
# 3. BUILD A REQUEST FOR ONE SUBQUERY
# ============================================================

def _build_subrequest(
    request: RouterRequest,
    subquery: SubQuery,
    route_name: str,
    task_index: int,
) -> RouterRequest:
    """Build an independent RouterRequest for one decomposed task."""

    understanding_data = request.understanding.model_dump()

    action_by_route = {
        "handoff": "handoff",
        "clarification": "clarify",
        "lead_qualification": "lead_qualification",
        "objection": "objection",
        "rag": "rag",
        "conversation": "direct_response",
        "out_of_scope": "out_of_scope",
    }

    needs_clarification = route_name == "clarification"

    if needs_clarification:
        ambiguity_type = "unclear_intent"
        clarification_question = (
            "ممكن توضح قصدك أكتر عشان أقدر أساعدك بشكل صحيح؟"
        )
        next_action = "clarify"
    else:
        ambiguity_type = "none"
        clarification_question = None
        next_action = action_by_route.get(route_name, "clarify")

    requires_retrieval = (
        subquery.requires_retrieval and not needs_clarification
    )

    understanding_data.update(
        {
            "original_query": subquery.query,
            "normalized_query": subquery.query,
            "intent": subquery.intent,
            "secondary_intents": [],
            "domain": subquery.domain,
            "products": subquery.products,
            "topics": subquery.topics,
            "query_type": "single",
            "ambiguity_type": ambiguity_type,
            "needs_clarification": needs_clarification,
            "clarification_question": clarification_question,
            "rewritten_query": subquery.query,
            "sub_queries": [],
            "next_action": next_action,
            "requires_retrieval": requires_retrieval,
            "guardrail_flags": list(
                request.understanding.guardrail_flags
            ),
        }
    )

    sub_understanding = type(
        request.understanding
    ).model_validate(understanding_data)

    sub_metadata = dict(request.metadata)
    sub_metadata.update(
        {
            "parent_query": request.original_query,
            "task_index": task_index,
            "task_query": subquery.query,
            "task_route": route_name,
        }
    )

    return RouterRequest(
        original_query=subquery.query,
        understanding=sub_understanding,
        conversation_context=request.conversation_context,
        metadata=sub_metadata,
    )


# ============================================================
# 4. SAFE HANDLER EXECUTION
# ============================================================

def _execute_one(
    request: RouterRequest,
    registry: HandlerRegistry,
    route_name: str,
    routing_reason: str,
) -> HandlerResult:
    """Execute one registered handler safely."""

    try:
        handler = registry.get(route_name)

    except HandlerNotFoundError:
        logger.warning(
            "No handler registered for route '%s'.",
            route_name,
        )

        return HandlerResult(
            handler_name="agent_router",
            success=False,
            error_code="HANDLER_NOT_REGISTERED",
            metadata={
                "route_name": route_name,
                "routing_reason": routing_reason,
            },
        )

    try:
        result = handler.handle(request)

        if not isinstance(result, HandlerResult):
            logger.error(
                "Handler '%s' returned an invalid result type.",
                route_name,
            )

            return HandlerResult(
                handler_name="agent_router",
                success=False,
                error_code="INVALID_HANDLER_RESULT",
                metadata={
                    "route_name": route_name,
                    "routing_reason": routing_reason,
                },
            )

        # Preserve handler metadata, including lead updates, evidence,
        # and output_type, while adding routing diagnostics.
        result.metadata = {
            **result.metadata,
            "route_name": route_name,
            "routing_reason": routing_reason,
        }

        return result

    except Exception:
        logger.exception(
            "Handler execution failed for route '%s'.",
            route_name,
        )

        return HandlerResult(
            handler_name="agent_router",
            success=False,
            error_code="HANDLER_EXECUTION_FAILED",
            metadata={
                "route_name": route_name,
                "routing_reason": routing_reason,
            },
        )


# ============================================================
# 5. EXECUTE A SINGLE REQUEST
# ============================================================

def execute_handler_node(
    state: AgentRouterState,
    registry: HandlerRegistry,
) -> dict[str, Any]:
    """Execute the handler for a normal, single request."""

    route_name = state["route_name"]
    routing_reason = state["routing_reason"]
    request = state["request"]

    if not route_name:
        result = HandlerResult(
            handler_name="agent_router",
            success=False,
            error_code="ROUTE_NOT_SELECTED",
        )

        return {
            "error": "ROUTE_NOT_SELECTED",
            "handler_result": result,
        }

    result = _execute_one(
        request=request,
        registry=registry,
        route_name=route_name,
        routing_reason=routing_reason or "",
    )

    return {
        "handler_result": result,
        "error": result.error_code,
    }


# ============================================================
# 6. EXECUTE A COMPOUND REQUEST
# ============================================================

def execute_compound_node(
    state: AgentRouterState,
    registry: HandlerRegistry,
) -> dict[str, Any]:
    """
    Route and execute each subquery independently.

    Preserve each task's structured metadata, including RAG evidence,
    so the downstream ResponseOrchestrator can synthesize one answer.
    """

    request = state["request"]
    subqueries = request.understanding.sub_queries

    if len(subqueries) < 2:
        result = HandlerResult(
            handler_name="compound_orchestrator",
            success=False,
            error_code="INVALID_COMPOUND_REQUEST",
            metadata={
                "parent_query": request.original_query,
                "subquery_count": len(subqueries),
                "task_results": [],
                "output_type": "compound_results",
            },
        )

        return {
            "handler_result": result,
            "error": result.error_code,
        }

    task_results: list[dict[str, Any]] = []

    for index, subquery in enumerate(subqueries, start=1):
        decision_route = "unknown"
        routing_reason = ""

        try:
            decision = select_subquery_route(subquery)

            decision_route = decision.route_name
            routing_reason = decision.reason

            subrequest = _build_subrequest(
                request=request,
                subquery=subquery,
                route_name=decision_route,
                task_index=index,
            )

            result = _execute_one(
                request=subrequest,
                registry=registry,
                route_name=decision_route,
                routing_reason=routing_reason,
            )

        except Exception:
            # A failed subtask must not stop the remaining tasks.
            logger.exception(
                "Failed to process compound subquery %s: %s",
                index,
                subquery.query,
            )

            task_results.append(
                {
                    "task_index": index,
                    "query": subquery.query,
                    "route_name": decision_route,
                    "routing_reason": routing_reason,
                    "success": False,
                    "response_text": "",
                    "metadata": {},
                    "error_code": "SUBQUERY_PROCESSING_FAILED",
                    "handoff_required": False,
                }
            )

            continue

        result_metadata = dict(result.metadata)
        response_text = (result.response_text or "").strip()

        output_type = result_metadata.get("output_type")
        evidence = result_metadata.get("evidence", [])

        # RAG evidence is a valid intermediate result even though
        # it is not yet a polished customer-facing answer.
        has_evidence = (
            output_type == "retrieved_evidence"
            and isinstance(evidence, list)
            and any(
                isinstance(item, dict)
                and isinstance(item.get("content"), str)
                and item["content"].strip()
                for item in evidence
            )
        )

        # A task is usable if it succeeded and returned either
        # structured evidence or a non-empty response.
        task_success = result.success and (
            has_evidence or bool(response_text)
        )

        task_error = result.error_code

        if not task_success and not task_error:
            task_error = (
                "NO_RETRIEVAL_EVIDENCE"
                if result.success and output_type == "retrieved_evidence"
                else "EMPTY_HANDLER_RESPONSE"
            )

        # Do not copy raw RAG evidence into response_text.
        # The evidence remains available in structured metadata.
        customer_text = (
            ""
            if output_type == "retrieved_evidence"
            else response_text
        )

        task_results.append(
            {
                "task_index": index,
                "query": subquery.query,
                "route_name": decision_route,
                "routing_reason": routing_reason,
                "success": task_success,
                "response_text": customer_text,
                "metadata": result_metadata,
                "error_code": task_error,
                "handoff_required": result.handoff_required,
            }
        )

    # Preserve the original order of the decomposed questions.
    successful_results = [
        item for item in task_results if item["success"]
    ]

    failed_results = [
        item for item in task_results if not item["success"]
    ]

    # Do not concatenate raw evidence or intermediate handler outputs.
    # ResponseOrchestrator is responsible for preparing the final answer.
    final_result = HandlerResult(
        handler_name="compound_orchestrator",
        success=bool(successful_results) and not failed_results,
        response_text="",
        handoff_required=any(
            item["handoff_required"]
            for item in task_results
        ),
        error_code=(
            "PARTIAL_COMPOUND_FAILURE"
            if failed_results and successful_results
            else (
                "COMPOUND_EXECUTION_FAILED"
                if failed_results
                else None
            )
        ),
        metadata={
            "parent_query": request.original_query,
            "subquery_count": len(subqueries),
            "successful_count": len(successful_results),
            "failed_count": len(failed_results),
            "task_results": task_results,
            "output_type": "compound_results",
        },
    )

    return {
        "handler_result": final_result,
        "error": final_result.error_code,
    }


# ============================================================
# 7. BUILD AND COMPILE THE GRAPH
# ============================================================

def build_graph(registry: HandlerRegistry):
    """Build and compile the routing workflow."""

    builder = StateGraph(AgentRouterState)

    builder.add_node("route", route_node)

    builder.add_node(
        "execute_handler",
        lambda state: execute_handler_node(state, registry),
    )

    builder.add_node(
        "execute_compound",
        lambda state: execute_compound_node(state, registry),
    )

    builder.add_edge(START, "route")

    builder.add_conditional_edges(
        "route",
        route_branch,
        {
            "single": "execute_handler",
            "compound": "execute_compound",
        },
    )

    builder.add_edge("execute_handler", END)
    builder.add_edge("execute_compound", END)

    return builder.compile()
