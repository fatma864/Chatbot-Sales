
"""Main entry point for the LangGraph-based Agent Router."""

from __future__ import annotations

import logging

from src.agent_router.contracts import (
    HandlerResult,
    RouterRequest,
)
from src.agent_router.graph import build_graph
from src.agent_router.registry import HandlerRegistry


logger = logging.getLogger(__name__)


class AgentRouter:
    """Run the routing workflow and return the handler result."""

    def __init__(self, registry: HandlerRegistry) -> None:
        self._registry = registry
        self._graph = build_graph(registry)

    def route(self, request: RouterRequest) -> HandlerResult:
        """Execute the graph for one incoming request."""

        initial_state = {
            "request": request,
            "route_name": None,
            "routing_reason": None,
            "handler_result": None,
            "error": None,
        }

        try:
            final_state = self._graph.invoke(initial_state)

        except Exception:
            logger.exception("Agent Router graph execution failed.")

            return HandlerResult(
                handler_name="agent_router",
                success=False,
                error_code="GRAPH_EXECUTION_FAILED",
                metadata={},
            )

        result = final_state.get("handler_result")

        if not isinstance(result, HandlerResult):
            logger.error(
                "Graph completed without a valid HandlerResult."
            )

            return HandlerResult(
                handler_name="agent_router",
                success=False,
                error_code="INVALID_GRAPH_RESULT",
                metadata={
                    "route_name": final_state.get("route_name"),
                    "routing_reason": final_state.get("routing_reason"),
                    "graph_error": final_state.get("error"),
                },
            )

        return result