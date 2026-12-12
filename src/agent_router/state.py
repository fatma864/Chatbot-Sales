
"""Shared state for the LangGraph-based Agent Router."""

from __future__ import annotations

from typing import TypedDict

from src.agent_router.contracts import (
    HandlerResult,
    RouterRequest,
)


class AgentRouterState(TypedDict):
    """Data carried between nodes during one routing execution."""

    request: RouterRequest
    route_name: str | None
    routing_reason: str | None
    handler_result: HandlerResult | None
    error: str | None