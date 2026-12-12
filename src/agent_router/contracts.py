
"""
Shared contracts for the modular Agent Router.

Responsibilities:
- Define the request passed to the router and handlers.
- Define the routing decision returned by routing policies.
- Define a consistent result returned by every handler.
- Define the common interface that handlers must implement.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.query_understanding.schemas import UnderstandingResult


# ============================================================
# ROUTER REQUEST
# ============================================================

class RouterRequest(BaseModel):
    """
    Represents an incoming request to the Agent Router.

    The request contains the original customer message,
    the existing query-understanding result, and conversation
    context needed by downstream handlers.
    """

    model_config = ConfigDict(extra="forbid")

    original_query: str = Field(
        min_length=1,
        description="The original customer message.",
    )

    understanding: UnderstandingResult = Field(
        description="The structured query-understanding result.",
    )

    conversation_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Available conversation history and context.",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional internal request metadata.",
    )


# ============================================================
# ROUTE DECISION
# ============================================================

class RouteDecision(BaseModel):
    """
    Represents the routing policy's decision.

    The policy selects a route; the router is responsible
    for finding and invoking the corresponding handler.
    """

    model_config = ConfigDict(extra="forbid")

    route_name: str = Field(
        min_length=1,
        description="Name of the selected handler route.",
    )

    reason: str = Field(
        min_length=1,
        description="Reason for selecting this route.",
    )


# ============================================================
# HANDLER RESULT
# ============================================================

class HandlerResult(BaseModel):
    """
    Standard result returned by a handler.

    A handler should return this model instead of returning
    an unstructured dictionary or a plain string.
    """

    model_config = ConfigDict(extra="forbid")

    response_text: str = Field(
        default="",
        description="The response intended for the customer.",
    )

    handler_name: str = Field(
        min_length=1,
        description="Name of the handler that produced the result.",
    )

    success: bool = Field(
        description="Whether the handler completed its operation.",
    )

    handoff_required: bool = Field(
        default=False,
        description="Whether the request needs human handoff.",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional execution details.",
    )

    error_code: str | None = Field(
        default=None,
        description="Machine-readable error code, if applicable.",
    )


# ============================================================
# HANDLER INTERFACE
# ============================================================

class Handler(Protocol):
    """
    Common interface for all Agent Router handlers.

    Every registered handler must expose a handle() method
    accepting RouterRequest and returning HandlerResult.
    """

    def handle(
        self,
        request: RouterRequest,
    ) -> HandlerResult:
        ...