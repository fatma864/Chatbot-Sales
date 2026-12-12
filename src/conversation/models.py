
"""Data models for conversation and lead management."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4


def generate_id() -> str:
    """Generate a unique ID for a stored entity."""
    return str(uuid4())


def current_time() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(timezone.utc)


@dataclass
class Customer:
    """Represent a customer who may have multiple conversations."""

    customer_id: str = field(default_factory=generate_id)
    channel: str | None = None
    external_id: str | None = None
    created_at: datetime = field(default_factory=current_time)


@dataclass
class Conversation:
    """Represent one conversation belonging to a customer."""

    conversation_id: str = field(default_factory=generate_id)
    customer_id: str = ""
    channel: str = "streamlit"
    status: str = "active"
    context: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=current_time)
    updated_at: datetime = field(default_factory=current_time)


@dataclass
class Message:
    """Represent one message inside a conversation."""

    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    message_id: str = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=current_time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LeadProfile:
    """Represent the sales qualification data for a conversation."""

    conversation_id: str
    lead_id: str = field(default_factory=generate_id)

    business_type: str | None = None
    interested_products: list[str] = field(default_factory=list)

    branch_count: int | None = None
    warehouse_count: int | None = None

    needs: list[str] = field(default_factory=list)
    pending_question: str | None = None

    status: str = "in_progress"
    notes: str | None = None

    created_at: datetime = field(default_factory=current_time)
    updated_at: datetime = field(default_factory=current_time)
