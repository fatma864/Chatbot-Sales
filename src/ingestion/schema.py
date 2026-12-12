

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


IntentName = Literal[
    "product_capability",
    "business_use_case",
    "objection",
    "comparison",
    "company_information",
    "company_services",
    "product_information",
    "pricing",
    "demo_request",
    "support",
    "maintenance",
    "training",
    "integration",
    "data_migration",
    "handoff",
    "purchase_intent",
    "general_information",
    "greeting",
    "qualification",
    "out_of_scope",
]

ProductName = Literal[
    "Select POS",
    "Select ERP",
    "Select Code",
]


class LLMQueryAnalysis(BaseModel):
    """Structured result returned by the query-understanding LLM."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentName = Field(
        description=(
            "The primary intent of the customer's current message. "
            "Must be one of the defined IntentName values."
        ),
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the detected intent, from 0 to 1.",
    )

    products: list[ProductName] = Field(
        default_factory=list,
        description=(
            "Products explicitly mentioned in the current customer message. "
            "Use conversation history to resolve a reference only when "
            "the current message clearly refers to a previously mentioned "
            "product. Do not infer products from topics."
        ),
    )

    topics: list[str] = Field(
        default_factory=list,
        description=(
            "Topic names from the allowed taxonomy topic list only."
        ),
    )

    needs_clarification: bool = Field(
        default=False,
        description=(
            "True only when ambiguity materially prevents reliable "
            "understanding or routing."
        ),
    )

    clarification_question: str | None = Field(
        default=None,
        description=(
            "One short Arabic clarification question when needed; "
            "otherwise null."
        ),
    )

    rewritten_query: str | None = Field(
        default=None,
        description=(
            "A standalone Arabic search query when rewriting is necessary, "
            "especially for context-dependent follow-up questions. "
            "Otherwise null. Preserve the customer's original meaning."
        ),
    )
