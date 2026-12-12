
"""Schemas for the query understanding layer."""

from __future__ import annotations

from enum import Enum
from typing_extensions import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Intent(str, Enum):
    GREETING = "greeting"
    ASK_INFORMATION = "ask_information"
    OBJECTION = "objection"
    COMPARISON = "comparison"
    RECOMMENDATION = "recommendation"
    QUALIFICATION = "qualification"
    PURCHASE_INTENT = "purchase_intent"
    DEMO_REQUEST = "demo_request"
    SUPPORT_REQUEST = "support_request"
    MAINTENANCE_REQUEST = "maintenance_request"
    TRAINING_REQUEST = "training_request"
    INTEGRATION_REQUEST = "integration_request"
    DATA_MIGRATION_REQUEST = "data_migration_request"
    HANDOFF_REQUEST = "handoff_request"
    GENERAL_CONVERSATION = "general_conversation"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"


class Domain(str, Enum):
    PRODUCT_CAPABILITY = "product_capability"
    BUSINESS_USE_CASE = "business_use_case"
    PRODUCT_INFORMATION = "product_information"
    COMPANY_INFORMATION = "company_information"
    COMPANY_SERVICES = "company_services"
    PRICING = "pricing"
    SUPPORT_POLICY = "support_policy"
    MAINTENANCE_POLICY = "maintenance_policy"
    TRAINING = "training"
    INTEGRATION = "integration"
    DATA_MIGRATION = "data_migration"
    PURCHASING = "purchasing"
    GENERAL_INFORMATION = "general_information"
    UNKNOWN = "unknown"


class Product(str, Enum):
    SELECT_POS = "Select POS"
    SELECT_ERP = "Select ERP"
    SELECT_CODE = "Select Code"


class QueryType(str, Enum):
    SINGLE = "single"
    COMPOUND = "compound"
    FOLLOW_UP = "follow_up"


class AmbiguityType(str, Enum):
    NONE = "none"
    UNCLEAR_INTENT = "unclear_intent"
    UNCLEAR_PRODUCT = "unclear_product"
    UNCLEAR_REFERENCE = "unclear_reference"
    MISSING_INFORMATION = "missing_information"
    MULTIPLE_INTERPRETATIONS = "multiple_interpretations"


class UnderstandingMethod(str, Enum):
    RULES = "rules"
    LLM = "llm"
    RULES_AND_LLM = "rules_and_llm"
    RULES_FALLBACK = "rules_fallback"
    FALLBACK = "fallback"


class NextAction(str, Enum):
    GREETING = "greeting"
    RAG = "rag"
    FAQ = "faq"
    OBJECTION = "objection"
    LEAD_QUALIFICATION = "lead_qualification"
    CLARIFY = "clarify"
    HANDOFF = "handoff"
    DECOMPOSE = "decompose"
    DIRECT_RESPONSE = "direct_response"
    OUT_OF_SCOPE = "out_of_scope"


class SubQuery(BaseModel):
    """A standalone question extracted from a compound message."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    intent: Intent = Intent.ASK_INFORMATION
    domain: Domain = Domain.UNKNOWN
    products: list[Product] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    requires_retrieval: bool = True


class UnderstandingResult(BaseModel):
    """Validated output of the query understanding layer."""

    model_config = ConfigDict(extra="forbid")

    original_query: str = Field(min_length=1)
    normalized_query: str = Field(min_length=1)

    intent: Intent = Intent.UNKNOWN
    secondary_intents: list[Intent] = Field(default_factory=list)
    domain: Domain = Domain.UNKNOWN
    products: list[Product] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    business_type: str | None = None
    business_goal: str | None = None
    problem_type: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)

    query_type: QueryType = QueryType.SINGLE
    ambiguity_type: AmbiguityType = AmbiguityType.NONE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    needs_clarification: bool = False
    clarification_question: str | None = None

    rewritten_query: str | None = None
    sub_queries: list[SubQuery] = Field(default_factory=list)

    understanding_method: UnderstandingMethod = UnderstandingMethod.FALLBACK
    next_action: NextAction = NextAction.CLARIFY

    guardrail_flags: list[str] = Field(default_factory=list)
    requires_retrieval: bool = False

    @model_validator(mode="after")
    def validate_understanding_result(self) -> Self:
        # An unknown intent must never proceed as if it were understood.
        if self.intent == Intent.UNKNOWN:
            self.needs_clarification = True

            if self.ambiguity_type == AmbiguityType.NONE:
                self.ambiguity_type = AmbiguityType.UNCLEAR_INTENT

            if not self.clarification_question:
                self.clarification_question = (
                    "ممكن توضح لي محتاج تعرف إيه بالتحديد؟"
                )

        # Compound means at least two independently answerable requests.
        if (
            self.query_type == QueryType.COMPOUND
            and len(self.sub_queries) < 2
        ):
            raise ValueError(
                "A compound query must contain at least two sub_queries."
            )

        # Clarification always takes precedence over retrieval.
        if self.needs_clarification:
            if not self.clarification_question:
                self.clarification_question = (
                    "ممكن توضح الجزء اللي محتاج تعرفه بالتحديد؟"
                )

            self.next_action = NextAction.CLARIFY
            self.requires_retrieval = False

        # Greetings do not need knowledge retrieval.
        if self.intent == Intent.GREETING and not self.needs_clarification:
            self.requires_retrieval = False

            if self.next_action == NextAction.RAG:
                self.next_action = NextAction.GREETING

        # A handoff request must not be accidentally routed to RAG.
        if (
            self.intent == Intent.HANDOFF_REQUEST
            and not self.needs_clarification
        ):
            self.next_action = NextAction.HANDOFF
            self.requires_retrieval = False

        if self.intent == Intent.OUT_OF_SCOPE:
            self.next_action = NextAction.OUT_OF_SCOPE
            self.requires_retrieval = False

        return self


class LLMQueryAnalysis(BaseModel):
    """Compatibility schema for consumers using the legacy model."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent = Intent.UNKNOWN
    secondary_intents: list[Intent] = Field(default_factory=list)
    domain: Domain = Domain.UNKNOWN
    products: list[Product] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    business_type: str | None = None
    business_goal: str | None = None
    problem_type: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)

    query_type: QueryType = QueryType.SINGLE
    ambiguity_type: AmbiguityType = AmbiguityType.NONE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_question: str | None = None
