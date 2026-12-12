
"""Query Understanding Orchestrator for Select Code Sales Chatbot."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.query_understanding.rules import analyze_with_rules, detect_products
from src.query_understanding.schemas import (
    Intent,
    Domain,
    Product,
    QueryType,
    AmbiguityType,
    UnderstandingMethod,
    NextAction,
    SubQuery,
    UnderstandingResult,
)

logger = logging.getLogger(__name__)

VALID_INTENTS = {item.value for item in Intent}
VALID_DOMAINS = {item.value for item in Domain}
VALID_PRODUCTS = {item.value for item in Product}
VALID_QUERY_TYPES = {item.value for item in QueryType}
VALID_AMBIGUITY_TYPES = {item.value for item in AmbiguityType}
VALID_UNDERSTANDING_METHODS = {
    item.value for item in UnderstandingMethod
}
VALID_NEXT_ACTIONS = {item.value for item in NextAction}


ANALYSIS_SYSTEM_PROMPT = """
أنت مكوّن فهم رسائل العملاء في شات بوت مبيعات Select Code.
حلّل الرسالة الحالية مع سياق المحادثة، وأخرج بيانات منظمة فقط.
لا تجب عن العميل ولا تخترع معلومات عن الشركة أو منتجاتها.

استخرج:
intent, secondary_intents, domain, products, topics,
business_type, business_goal, problem_type, required_capabilities,
query_type, ambiguity_type, confidence, needs_clarification,
clarification_question.

النوايا المسموحة:
greeting, ask_information, objection, comparison, recommendation,
qualification, purchase_intent, demo_request, support_request,
maintenance_request, training_request, integration_request,
data_migration_request, handoff_request, general_conversation,
out_of_scope, unknown.

المجالات المسموحة:
product_capability, business_use_case, product_information,
company_information, company_services, pricing, support_policy,
maintenance_policy, training, integration, data_migration,
purchasing, general_information, unknown.

المنتجات المعتمدة:
Select POS, Select ERP, Select Code.

قواعد الفهم:
- افهم المعنى والسياق، ولا تعتمد على تطابق الكلمات وحدها.
- السؤال عن السعر وحده ليس نية شراء.
- ميزة منتج محدد تصنف غالبًا product_capability.
- recommendation تعني أن العميل يريد ترشيح حل يناسب احتياجه.
- لا تستنتج منتجًا بعينه من نشاط العميل فقط.
- استخرج نشاط العميل وهدفه ومشكلاته واحتياجاته الدلالية.
- required_capabilities تصف احتياج العميل ولا تثبت دعم المنتج لها.
- استخدم null أو قوائم فارغة عند غياب الأدلة.
- إذا كانت الرسالة متابعة، استخدم السياق لحل المرجع عند وجود دليل.
- لا تعتبر آخر منتج ذُكر هو المقصود تلقائيًا.
- compound يعني طلبين مستقلين أو أكثر، لا مجرد عدة تفاصيل.
- إذا كان المعنى واضحًا، لا تطلب توضيحًا بلا داعٍ.
- إذا كان intent غير مفهوم فعلًا، استخدم unknown واطلب توضيحًا.
- إذا اجتمعت تحية مع سؤال، تكون النية الأساسية هي السؤال.
- طلب التواصل مع موظف صراحةً يصنف handoff_request.
- إذا كان العميل يريد نظامًا مناسبًا لنشاطه أو حلًا لمشكلة
  في إدارته، استخرج business_type وbusiness_goal وproblem_type
  وrequired_capabilities متى توفرت أدلة عليها.
- لا تعتبر نقص تفاصيل احتياج العميل وحده غموضًا يمنع التأهيل البيعي.
- لا تخترع معلومات أو قدرات عن منتجات الشركة.
"""

REWRITE_SYSTEM_PROMPT = """
أعد صياغة سؤال المتابعة ليصبح واضحًا للبحث في قاعدة المعرفة.
استبدل الضمير أو المرجع فقط إذا كان المقصود واضحًا من السياق.
حافظ على المعنى والنفي والشروط والمقارنة واللهجة الأصلية.
لا تضف معلومات ولا تخترع اسم منتج.
إذا كان المرجع غير واضح، اتركه دون تخمين.
أخرج rewritten_query فقط.
"""

DECOMPOSITION_SYSTEM_PROMPT = """
قسّم رسالة العميل إلى طلبات مستقلة فقط إذا احتوت على سؤالين
أو أكثر يمكن الإجابة عن كل منها بصورة مستقلة.

لكل عنصر أخرج:
query, intent, domain, products, topics, requires_retrieval.

احتفظ بجميع تفاصيل العميل وقيوده ونفيه.
لا تضف أسئلة ولا تخترع منتجات.
اجعل كل سؤال فرعي مفهومًا بذاته.
لا تقسّم التحية عن السؤال أو التفاصيل التابعة للسؤال نفسه.
قرار requires_retrieval النهائي تحدده سياسة التطبيق.
"""


class QueryAnalysisOutput(BaseModel):
    """Validated structured output from semantic query analysis."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent = Intent.UNKNOWN
    secondary_intents: list[Intent] = Field(default_factory=list)
    domain: Domain = Domain.UNKNOWN
    products: list[Product] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    business_type: Optional[str] = None
    business_goal: Optional[str] = None
    problem_type: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)

    query_type: QueryType = QueryType.SINGLE
    ambiguity_type: AmbiguityType = AmbiguityType.NONE
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None

    @field_validator(
        "topics",
        "problem_type",
        "required_capabilities",
        mode="before",
    )
    @classmethod
    def normalize_string_lists(cls, values: Any) -> list[str]:
        if values is None or not isinstance(values, list):
            return []
        return list(dict.fromkeys(
            value.strip()
            for value in values
            if isinstance(value, str) and value.strip()
        ))

    @field_validator(
        "business_type",
        "business_goal",
        "clarification_question",
    )
    @classmethod
    def normalize_optional_text(
        cls, value: Optional[str]
    ) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        return value or None


class RewriteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_query: str = Field(min_length=1, max_length=4000)

    @field_validator("rewritten_query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("rewritten_query must not be empty")
        return value


class DecompositionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sub_queries: list[SubQuery] = Field(default_factory=list)


class QueryUnderstandingOrchestrator:
    """Semantic query understanding, context resolution and routing."""

    def __init__(self, *, llm: Any = None) -> None:
        self._llm = llm
        self._analysis_chain = None
        self._rewrite_chain = None
        self._decomposition_chain = None

    def _get_llm(self) -> Any:
        if self._llm is None:
            from src.config import create_llm
            self._llm = create_llm()
        return self._llm

    @staticmethod
    def _value(value: Any) -> Any:
        """Convert an Enum member to its string value when needed."""
        return value.value if hasattr(value, "value") else value

    @staticmethod
    def _context_to_text(
        context: Optional[dict[str, Any]],
    ) -> str:
        if not context:
            return "لا يوجد سياق سابق متاح."

        preferred = (
            "summary",
            "last_product",
            "last_topic",
            "last_question",
            "recent_messages",
            "customer_profile",
        )
        lines: list[str] = []
        used: set[str] = set()

        for key in preferred:
            value = context.get(key)
            if value not in (None, "", [], {}):
                lines.append(
                    f"{key}: {json.dumps(value, ensure_ascii=False, default=str)}"
                )
                used.add(key)

        for key, value in context.items():
            if key not in used and value not in (None, "", [], {}):
                lines.append(
                    f"{key}: {json.dumps(value, ensure_ascii=False, default=str)}"
                )

        return "\n".join(lines) or "لا يوجد سياق سابق متاح."

    def _make_chain(self, system_prompt: str, output_model: Any):
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            (
                "human",
                "رسالة العميل:\n{query}\n\n"
                "سياق المحادثة:\n{conversation_context}",
            ),
        ])
        return prompt | self._get_llm().with_structured_output(output_model)

    def _get_analysis_chain(self):
        if self._analysis_chain is None:
            self._analysis_chain = self._make_chain(
                ANALYSIS_SYSTEM_PROMPT,
                QueryAnalysisOutput,
            )
        return self._analysis_chain

    def _analyze_query(
        self,
        query: str,
        conversation_context: Optional[dict[str, Any]],
    ) -> QueryAnalysisOutput:
        result = self._get_analysis_chain().invoke({
            "query": query,
            "conversation_context": self._context_to_text(
                conversation_context
            ),
        })
        if isinstance(result, QueryAnalysisOutput):
            return result
        return QueryAnalysisOutput.model_validate(result)

    def _get_rewrite_chain(self):
        if self._rewrite_chain is None:
            self._rewrite_chain = self._make_chain(
                REWRITE_SYSTEM_PROMPT,
                RewriteOutput,
            )
        return self._rewrite_chain

    def _rewrite_query(
        self,
        query: str,
        conversation_context: Optional[dict[str, Any]],
    ) -> str:
        result = self._get_rewrite_chain().invoke({
            "query": query,
            "conversation_context": self._context_to_text(
                conversation_context
            ),
        })
        if isinstance(result, RewriteOutput):
            return result.rewritten_query.strip() or query
        return (
            RewriteOutput.model_validate(result).rewritten_query.strip()
            or query
        )

    def _get_decomposition_chain(self):
        if self._decomposition_chain is None:
            from langchain_core.prompts import ChatPromptTemplate

            prompt = ChatPromptTemplate.from_messages([
                ("system", DECOMPOSITION_SYSTEM_PROMPT),
                (
                    "human",
                    "رسالة العميل:\n{query}\n\n"
                    "نتيجة التحليل:\n{analysis}\n\n"
                    "سياق المحادثة:\n{conversation_context}",
                ),
            ])
            self._decomposition_chain = (
                prompt
                | self._get_llm().with_structured_output(DecompositionOutput)
            )
        return self._decomposition_chain

    @staticmethod
    def _analysis_from_rules(rule_result: Any) -> QueryAnalysisOutput:
        data = {
            "intent": QueryUnderstandingOrchestrator._value(
                getattr(rule_result, "intent", "unknown")
            ),
            "secondary_intents": [
                QueryUnderstandingOrchestrator._value(x)
                for x in (getattr(rule_result, "secondary_intents", []) or [])
            ],
            "domain": QueryUnderstandingOrchestrator._value(
                getattr(rule_result, "domain", "unknown")
            ),
            "products": [
                QueryUnderstandingOrchestrator._value(x)
                for x in (getattr(rule_result, "products", []) or [])
            ],
            "topics": getattr(rule_result, "topics", []) or [],
            "query_type": QueryUnderstandingOrchestrator._value(
                getattr(rule_result, "query_type", "single")
            ),
            "ambiguity_type": QueryUnderstandingOrchestrator._value(
                getattr(rule_result, "ambiguity_type", "none")
            ),
            "confidence": getattr(rule_result, "confidence", 0.5),
            "needs_clarification": getattr(
                rule_result, "needs_clarification", False
            ),
            "clarification_question": getattr(
                rule_result, "clarification_question", None
            ),
        }

        if data["intent"] not in VALID_INTENTS:
            data["intent"] = "unknown"
        if data["domain"] not in VALID_DOMAINS:
            data["domain"] = "unknown"
        if data["query_type"] not in VALID_QUERY_TYPES:
            data["query_type"] = "single"
        if data["ambiguity_type"] not in VALID_AMBIGUITY_TYPES:
            data["ambiguity_type"] = "none"

        try:
            return QueryAnalysisOutput.model_validate(data)
        except Exception:
            logger.exception("Rule analysis validation failed.")
            return QueryAnalysisOutput(
                intent=Intent.UNKNOWN,
                domain=Domain.UNKNOWN,
                confidence=0.0,
                needs_clarification=True,
                ambiguity_type=AmbiguityType.UNCLEAR_INTENT,
                clarification_question=(
                    "ممكن توضح لي محتاج تعرف إيه بالتحديد؟"
                ),
            )

    @staticmethod
    def _merge_with_rules(
        analysis: QueryAnalysisOutput,
        rule_result: Any,
        explicit_products: Optional[list[str]] = None,
    ) -> tuple[QueryAnalysisOutput, list[str]]:
        flags: list[str] = []
        updates: dict[str, Any] = {}

        if rule_result is None:
            return analysis, flags

        matched = getattr(rule_result, "matched_rules", []) or []

        # Preserve an explicit request to speak to a human.
        if "explicit_handoff" in matched:
            if analysis.intent != Intent.HANDOFF_REQUEST:
                if analysis.intent not in {
                    Intent.UNKNOWN,
                    Intent.GREETING,
                    Intent.GENERAL_CONVERSATION,
                    Intent.OUT_OF_SCOPE,
                }:
                    updates["secondary_intents"] = list(dict.fromkeys(
                        analysis.secondary_intents + [analysis.intent]
                    ))
                updates["intent"] = Intent.HANDOFF_REQUEST
                updates["domain"] = Domain.UNKNOWN
                flags.append("explicit_handoff_preserved")

        if explicit_products:
            products = [p for p in explicit_products if p in VALID_PRODUCTS]
            if products:
                updates["products"] = products
                flags.append("explicit_product_preserved")

        for field, flag in (
            ("business_type", "business_type_understood"),
            ("business_goal", "business_goal_understood"),
            ("problem_type", "business_problems_understood"),
            ("required_capabilities", "required_capabilities_inferred"),
        ):
            if getattr(analysis, field):
                flags.append(flag)

        try:
            data = analysis.model_dump()
            data.update(updates)
            return QueryAnalysisOutput.model_validate(data), flags
        except Exception:
            logger.exception("Semantic/rule merge validation failed.")
            return analysis, flags

    @staticmethod
    def _requires_retrieval(
        intent: Any,
        domain: Any,
        needs_clarification: bool = False,
    ) -> bool:
        intent = QueryUnderstandingOrchestrator._value(intent)
        domain = QueryUnderstandingOrchestrator._value(domain)

        if needs_clarification:
            return False

        if intent in {
            "greeting",
            "general_conversation",
            "out_of_scope",
            "handoff_request",
            "unknown",
        }:
            return False

        retrieval_domains = {
            "pricing",
            "product_capability",
            "business_use_case",
            "product_information",
            "company_information",
            "company_services",
            "support_policy",
            "maintenance_policy",
            "training",
            "integration",
            "data_migration",
        }
        retrieval_intents = {
            "ask_information",
            "objection",
            "comparison",
            "recommendation",
            "support_request",
            "maintenance_request",
            "training_request",
            "integration_request",
            "data_migration_request",
        }

        return domain in retrieval_domains or intent in retrieval_intents

    @staticmethod
    def _is_new_product_selection_request(
        query: str,
        analysis: QueryAnalysisOutput,
        explicit_products: Optional[list[str]] = None,
    ) -> bool:
        """Detect a business solution-selection request semantically."""

        if explicit_products:
            return False

        has_business_context = bool(
            analysis.business_type
            or analysis.business_goal
            or analysis.problem_type
            or analysis.required_capabilities
        )

        has_selection_intent = (
            analysis.intent == Intent.RECOMMENDATION
            or (
                analysis.intent in {
                    Intent.ASK_INFORMATION,
                    Intent.GREETING,
                    Intent.GENERAL_CONVERSATION,
                }
                and (
                    Intent.ASK_INFORMATION in analysis.secondary_intents
                    or analysis.domain == Domain.BUSINESS_USE_CASE
                )
            )
        )

        return (
            has_selection_intent
            and analysis.domain == Domain.BUSINESS_USE_CASE
            and has_business_context
        )

    def _decompose_query(
        self,
        query: str,
        conversation_context: Optional[dict[str, Any]],
        analysis: QueryAnalysisOutput,
    ) -> list[SubQuery]:
        result = self._get_decomposition_chain().invoke({
            "query": query,
            "analysis": json.dumps(
                analysis.model_dump(mode="json"),
                ensure_ascii=False,
            ),
            "conversation_context": self._context_to_text(
                conversation_context
            ),
        })

        output = (
            result
            if isinstance(result, DecompositionOutput)
            else DecompositionOutput.model_validate(result)
        )

        corrected: list[SubQuery] = []

        for item in output.sub_queries:
            query_text = item.query.strip()
            if not query_text:
                continue

            raw_intent = self._value(item.intent)
            raw_domain = self._value(item.domain)

            intent = raw_intent if raw_intent in VALID_INTENTS else "unknown"
            domain = raw_domain if raw_domain in VALID_DOMAINS else "unknown"

            explicit = detect_products(query_text)
            if explicit:
                products = [p for p in explicit if p in VALID_PRODUCTS]
            else:
                products = [
                    self._value(p)
                    for p in item.products
                    if self._value(p) in VALID_PRODUCTS
                ]

            retrieval = self._requires_retrieval(intent, domain)

            corrected.append(SubQuery(
                query=query_text,
                intent=intent,
                domain=domain,
                products=products,
                topics=item.topics,
                requires_retrieval=retrieval,
            ))

        if len(corrected) < 2:
            raise ValueError(
                "Compound decomposition must return at least two sub-queries."
            )

        return corrected

    @staticmethod
    def _select_next_action(
        intent: Any,
        domain: Any,
        query_type: Any,
        needs_clarification: bool,
        requires_retrieval: bool,
        sub_queries: Optional[list[SubQuery]] = None,
        secondary_intents: Optional[list[Any]] = None,
    ) -> str:
        intent = QueryUnderstandingOrchestrator._value(intent)
        domain = QueryUnderstandingOrchestrator._value(domain)
        query_type = QueryUnderstandingOrchestrator._value(query_type)

        secondary = {
            QueryUnderstandingOrchestrator._value(x)
            for x in (secondary_intents or [])
        }

        # 1. Explicit human handoff always wins.
        if (
            intent == "handoff_request"
            or "handoff_request" in secondary
        ):
            return "handoff"

        if intent == "out_of_scope":
            return "out_of_scope"

        # 2. Decompose independent questions.
        if query_type == "compound":
            return (
                "decompose"
                if sub_queries and len(sub_queries) >= 2
                else "clarify"
            )

        # 3. Sales qualification precedes generic clarification.
        if (
            intent in {
                "recommendation",
                "purchase_intent",
                "qualification",
                "demo_request",
            }
            or bool(
                secondary
                & {
                    "recommendation",
                    "purchase_intent",
                    "qualification",
                    "demo_request",
                }
            )
        ):
            return "lead_qualification"

        # 4. Clarify only if no higher-priority action matched.
        if needs_clarification:
            return "clarify"

        if intent == "greeting":
            return "greeting"

        if intent == "general_conversation":
            return "direct_response"

        if intent == "objection" or "objection" in secondary:
            return "objection"

        if intent == "ask_information" and domain in {
            "company_information",
            "company_services",
            "general_information",
        }:
            return "faq"

        if requires_retrieval:
            return "rag"

        if intent in {
            "ask_information",
            "comparison",
            "support_request",
            "maintenance_request",
            "training_request",
            "integration_request",
            "data_migration_request",
        }:
            return "rag"

        if intent == "unknown":
            return "clarify"

        return "direct_response"

    def _build_result(
        self,
        *,
        original_query: str,
        normalized_query: str,
        analysis: QueryAnalysisOutput,
        understanding_method: str,
        conversation_context: Optional[dict[str, Any]] = None,
        rewritten_query: Optional[str] = None,
        sub_queries: Optional[list[SubQuery]] = None,
        applied_guardrails: Optional[list[str]] = None,
    ) -> UnderstandingResult:
        flags = list(dict.fromkeys(applied_guardrails or []))

        if analysis.intent == Intent.UNKNOWN:
            analysis = analysis.model_copy(update={
                "needs_clarification": True,
                "ambiguity_type": (
                    analysis.ambiguity_type
                    if analysis.ambiguity_type != AmbiguityType.NONE
                    else AmbiguityType.UNCLEAR_INTENT
                ),
                "clarification_question": (
                    analysis.clarification_question
                    or "ممكن توضح لي محتاج تعرف إيه بالتحديد؟"
                ),
            })
            flags.append("unknown_intent_clarification")

        if (
            analysis.query_type == QueryType.COMPOUND
            and not analysis.needs_clarification
            and (not sub_queries or len(sub_queries) < 2)
        ):
            analysis = analysis.model_copy(update={
                "query_type": QueryType.SINGLE,
                "needs_clarification": True,
                "ambiguity_type": AmbiguityType.MULTIPLE_INTERPRETATIONS,
                "clarification_question": (
                    "ممكن توضح الأسئلة اللي محتاج إجابة عنها؟"
                ),
            })
            sub_queries = []
            flags.append("compound_decomposition_fallback")

        if analysis.needs_clarification:
            if not analysis.clarification_question:
                analysis = analysis.model_copy(update={
                    "clarification_question": (
                        "ممكن توضح الجزء اللي محتاج تعرفه بالتحديد؟"
                    )
                })
            sub_queries = []

        requires_retrieval = self._requires_retrieval(
            analysis.intent,
            analysis.domain,
            analysis.needs_clarification,
        )
        flags.append("retrieval_policy_applied")

        final_sub_queries = (
            (sub_queries or [])
            if analysis.query_type == QueryType.COMPOUND
            else []
        )

        next_action = self._select_next_action(
            intent=analysis.intent,
            domain=analysis.domain,
            query_type=analysis.query_type,
            needs_clarification=analysis.needs_clarification,
            requires_retrieval=requires_retrieval,
            sub_queries=final_sub_queries,
            secondary_intents=analysis.secondary_intents,
        )

        method = (
            understanding_method
            if understanding_method in VALID_UNDERSTANDING_METHODS
            else "fallback"
        )

        return UnderstandingResult(
            original_query=original_query,
            normalized_query=normalized_query,
            intent=analysis.intent,
            secondary_intents=analysis.secondary_intents,
            domain=analysis.domain,
            products=analysis.products,
            topics=analysis.topics,
            business_type=analysis.business_type,
            business_goal=analysis.business_goal,
            problem_type=analysis.problem_type,
            required_capabilities=analysis.required_capabilities,
            query_type=analysis.query_type,
            ambiguity_type=analysis.ambiguity_type,
            confidence=max(0.0, min(1.0, float(analysis.confidence))),
            needs_clarification=analysis.needs_clarification,
            clarification_question=analysis.clarification_question,
            rewritten_query=rewritten_query,
            sub_queries=final_sub_queries,
            understanding_method=method,
            next_action=next_action,
            guardrail_flags=list(dict.fromkeys(flags)),
            requires_retrieval=requires_retrieval,
        )

    def _build_clarification_fallback(
        self,
        query: str,
        normalized_query: str,
        *,
        reason: str = "analysis_unavailable",
        applied_guardrails: Optional[list[str]] = None,
    ) -> UnderstandingResult:
        ambiguity = (
            reason
            if reason in VALID_AMBIGUITY_TYPES and reason != "none"
            else "unclear_intent"
        )

        analysis = QueryAnalysisOutput(
            intent=Intent.UNKNOWN,
            domain=Domain.UNKNOWN,
            confidence=0.0,
            needs_clarification=True,
            ambiguity_type=ambiguity,
            clarification_question=(
                "ممكن توضح سؤالك أو تقول لي محتاج تعرف إيه بالتحديد؟"
            ),
        )

        flags = list(applied_guardrails or [])
        flags.append("unknown_intent_clarification")

        return self._build_result(
            original_query=query or " ",
            normalized_query=normalized_query or " ",
            analysis=analysis,
            understanding_method="fallback",
            applied_guardrails=flags,
        )

    def understand(
        self,
        query: str,
        conversation_context: Optional[dict[str, Any]] = None,
    ) -> UnderstandingResult:
        original_query = query if isinstance(query, str) else ""
        trimmed = original_query.strip()
        flags: list[str] = []

        if not trimmed:
            return self._build_clarification_fallback(
                original_query,
                " ",
                reason="missing_information",
                applied_guardrails=["empty_input_handled"],
            )

        normalized_query = trimmed

        try:
            rule_result = analyze_with_rules(
                trimmed,
                conversation_context=conversation_context,
            )
        except Exception:
            logger.exception("Rule-based preprocessing failed.")
            rule_result = None

        matched_rules = getattr(rule_result, "matched_rules", []) or []
        explicit_products = detect_products(trimmed)

        # Pure greetings do not need an LLM call.
        if "pure_greeting" in matched_rules:
            rule_analysis = self._analysis_from_rules(rule_result)
            if rule_analysis.intent == Intent.GREETING:
                return self._build_result(
                    original_query=original_query,
                    normalized_query=normalized_query,
                    analysis=rule_analysis,
                    understanding_method="rules",
                    applied_guardrails=["pure_greeting_handled"],
                )

        # Semantic analysis is the primary interpretation step.
        try:
            analysis = self._analyze_query(trimmed, conversation_context)
            method = "rules_and_llm" if rule_result is not None else "llm"
        except Exception:
            logger.exception("LLM query analysis failed.")

            if rule_result is not None and bool(
                getattr(rule_result, "matched", False)
            ):
                analysis = self._analysis_from_rules(rule_result)
                method = "rules_fallback"
                flags.append("llm_analysis_fallback")
            else:
                return self._build_clarification_fallback(
                    original_query,
                    normalized_query,
                    applied_guardrails=flags,
                )

        analysis, merge_flags = self._merge_with_rules(
            analysis,
            rule_result,
            explicit_products or None,
        )
        flags.extend(merge_flags)

        # Detect a new solution-selection request before clarification
        # handling. Missing sales details belong to lead qualification.
        new_selection = self._is_new_product_selection_request(
            trimmed,
            analysis,
            explicit_products,
        )

        if new_selection:
            analysis = analysis.model_copy(update={
                "intent": Intent.RECOMMENDATION,
                "domain": Domain.BUSINESS_USE_CASE,
                "products": [],
                "query_type": QueryType.SINGLE,
                "needs_clarification": False,
                "ambiguity_type": AmbiguityType.NONE,
                "clarification_question": None,
            })
            flags.extend([
                "new_product_selection_request_detected",
                "context_product_not_carried_over",
                "sales_qualification_before_clarification",
            ])

        rewritten_query: Optional[str] = None

        # Resolve context-dependent follow-ups.
        if (
            analysis.query_type == QueryType.FOLLOW_UP
            and not new_selection
        ):
            if not conversation_context:
                analysis = analysis.model_copy(update={
                    "needs_clarification": True,
                    "ambiguity_type": AmbiguityType.UNCLEAR_REFERENCE,
                    "clarification_question": (
                        "ممكن توضح تقصد أنهي منتج أو موضوع؟ "
                        "مش ظاهر عندي سياق كفاية من الرسائل السابقة."
                    ),
                })
                flags.append("follow_up_without_context")
            else:
                try:
                    candidate = self._rewrite_query(
                        trimmed,
                        conversation_context,
                    ).strip()

                    if candidate and candidate != trimmed:
                        rewritten_query = candidate
                        normalized_query = candidate
                        flags.append("follow_up_rewrite_applied")

                        resolved = self._analyze_query(
                            candidate,
                            conversation_context,
                        )

                        resolved_products = [
                            p for p in resolved.products
                            if self._value(p) in VALID_PRODUCTS
                        ]

                        if explicit_products:
                            resolved_products = [
                                Product(p)
                                for p in explicit_products
                                if p in VALID_PRODUCTS
                            ]

                        analysis = resolved.model_copy(update={
                            "query_type": QueryType.FOLLOW_UP,
                            "products": resolved_products,
                            "secondary_intents": list(dict.fromkeys(
                                analysis.secondary_intents
                                + resolved.secondary_intents
                            )),
                            "business_type": (
                                resolved.business_type
                                or analysis.business_type
                            ),
                            "business_goal": (
                                resolved.business_goal
                                or analysis.business_goal
                            ),
                            "problem_type": list(dict.fromkeys(
                                analysis.problem_type
                                + resolved.problem_type
                            )),
                            "required_capabilities": list(dict.fromkeys(
                                analysis.required_capabilities
                                + resolved.required_capabilities
                            )),
                        })

                except Exception:
                    logger.exception("Follow-up resolution failed.")
                    flags.append("follow_up_rewrite_fallback")

                    if analysis.confidence < 0.5:
                        analysis = analysis.model_copy(update={
                            "needs_clarification": True,
                            "ambiguity_type": AmbiguityType.UNCLEAR_REFERENCE,
                            "clarification_question": (
                                "ممكن توضح تقصد أنهي منتج أو موضوع؟"
                            ),
                        })

        # Explicit products in the current message take precedence.
        if explicit_products:
            analysis = analysis.model_copy(update={
                "products": [
                    Product(p)
                    for p in explicit_products
                    if p in VALID_PRODUCTS
                ]
            })

        sub_queries: list[SubQuery] = []

        if (
            analysis.query_type == QueryType.COMPOUND
            and not analysis.needs_clarification
        ):
            try:
                sub_queries = self._decompose_query(
                    normalized_query,
                    conversation_context,
                    analysis,
                )
            except Exception:
                logger.exception("Compound-query decomposition failed.")
                flags.append("compound_decomposition_fallback")

                if analysis.confidence >= 0.5:
                    analysis = analysis.model_copy(update={
                        "query_type": QueryType.SINGLE,
                    })
                else:
                    analysis = analysis.model_copy(update={
                        "query_type": QueryType.SINGLE,
                        "needs_clarification": True,
                        "ambiguity_type": (
                            AmbiguityType.MULTIPLE_INTERPRETATIONS
                        ),
                        "clarification_question": (
                            "ممكن توضح الأسئلة اللي محتاج إجابة عنها؟"
                        ),
                    })
                sub_queries = []

        return self._build_result(
            original_query=original_query,
            normalized_query=normalized_query,
            analysis=analysis,
            understanding_method=method,
            conversation_context=conversation_context,
            rewritten_query=rewritten_query,
            sub_queries=sub_queries,
            applied_guardrails=flags,
        )


_default_orchestrator: Optional[QueryUnderstandingOrchestrator] = None


def understand_query(
    query: str,
    conversation_context: Optional[dict[str, Any]] = None,
) -> UnderstandingResult:
    """Public entry point used by the rest of the application."""
    global _default_orchestrator

    if _default_orchestrator is None:
        _default_orchestrator = QueryUnderstandingOrchestrator()

    return _default_orchestrator.understand(
        query=query,
        conversation_context=conversation_context,
    )


def reset_default_orchestrator() -> None:
    """Reset the cached orchestrator and its LLM chains."""
    global _default_orchestrator
    _default_orchestrator = None
