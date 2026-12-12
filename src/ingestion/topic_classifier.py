
"""LLM-based semantic topic classification with evidence-based review.

Responsibilities:
- Classify chunks with the approved topic taxonomy.
- Review the full taxonomy for missing topics.
- Validate quotations with Markdown-aware normalization.
- Apply conservative, topic-specific semantic guardrails.
- Apply a narrow deterministic fallback for explicit expense management.
- Return accepted and rejected evidence for auditing.
- Preserve the existing classify_chunk_topics() entry point.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.ingestion.topic_definitions import ALLOWED_TOPICS, TOPIC_DEFINITIONS
from src.llm.llm_factory import create_llm


# ---------------------------------------------------------------------------
# Structured-output schemas
# ---------------------------------------------------------------------------

class TopicEvidence(BaseModel):
    """A proposed topic supported by a quotation from the chunk."""

    topic: str = Field(
        description="An exact label from the approved topic taxonomy."
    )
    evidence: str = Field(
        description=(
            "One exact, contiguous, non-empty quotation copied from "
            "the chunk. Never combine separate sentences or bullets."
        )
    )


class TopicClassification(BaseModel):
    """Output of the initial classifier."""

    topic_evidence: list[TopicEvidence] = Field(
        description=(
            "All approved topics supported by direct evidence, "
            "with one supporting quotation per topic."
        )
    )
    reasoning: str = Field(
        description="Brief explanation of the classification."
    )


class TopicCoverageReview(BaseModel):
    """Output of the independent coverage reviewer."""

    topic_evidence: list[TopicEvidence] = Field(
        description=(
            "Only approved topics missing from the initial result, "
            "each with one supporting quotation."
        )
    )
    reasoning: str = Field(
        description="Brief explanation of the additional topics."
    )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

TOPIC_CLASSIFICATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a careful semantic topic classifier for Select Code's
sales chatbot.

Use ONLY the approved taxonomy and definitions supplied in the
user message. Never invent topic labels.

CLASSIFICATION RULES

1. Read the entire chunk, including headings, paragraphs, lists,
   tables and subsections.
2. Assign every topic whose definition is explicitly supported.
3. Do not classify by keyword matching alone.
4. Do not infer undocumented capabilities, services or facts.
5. Multiple topics are allowed when the chunk covers multiple subjects.
6. Match the meaning of the evidence to the exact topic definition.
7. Prefer evidence-based precision, but do not omit explicit capabilities.
8. Return an empty list only when no approved topic clearly applies.
9. Evaluate each bullet and subsection independently.
10. Use the complete taxonomy.

TOPIC BOUNDARIES

- company_profile:
  Facts about Select Code itself, including company history,
  establishment, experience, customers, business scope and services
  explicitly described as company activities.
  Product features and product structure alone do not qualify.

- product_overview:
  A substantive introduction to Select POS or Select ERP, including
  purpose, scope, intended use or a meaningful description of capabilities.
  A product name alone is insufficient.

- product_comparison:
  Requires factual comparison of Select POS and Select ERP.
  A question asking for a comparison is not a comparison.

- business_suitability:
  Evidence that connects a product or system to a business activity,
  business type, customer need, operational scenario or suitability.
  A business type mentioned without a product-fit relationship is
  insufficient.

- custom_software:
  Explicit customized software, bespoke development, tailored solutions
  or software developed or adapted according to customer requirements.

- licensing_ownership:
  Software ownership, purchase, license terms, perpetual ownership,
  one-time payment versus subscription, or ownership rights.

- company_services:
  Services explicitly provided by Select Code as a company.
  Do not confuse a product's built-in feature with a company service.

- pricing:
  Software prices, costs, packages or commercial fees.
  Do not confuse software pricing with item_pricing.

- support_maintenance:
  Technical support, maintenance or updates.

- training:
  Explicit training availability, delivery, duration or conditions.

TOPIC COVERAGE RULES

- Explicitly stated management of purchases can support purchase_management
  when consistent with its definition.
- Explicitly stated management or handling of business expenses can
  support expenses.
- Do not construct quotations by joining nonadjacent words.
- A generic mention of sales does not automatically establish
  sales_invoicing, sales returns or credit sales.
- A generic mention of inventory does not automatically establish
  item-record management, stocktaking, transfers or stock monitoring.
- A generic mention of accounts does not automatically establish
  detailed accounting or financial operations.
- Working offline supports deployment_connectivity, not external_integrations.
- Explicit mentions of users and permissions can support users_permissions.
- Explicit mentions of shifts and cashiers can support cashiers_shifts.
- Explicit mentions of backup can support backup_recovery.
- Explicit mentions of reports can support reports_analytics.
- Do not infer training from customized software or other services.
- Do not infer that a service is available unless the chunk says so.
- Software ownership does not imply fixed-asset management.
- A general list of business modules does not establish every detailed
  feature associated with those modules.

EVIDENCE RULES

1. Every proposed topic must include a quotation from the chunk.
2. Copy the wording; do not paraphrase or translate.
3. Each quotation must be one contiguous span.
4. Never combine separate bullets, sentences or passages.
5. The quotation must occur in the original chunk content.
6. Prefer the shortest quotation that fully supports the topic.
7. Markdown formatting may surround the quoted words.
8. A heading or isolated word is insufficient when a topic requires
   a substantive capability or activity.
9. The same quotation may support multiple topics only when justified.
10. Never insert words that do not appear in the source.

Return structured output with topic_evidence and concise reasoning.
""",
    ),
    (
        "human",
        """
Approved topic taxonomy:
{topic_catalog}

Section context:
{section_path}

Chunk content:
{chunk_content}
""",
    ),
])


TOPIC_COVERAGE_REVIEW_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an independent semantic coverage auditor for a sales chatbot.

Find genuinely supported topics missed by the initial classifier.
Use high recall with evidence-based precision.

MANDATORY REVIEW

1. Read the complete chunk, including headings, bullets and tables.
2. Examine every topic definition independently.
3. Find explicit facts, capabilities, limitations, services,
   commercial terms and operational activities.
4. Do not infer undocumented capabilities.
5. Return only additional topics absent from the initial classification.
6. Every topic needs an exact, contiguous quotation.
7. Do not combine nonadjacent fragments.
8. If uncertain, omit the topic.

IMPORTANT BOUNDARIES

- Company profile describes Select Code itself, not merely its products.
- Product overview requires a meaningful description of a named product.
- Product comparison requires factual comparative evidence, not a question.
- Business suitability requires an explicit product-fit relationship.
- Custom software requires evidence of customization or bespoke development.
- Licensing/ownership requires explicit ownership, purchase, licensing
  or subscription evidence.
- Generic mentions of sales, inventory and accounts do not prove every
  detailed operation associated with those modules.
- Offline operation does not prove external integrations.
- Software ownership does not prove fixed-asset management.
- A company-service heading does not prove that every possible service
  is actually offered.
- Customers or suppliers should be classified according to the approved
  definition and the actual meaning of the evidence.
- Review short commercial statements and explicit capability lists.

EXPENSES

If the chunk explicitly mentions business expenses, the topic expenses
may apply. Preserve the actual contiguous quotation. Do not manufacture
"إدارة المصروفات" when those words are not adjacent.

Return structured output with topic_evidence and concise reasoning.
""",
    ),
    (
        "human",
        """
Approved topic taxonomy:
{topic_catalog}

Section context:
{section_path}

Chunk content:
{chunk_content}

Topics already accepted by the initial classifier:
{initial_topics}

Initial classifier reasoning:
{initial_reasoning}
""",
    ),
])


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _normalize_evidence(text: str) -> str:
    """Normalize common Markdown formatting and whitespace for quote checks.

    This is a validation representation only. It does not modify the
    original chunk or the evidence returned to the caller.
    """
    if not isinstance(text, str):
        return ""

    text = text.replace("\ufeff", "").replace("\u200b", "")

    # Preserve link text but discard the Markdown destination:
    # [Select POS](https://example.com) -> Select POS
    text = re.sub(
        r"!\[([^\]]*)\]\([^)]+\)",
        r"\1",
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\([^)]+\)",
        r"\1",
        text,
    )

    # Remove HTML tags but retain their text.
    text = re.sub(r"<[^>]+>", "", text)

    # Remove common Markdown emphasis, strike-through and inline-code marks.
    text = re.sub(r"\*\*|__|~~|`+", "", text)

    # Remove heading markers.
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)

    # Remove blockquote markers.
    text = re.sub(r"(?m)^\s{0,3}>\s?", "", text)

    # Remove unordered-list markers.
    text = re.sub(r"(?m)^\s*[-+*]\s+", "", text)

    # Remove ordered-list markers.
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)

    # Normalize Markdown table separators without removing cell text.
    text = re.sub(r"(?m)^\s*\|?[\s:|-]+\|[\s:|-]*$", " ", text)

    # Normalize whitespace, including line breaks and repeated spaces.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Check whether normalized text contains at least one phrase."""
    normalized = _normalize_evidence(text).casefold()

    return any(
        _normalize_evidence(phrase).casefold() in normalized
        for phrase in phrases
    )


def _is_question_only_comparison(evidence: str) -> bool:
    """Identify evidence that only asks for a product comparison."""
    normalized = _normalize_evidence(evidence).casefold().strip()

    asks_difference = any(
        phrase in normalized
        for phrase in (
            "الفرق بين",
            "مقارنة بين",
            "difference between",
            "compare ",
        )
    )

    if not asks_difference:
        return False

    # Remove leading conversational words before checking the question.
    question_prefixes = (
        "إيه ",
        "ايه ",
        "ما ",
        "ماذا ",
        "what is ",
        "what's ",
        "what is the ",
        "what's the ",
    )

    for prefix in question_prefixes:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break

    # A short request asking for the difference is not factual evidence.
    return (
        normalized.endswith(("؟", "?"))
        or normalized.startswith(
            ("الفرق بين", "مقارنة بين", "difference between", "compare ")
        )
    )


# ---------------------------------------------------------------------------
# Semantic guardrails
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Requirement:
    """At least one phrase must appear in the selected text scope."""

    phrases: tuple[str, ...]
    scope: str = "evidence"


@dataclass(frozen=True)
class _GuardrailRule:
    """A topic is accepted only if all requirements are satisfied."""

    requirements: tuple[_Requirement, ...]
    rejection_reason: str


def _evidence(*phrases: str) -> _Requirement:
    return _Requirement(phrases=phrases, scope="evidence")


def _full(*phrases: str) -> _Requirement:
    return _Requirement(phrases=phrases, scope="full")


def _rule(
    reason: str,
    *requirements: _Requirement,
) -> _GuardrailRule:
    return _GuardrailRule(
        requirements=requirements,
        rejection_reason=reason,
    )


GUARDRAIL_RULES: dict[str, _GuardrailRule] = {
    "company_profile": _rule(
        "Company profile requires company context and a direct fact "
        "about Select Code itself.",
        _full(
            "Select Code",
            "شركة سيليكت كود",
            "سيليكت كود",
        ),
        _evidence(
            "تأسست",
            "تأسيس الشركة",
            "سنة التأسيس",
            "تاريخ التأسيس",
            "نطاق العمل",
            "مجال عمل الشركة",
            "خبرة الشركة",
            "تاريخ الشركة",
            "عملاء الشركة",
            "مقر الشركة",
            "فروع الشركة",
            "نبذة عن الشركة",
            "سنوات الخبرة",
            "عدد سنوات الخبرة",
            "years of experience",
            "company history",
            "company background",
            "company headquarters",
            "company customers",
            "established in",
            "founded in",
            "scope of work",
            "we have been",
            "our company",
        ),
    ),

    "product_overview": _rule(
        "Product overview requires a named product and a substantive "
        "description of its purpose, scope or capabilities.",
        _full("Select POS", "Select ERP"),
        _evidence(
            "يدعم",
            "إدارة",
            "يشمل",
            "يتضمن",
            "يوفر",
            "يتيح",
            "يساعد",
            "برنامج لإدارة",
            "نظام لإدارة",
            "نظام نقاط البيع",
            "نظام لتخطيط",
            "الغرض",
            "الهدف",
            "purpose",
            "capabilities",
            "modules",
            "manages",
            "supports",
            "includes",
            "designed for",
            "software for",
            "system for",
        ),
    ),

    "product_comparison": _rule(
        "Product comparison requires factual evidence about both products.",
        _full("Select POS"),
        _full("Select ERP"),
        _evidence(
            "الفرق بين",
            "مقارنة",
            "يختلف عن",
            "على عكس",
            "بينما",
            "مقابل",
            "في حين",
            "أما",
            "في المقابل",
            "أكثر من",
            "أقل من",
            "difference between",
            "comparison",
            "compared with",
            "in contrast",
            "on the other hand",
            "whereas",
            "unlike",
            "more than",
            "less than",
        ),
    ),

    "business_suitability": _rule(
        "Business suitability requires a business context and an explicit "
        "relationship between the business and product/system fit.",
        _full(
            "طبيعة النشاط",
            "احتياجات العميل",
            "احتياجاتك",
            "حجم العمليات",
            "حجم النشاط",
            "اختيار النظام",
            "النشاط التجاري",
            "نوع النشاط",
            "business activity",
            "business needs",
            "operational needs",
            "business size",
            "type of business",
        ),
        _evidence(
            "اختيار النظام المناسب",
            "حسب طبيعة النشاط",
            "حسب احتياجات العميل",
            "حسب احتياجات",
            "يعتمد على طبيعة النشاط",
            "يناسب",
            "مناسب",
            "مناسبة",
            "ملائم",
            "ملائمة",
            "يتناسب مع",
            "مناسب لـ",
            "مناسبة لـ",
            "مخصص لـ",
            "مصمم لـ",
            "يخدم",
            "الأنسب",
            "اختيار البرنامج",
            "النظام المناسب",
            "suitable for",
            "well suited",
            "designed for",
            "fits",
            "best suited",
            "appropriate for",
            "matches the needs",
        ),
    ),

    "business_requirements": _rule(
        "Business requirements require explicit qualification or "
        "requirement evidence.",
        _evidence(
            "هل لديك",
            "هل تحتاج",
            "عدد الفروع",
            "عدد المخازن",
            "عدد المستخدمين",
            "طبيعة النشاط",
            "حجم النشاط",
            "احتياجاتك",
            "متطلباتك",
            "تحتاج إلى",
            "do you need",
            "number of branches",
            "business requirements",
            "business needs",
            "how many users",
        ),
    ),

    "inventory_items": _rule(
        "Generic inventory mentions do not establish detailed "
        "inventory-item record management.",
        _full(
            "إضافة صنف",
            "إضافة الأصناف",
            "تعديل الصنف",
            "بيانات الصنف",
            "تعريف الأصناف",
            "تسجيل الأصناف",
            "خصائص الصنف",
            "item records",
            "create items",
            "edit item",
            "item attributes",
            "product records",
        ),
    ),

    "inventory_operations": _rule(
        "A generic inventory mention does not establish a specific "
        "stock operation.",
        _full(
            "الجرد",
            "جرد المخزون",
            "تحويل المخزون",
            "تحويل بين المخازن",
            "حركة المخزون",
            "حركات المخزون",
            "رصيد المخزون",
            "كميات المخزون",
            "تسوية المخزون",
            "stocktaking",
            "stock transfer",
            "inventory movement",
            "stock levels",
            "inventory adjustment",
        ),
    ),

    "accounting_finance": _rule(
        "A generic mention of accounts is insufficient to establish "
        "detailed accounting or financial operations.",
        _full(
            "قيود محاسبية",
            "القيد المحاسبي",
            "ميزان المراجعة",
            "قائمة الدخل",
            "الميزانية العمومية",
            "التدفقات النقدية",
            "الحسابات الختامية",
            "التسوية البنكية",
            "حساب الأرباح والخسائر",
            "accounting entries",
            "trial balance",
            "income statement",
            "balance sheet",
            "cash flow",
            "bank reconciliation",
            "profit and loss",
        ),
    ),

    "sales_invoicing": _rule(
        "A generic mention of sales does not establish sales-invoice "
        "creation or management.",
        _full(
            "فاتورة بيع",
            "فواتير البيع",
            "فاتورة المبيعات",
            "فواتير المبيعات",
            "إصدار الفواتير",
            "إنشاء فاتورة",
            "إنشاء الفواتير",
            "sales invoice",
            "sales invoices",
            "create invoice",
            "issue invoices",
        ),
    ),

    "expenses": _rule(
        "Expense management requires direct evidence about business expenses.",
        _evidence(
            "المصروفات",
            "المصروفات التشغيلية",
            "تسجيل المصروفات",
            "إدارة المصروفات",
            "expenses",
            "expense management",
            "recording expenses",
        ),
    ),

    "customers_suppliers": _rule(
        "Customer/supplier records require explicit evidence about "
        "customers or suppliers.",
        _evidence(
            "العملاء",
            "العميل",
            "بيانات العملاء",
            "سجل العملاء",
            "إدارة العملاء",
            "حسابات العملاء",
            "الموردين",
            "المورد",
            "بيانات الموردين",
            "سجل الموردين",
            "إدارة الموردين",
            "customers",
            "customer records",
            "customer information",
            "suppliers",
            "supplier records",
            "supplier information",
        ),
    ),

    "external_integrations": _rule(
        "External integrations require explicit evidence of connecting "
        "to another system or service.",
        _evidence(
            "تكامل مع",
            "التكامل مع",
            "ربط مع",
            "الربط مع",
            "يتكامل مع",
            "ربط النظام",
            "واجهة برمجية",
            "واجهات برمجية",
            "API",
            "webhook",
            "integration with",
            "integrates with",
            "connects to",
            "third-party system",
            "external system",
            "system integration",
        ),
    ),

    "fixed_assets": _rule(
        "Fixed assets requires explicit evidence about business fixed "
        "assets or their accounting.",
        _evidence(
            "الأصول الثابتة",
            "إدارة الأصول",
            "سجل الأصول",
            "إهلاك الأصول",
            "إهلاك الأصل",
            "شراء الأصول",
            "بيع الأصول",
            "الأصل الثابت",
            "fixed assets",
            "asset register",
            "asset depreciation",
            "manage fixed assets",
            "fixed asset management",
        ),
    ),

    "demo_trial": _rule(
        "Demo/trial requires explicit evidence of a demo or trial.",
        _evidence(
            "ديمو",
            "عرض تجريبي",
            "نسخة تجريبية",
            "تجربة البرنامج",
            "تجربة مجانية",
            "تجربة النظام",
            "demo",
            "free trial",
            "trial version",
            "product demonstration",
        ),
    ),

    "data_migration": _rule(
        "Data migration requires explicit evidence of importing or moving data.",
        _evidence(
            "نقل البيانات",
            "ترحيل البيانات",
            "استيراد البيانات",
            "نقل بيانات النظام القديم",
            "ترحيل من النظام القديم",
            "data migration",
            "migrate data",
            "import existing data",
            "transfer data from",
            "legacy system data",
        ),
    ),

    "websites": _rule(
        "Websites requires explicit website-related evidence.",
        _evidence(
            "موقع إلكتروني",
            "موقع الكتروني",
            "مواقع إلكترونية",
            "مواقع الكترونيه",
            "موقع ويب",
            "تصميم المواقع",
            "إنشاء موقع",
            "website",
            "web site",
            "web development",
        ),
    ),

    "mobile_apps": _rule(
        "Mobile apps requires explicit mobile-application evidence.",
        _evidence(
            "تطبيق موبايل",
            "تطبيقات موبايل",
            "تطبيق الهاتف",
            "تطبيقات الهاتف",
            "تطبيق للموبايل",
            "mobile app",
            "mobile application",
            "smartphone app",
        ),
    ),

    "licensing_ownership": _rule(
        "Licensing/ownership requires explicit evidence of software "
        "purchase, ownership, license terms or subscription terms.",
        _evidence(
            "اشتراك شهري",
            "اشتراك سنوي",
            "بدلًا من الاشتراك الشهري",
            "بدلا من الاشتراك الشهري",
            "بدل الاشتراك",
            "ملكية دائمة",
            "الملكية الدائمة",
            "ملكية مدى الحياة",
            "ملكية البرنامج",
            "ملكية المنتج",
            "ملكية النظام",
            "ملك للعميل",
            "يصبح ملكًا للعميل",
            "يصبح ملكا للعميل",
            "شراء البرنامج",
            "شراء النظام",
            "شراء مرة واحدة",
            "شراء لمرة واحدة",
            "رخصة الاستخدام",
            "ترخيص البرنامج",
            "ترخيص الاستخدام",
            "نظام الترخيص",
            "license",
            "licensing",
            "ownership",
            "one-time purchase",
            "one time purchase",
            "subscription",
            "owned by the customer",
            "perpetual",
            "lifetime ownership",
        ),
    ),

    "company_services": _rule(
        "Company services requires an actual service and evidence that "
        "the company provides it.",
        _evidence(
            "تطوير البرمجيات",
            "حلول برمجية مخصصة",
            "برمجيات مخصصة",
            "تطبيقات موبايل",
            "تطبيق موبايل",
            "مواقع إلكترونية",
            "مواقع الكترونيه",
            "تصميم المواقع",
            "تنفيذ النظام",
            "خدمة الدعم",
            "دعم فني",
            "خدمة الصيانة",
            "صيانة",
            "خدمات التدريب",
            "تدريب",
            "استشارات",
            "consulting service",
            "company provides",
            "services offered",
            "implementation service",
            "technical support service",
            "custom software",
            "mobile application",
            "website development",
        ),
    ),

    "custom_software": _rule(
        "Custom software requires explicit customization, tailoring "
        "or bespoke-development evidence.",
        _evidence(
            "برنامج مخصص",
            "برامج مخصصة",
            "حلول برمجية مخصصة",
            "توفير حلول برمجية مخصصة",
            "برمجيات مخصصة",
            "حلول برمجية حسب الطلب",
            "تطوير برامج حسب الطلب",
            "تطوير برنامج خاص",
            "تطوير برامج خاصة",
            "برنامج خاص بالعميل",
            "برمجيات حسب الطلب",
            "حسب نشاط العميل",
            "حسب طبيعة النشاط",
            "وفقًا لمتطلبات العميل",
            "وفقا لمتطلبات العميل",
            "بناء على متطلبات العميل",
            "بناءً على متطلبات العميل",
            "تطوير مخصص",
            "تعديل حسب الطلب",
            "تخصيص النظام",
            "تخصيص البرنامج",
            "حلول مخصصة",
            "custom software",
            "custom development",
            "bespoke software",
            "customized solution",
            "customised solution",
            "tailored software",
            "according to customer requirements",
            "based on customer requirements",
            "built to order",
        ),
    ),

    "pricing": _rule(
        "Pricing requires evidence of software/system/package cost, "
        "not merely item prices.",
        _evidence(
            "سعر البرنامج",
            "سعر النظام",
            "تكلفة البرنامج",
            "تكلفة النظام",
            "سعر Select POS",
            "سعر Select ERP",
            "جنيه",
            "EGP",
            "software price",
            "system price",
            "license fee",
            "subscription fee",
            "package price",
        ),
    ),

    "training": _rule(
        "Training requires explicit training evidence.",
        _evidence(
            "تدريب",
            "تدريب على البرنامج",
            "فترة تدريب",
            "التدريب",
            "training",
            "train users",
            "training period",
        ),
    ),

    "support_maintenance": _rule(
        "Support/maintenance requires explicit support, maintenance "
        "or update evidence.",
        _evidence(
            "دعم فني",
            "الدعم الفني",
            "صيانة",
            "التحديثات",
            "تحديث البرنامج",
            "technical support",
            "maintenance",
            "software updates",
            "support period",
        ),
    ),

    "users_permissions": _rule(
        "Users/permissions requires explicit evidence about system users, "
        "roles or access permissions.",
        _evidence(
            "المستخدمين",
            "المستخدم",
            "مستخدمين",
            "المستخدمون",
            "الصلاحيات",
            "صلاحيات",
            "صلاحية",
            "حسابات المستخدمين",
            "users",
            "user accounts",
            "permissions",
            "user roles",
            "access control",
        ),
    ),

    "credit_sales_receivables": _rule(
        "Credit sales/receivables requires explicit evidence about "
        "deferred sales, customer debts or collections.",
        _evidence(
            "البيع الآجل",
            "بيع آجل",
            "المبيعات الآجلة",
            "الآجل",
            "آجل",
            "الأجل",
            "مديونية",
            "مديونيات",
            "ديون العملاء",
            "الذمم المدينة",
            "تحصيل",
            "التحصيلات",
            "التقسيط",
            "الأقساط",
            "credit sales",
            "sales on credit",
            "on credit",
            "receivables",
            "customer debt",
            "outstanding balance",
            "installments",
            "collections",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Special semantic checks
# ---------------------------------------------------------------------------

def _company_services_is_supported(evidence: str, content: str) -> bool:
    """Require a real service and explicit company-service framing."""
    service_context = (
        "تقدم شركة Select Code",
        "تقدم الشركة",
        "توفر الشركة",
        "تقدم Select Code",
        "خدمات الشركة",
        "المنتجات والخدمات التالية",
        "خدمات Select Code",
        "company provides",
        "services offered",
        "company services",
    )

    actual_service = (
        "حلول برمجية مخصصة",
        "برمجيات مخصصة",
        "تطوير البرمجيات",
        "تطوير المواقع",
        "تصميم المواقع",
        "موقع إلكتروني",
        "مواقع إلكترونية",
        "مواقع الكترونيه",
        "تطبيق موبايل",
        "تطبيقات موبايل",
        "خدمة الدعم",
        "دعم فني",
        "خدمة الصيانة",
        "صيانة",
        "خدمات التدريب",
        "تدريب",
        "تنفيذ النظام",
        "استشارات",
        "custom software",
        "mobile application",
        "website development",
        "technical support",
        "implementation service",
        "consulting service",
    )

    return (
        _contains_any(content, service_context)
        and _contains_any(evidence, actual_service)
    )


def _product_comparison_is_supported(evidence: str, content: str) -> bool:
    """Reject comparison questions and require substantive comparison."""
    if _is_question_only_comparison(evidence):
        return False

    if not (
        _contains_any(evidence, ("Select POS",))
        and _contains_any(evidence, ("Select ERP",))
    ):
        return False

    comparative_signals = (
        "الفرق بين",
        "مقارنة",
        "يختلف عن",
        "على عكس",
        "بينما",
        "مقابل",
        "أكثر من",
        "أقل من",
        "في حين",
        "أما",
        "في المقابل",
        "difference between",
        "comparison",
        "compared with",
        "in contrast",
        "on the other hand",
        "whereas",
        "unlike",
        "more than",
        "less than",
    )

    if not _contains_any(evidence, comparative_signals):
        return False

    # Reject a chunk consisting solely of the comparison question.
    if (
        _is_question_only_comparison(content)
        and _normalize_evidence(content).casefold()
        == _normalize_evidence(evidence).casefold()
    ):
        return False

    return True


def _semantic_guardrail(
    topic: str,
    evidence: str,
    content: str,
) -> str | None:
    """Return a rejection reason, or None if the evidence passes."""
    rule = GUARDRAIL_RULES.get(topic)

    if rule is None:
        return None

    if topic == "product_comparison":
        if not _product_comparison_is_supported(evidence, content):
            return (
                "Product comparison requires factual comparative evidence "
                "about both Select POS and Select ERP; a question alone "
                "or a bare mention of both products is insufficient."
            )

    if topic == "company_services":
        if not _company_services_is_supported(evidence, content):
            return (
                "Company services requires evidence of an actual service "
                "and company-service context. An introductory heading or "
                "a built-in product feature alone is insufficient."
            )

    full_text = f"{content}\n{evidence}"

    for requirement in rule.requirements:
        text = evidence if requirement.scope == "evidence" else full_text

        if not _contains_any(text, requirement.phrases):
            return rule.rejection_reason

    return None


# ---------------------------------------------------------------------------
# Input extraction and validation
# ---------------------------------------------------------------------------

def _extract_chunk_fields(chunk: dict[str, Any]) -> tuple[str, str]:
    """Extract content and section context from supported chunk formats."""
    if not isinstance(chunk, dict):
        raise TypeError("chunk must be a dictionary.")

    if "page_content" in chunk:
        content = chunk.get("page_content")
        metadata = chunk.get("metadata") or {}
    else:
        content = chunk.get("content")
        metadata = chunk

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chunk content must be a non-empty string.")

    if not isinstance(metadata, dict):
        raise TypeError("Chunk metadata must be a dictionary.")

    section_path = metadata.get("section_path", "")

    if isinstance(section_path, list):
        section_path = " > ".join(str(part) for part in section_path)
    elif not isinstance(section_path, str):
        section_path = ""

    return content.strip(), section_path.strip()


def _validate_topic_labels(
    topics: list[str],
    field_name: str,
) -> list[str]:
    """Validate approved labels and deduplicate while preserving order."""
    if not isinstance(topics, list):
        raise TypeError(f"{field_name} must be a list.")

    if any(not isinstance(topic, str) for topic in topics):
        raise ValueError(f"Every label in {field_name} must be a string.")

    unknown_topics = sorted(set(topics) - ALLOWED_TOPICS)

    if unknown_topics:
        raise ValueError(
            f"LLM returned unapproved topics in {field_name}: "
            f"{unknown_topics}"
        )

    return list(dict.fromkeys(topics))


def _validate_topic_evidence(
    items: list[TopicEvidence],
    content: str,
    field_name: str,
) -> tuple[list[str], list[dict[str, str]], list[dict[str, str]]]:
    """Validate quotations and semantic rules.

    Returns accepted labels, accepted evidence and rejected evidence.
    """
    if not isinstance(items, list):
        raise TypeError(f"{field_name} must be a list.")

    normalized_content = _normalize_evidence(content)
    valid_topics: list[str] = []
    accepted: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []

    for item in items:
        topic = item.topic
        evidence = item.evidence

        if topic not in ALLOWED_TOPICS:
            rejected.append({
                "topic": topic,
                "evidence": evidence,
                "reason": "Topic label is not in the approved taxonomy.",
            })
            continue

        if not isinstance(evidence, str) or not evidence.strip():
            rejected.append({
                "topic": topic,
                "evidence": str(evidence),
                "reason": "Evidence is empty.",
            })
            continue

        normalized_evidence = _normalize_evidence(evidence)

        if (
            not normalized_evidence
            or normalized_evidence not in normalized_content
        ):
            rejected.append({
                "topic": topic,
                "evidence": evidence,
                "reason": (
                    "Quoted evidence was not found as one contiguous span "
                    "in the chunk after Markdown and whitespace normalization."
                ),
            })
            continue

        guardrail_reason = _semantic_guardrail(
            topic=topic,
            evidence=evidence,
            content=content,
        )

        if guardrail_reason:
            rejected.append({
                "topic": topic,
                "evidence": evidence,
                "reason": guardrail_reason,
            })
            continue

        accepted.append({
            "topic": topic,
            "evidence": evidence,
        })

        if topic not in valid_topics:
            valid_topics.append(topic)

    return valid_topics, accepted, rejected


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _build_topic_catalog() -> str:
    """Format the approved taxonomy for both prompts."""
    return "\n".join(
        f"- {name}: {definition}"
        for name, definition in TOPIC_DEFINITIONS.items()
    )


def _get_structured_llm(schema: type[BaseModel]) -> Any:
    """Create a structured-output LLM using the shared factory."""
    return create_llm().with_structured_output(
        schema,
        method="function_calling",
    )


# ---------------------------------------------------------------------------
# Deterministic fallback for expenses
# ---------------------------------------------------------------------------

_EXPENSES_SENTENCE_PATTERN = re.compile(
    r"[^.!؟\n]*إدارة[^.!؟\n]*المصروفات[^.!؟\n]*[.!؟]?",
    flags=re.IGNORECASE,
)


def _find_expenses_evidence(content: str) -> str | None:
    """Find a contiguous sentence explicitly mentioning expense management."""
    if "expenses" not in ALLOWED_TOPICS:
        return None

    match = _EXPENSES_SENTENCE_PATTERN.search(content)

    if not match:
        return None

    evidence = match.group(0).strip()
    return evidence or None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def classify_chunk_topics(chunk: dict[str, Any]) -> dict[str, Any]:
    """Classify one chunk using two LLM stages and a narrow fallback.

    Stage 1: Initial semantic classification.
    Stage 2: Independent coverage review.
    Stage 3: Deterministic fallback for explicit expense management.

    The function does not modify files.
    """
    content, section_path = _extract_chunk_fields(chunk)

    common_inputs = {
        "topic_catalog": _build_topic_catalog(),
        "section_path": section_path or "Not provided",
        "chunk_content": content,
    }

    # Stage 1: initial classification.
    initial_prompt = TOPIC_CLASSIFICATION_PROMPT.invoke(common_inputs)

    initial_result = _get_structured_llm(
        TopicClassification
    ).invoke(initial_prompt)

    if not isinstance(initial_result, TopicClassification):
        raise TypeError(
            "The initial LLM did not return a TopicClassification object."
        )

    (
        initial_topics,
        accepted_initial_evidence,
        rejected_initial_evidence,
    ) = _validate_topic_evidence(
        initial_result.topic_evidence,
        content,
        "initial topic evidence",
    )

    # Stage 2: independent coverage review.
    review_inputs = {
        **common_inputs,
        "initial_topics": ", ".join(initial_topics) or "(none)",
        "initial_reasoning": initial_result.reasoning,
    }

    review_prompt = TOPIC_COVERAGE_REVIEW_PROMPT.invoke(review_inputs)

    review_result = _get_structured_llm(
        TopicCoverageReview
    ).invoke(review_prompt)

    if not isinstance(review_result, TopicCoverageReview):
        raise TypeError(
            "The coverage LLM did not return a TopicCoverageReview object."
        )

    review_candidates = list(review_result.topic_evidence)
    initial_topic_set = set(initial_topics)
    proposed_review_topics = {
        item.topic for item in review_candidates
    }

    # Stage 3: deterministic expenses fallback.
    if (
        "expenses" in ALLOWED_TOPICS
        and "expenses" not in initial_topic_set
        and "expenses" not in proposed_review_topics
    ):
        expenses_evidence = _find_expenses_evidence(content)

        if expenses_evidence:
            review_candidates.append(
                TopicEvidence(
                    topic="expenses",
                    evidence=expenses_evidence,
                )
            )

    (
        review_topics,
        accepted_review_evidence,
        rejected_review_evidence,
    ) = _validate_topic_evidence(
        review_candidates,
        content,
        "coverage review evidence",
    )

    missing_topics = [
        topic
        for topic in review_topics
        if topic not in initial_topic_set
    ]

    missing_topic_set = set(missing_topics)

    final_topics = _validate_topic_labels(
        list(dict.fromkeys(initial_topics + missing_topics)),
        "final topics",
    )

    # Only report accepted evidence for topics actually added by review.
    accepted_review_evidence = [
        item
        for item in accepted_review_evidence
        if item["topic"] in missing_topic_set
    ]

    return {
        "topics": final_topics,
        "reasoning": initial_result.reasoning.strip(),
        "coverage_review": {
            "added_topics": missing_topics,
            "reasoning": review_result.reasoning.strip(),
        },
        "evidence": {
            "accepted_initial_evidence": accepted_initial_evidence,
            "accepted_review_evidence": accepted_review_evidence,
        },
        "validation": {
            "rejected_initial_evidence": rejected_initial_evidence,
            "rejected_review_evidence": rejected_review_evidence,
        },
    }