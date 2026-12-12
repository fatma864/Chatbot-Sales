
"""
rule_analyzer.py
================

Fast, deterministic, rule-based query understanding.

Responsibilities:
- Normalize the customer query.
- Detect explicitly mentioned products.
- Detect the primary intent.
- Detect relevant topics.
- Tokenize the query.
- Validate the result against a unified schema.

The LLM fallback is handled by a separate service.
"""

from typing import Any, Dict, List, Optional

from ingestion.taxonomy import (
    INTENTS,
    VALID_TOPICS,
    detect_explicit_products,
    detect_intent,
    detect_topics,
    is_multi_product_query,
    normalize,
    tokenize,
)


# ============================================================
# CANONICAL VALUES
# ============================================================

CANONICAL_INTENTS = set(INTENTS)


# ============================================================
# RULE CONFIGURATION
# ============================================================

PRICING_PHRASES = (
    "بكام",
    "بكم",
    "كام سعر",
    "كم سعر",
    "ما سعر",
    "ما هو سعر",
    "ما هي تكلفة",
    "كم التكلفة",
    "تكلفة البرنامج",
    "تكلفه البرنامج",
    "سعر البرنامج",
    "سعر النظام",
    "سعره",
    "سعرها",
    "الاسعار",
    "السعر",
    "تكلفة",
    "تكلفه",
    "عرض سعر",
    "اسعار",
    "الاشتراك",
    "اشتراك شهري",
    "اشتراك سنوي",
    "بيدفع كام",
    "هدفع كام",
    "هتكلف كام",
)

PAYMENT_METHOD_PHRASES = (
    "طرق الدفع",
    "وسائل الدفع",
    "الدفع كاش",
    "فيزا",
    "ماستركارد",
    "بطاقة بنكية",
    "محفظة الكترونية",
    "محفظه الكترونيه",
    "تحويل بنكي",
)

INTEGRATION_PHRASES = (
    "يتكامل مع",
    "التكامل مع",
    "ربط مع نظام",
    "يرتبط مع نظام",
    "api",
    "واجهة برمجية",
    "انظمه خارجيه",
    "أنظمة خارجية",
)

WAREHOUSE_PHRASES = (
    "مخزن",
    "مخازن",
    "مستودع",
    "مستودعات",
    "warehouse",
    "warehouses",
)


# ============================================================
# BASIC HELPERS
# ============================================================

def _contains_phrase(query: str, phrases: tuple) -> bool:
    """Return True if any configured phrase appears in the query."""
    return any(phrase in query for phrase in phrases)


def _safe_confidence(
    value: Any,
    default: float = 0.0,
) -> float:
    """Convert confidence to a number between 0 and 1."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return default

    if not 0.0 <= confidence <= 1.0:
        return default

    return confidence


def _clean_names(raw: Any) -> List[str]:
    """Normalize a field containing names into a list of strings."""
    if not isinstance(raw, list):
        raw = [raw] if raw else []

    names: List[str] = []

    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip()
        else:
            name = str(item).strip()

        if name and name not in names:
            names.append(name)

    return names


def _clean_query(query: Any) -> str:
    """Convert an input value into a safe query string."""
    if query is None:
        return ""

    return str(query).strip()


# ============================================================
# INTENT DETECTION
# ============================================================

def detect_rule_intent(query: str) -> Dict[str, Any]:
    """Detect intent using deterministic rules first."""
    normalized_query = normalize(query)

    # 1. Pricing detection
    if _contains_phrase(normalized_query, PRICING_PHRASES):
        return {
            "name": "pricing",
            "confidence": 0.95,
        }

    # 2. Existing taxonomy detector
    detected = detect_intent(query)

    if isinstance(detected, dict):
        name = str(
            detected.get("name", "general_information")
        ).strip()

        confidence = _safe_confidence(
            detected.get("confidence", 0.0)
        )

    elif isinstance(detected, str):
        name = detected.strip()
        confidence = (
            0.80 if name in CANONICAL_INTENTS else 0.0
        )

    else:
        name = "general_information"
        confidence = 0.0

    if name not in CANONICAL_INTENTS:
        return {
            "name": "general_information",
            "confidence": 0.0,
        }

    return {
        "name": name,
        "confidence": confidence,
    }


# ============================================================
# TOPIC DETECTION
# ============================================================

def detect_rule_topics(query: str) -> List[str]:
    """Detect topics using the taxonomy and explicit rules."""
    normalized_query = normalize(query)

    raw_topics = detect_topics(query)
    topics = _clean_names(raw_topics)

    # Pricing
    if (
        _contains_phrase(normalized_query, PRICING_PHRASES)
        and "pricing" in VALID_TOPICS
        and "pricing" not in topics
    ):
        topics.append("pricing")

    # Warehouses
    if (
        _contains_phrase(normalized_query, WAREHOUSE_PHRASES)
        and "warehouses" in VALID_TOPICS
        and "warehouses" not in topics
    ):
        topics.append("warehouses")

    # External integrations
    if (
        _contains_phrase(normalized_query, INTEGRATION_PHRASES)
        and "integration" in VALID_TOPICS
        and "integration" not in topics
    ):
        topics.append("integration")

    # Keep only supported topics
    return [
        topic
        for topic in topics
        if topic in VALID_TOPICS
    ]


# ============================================================
# RESULT VALIDATION
# ============================================================

def extract_intent_name(intent: Any) -> str:
    """Extract a valid canonical intent name."""
    if isinstance(intent, dict):
        name = str(intent.get("name", "")).strip()
    elif isinstance(intent, str):
        name = intent.strip()
    else:
        name = ""

    if name in CANONICAL_INTENTS:
        return name

    return "general_information"


def validate_query_understanding(
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """Ensure every result follows the unified schema."""
    if not isinstance(result, dict):
        result = {}

    original_query = str(
        result.get("original_query", "")
    )

    normalized_query = str(
        result.get(
            "normalized_query",
            normalize(original_query),
        )
    )

    products = _clean_names(
        result.get("products", [])
    )

    resolved_products = _clean_names(
        result.get("resolved_products", products)
    )

    # Intent validation
    intent_value = result.get("intent")

    if isinstance(intent_value, dict):
        intent = {
            "name": extract_intent_name(intent_value),
            "confidence": _safe_confidence(
                intent_value.get("confidence", 0.0)
            ),
        }

    elif isinstance(intent_value, str):
        intent = {
            "name": extract_intent_name(intent_value),
            "confidence": 1.0,
        }

    else:
        intent = {
            "name": "general_information",
            "confidence": 0.0,
        }

    # Tokens validation
    raw_tokens = result.get("tokens")

    if not isinstance(raw_tokens, list):
        raw_tokens = tokenize(original_query)

    tokens = [
        str(token).strip()
        for token in raw_tokens
        if str(token).strip()
    ]

    # Rewritten query validation
    raw_rewritten_query = result.get("rewritten_query")

    if (
        isinstance(raw_rewritten_query, str)
        and raw_rewritten_query.strip()
        and raw_rewritten_query.strip() != original_query.strip()
    ):
        rewritten_query: Optional[str] = (
            raw_rewritten_query.strip()
        )
    else:
        rewritten_query = None

    # Clarification validation
    needs_clarification = bool(
        result.get("needs_clarification", False)
    )

    clarification_question = result.get(
        "clarification_question"
    )

    if not needs_clarification:
        clarification_question = None

    # Final unified result
    return {
        "original_query": original_query,
        "normalized_query": normalized_query,
        "rewritten_query": rewritten_query,
        "products": products,
        "resolved_products": resolved_products,
        "intent": intent,
        "topics": _clean_names(result.get("topics", [])),
        "tokens": tokens,
        "needs_clarification": needs_clarification,
        "clarification_question": clarification_question,
        "source": str(result.get("source", "rules")),
        "prompt_version": result.get("prompt_version"),
    }


# ============================================================
# RULE-BASED QUERY UNDERSTANDING
# ============================================================

def understand_with_rules(
    query: str,
) -> Dict[str, Any]:
    """Analyze a customer query without calling an LLM."""
    query = _clean_query(query)

    # 1. Normalize
    normalized_query = normalize(query)

    # 2. Detect explicitly mentioned products
    products = detect_explicit_products(query)

    # Resolve explicit references to both products
    if is_multi_product_query(query):
        products = ["Select POS", "Select ERP"]

    # 3. Detect intent
    intent = detect_rule_intent(query)

    # 4. Detect topics
    topics = detect_rule_topics(query)

    # 5. Tokenize
    tokens = tokenize(query)

    # 6. Build the result
    result = {
        "original_query": query,
        "normalized_query": normalized_query,
        "rewritten_query": None,
        "products": products,
        "resolved_products": list(products),
        "intent": intent,
        "topics": topics,
        "tokens": tokens,
        "needs_clarification": False,
        "clarification_question": None,
        "source": "rules",
        "prompt_version": None,
    }

    return validate_query_understanding(result)


# ============================================================
# DEBUGGING / TESTING
# ============================================================

def print_query_understanding(
    result: Dict[str, Any],
) -> None:
    """Print the result in a readable format."""
    print("\n" + "=" * 60)
    print("QUERY UNDERSTANDING")
    print("=" * 60)

    print("Original query:")
    print(result["original_query"])

    print("\nNormalized query:")
    print(result["normalized_query"])

    print("\nRewritten query:")
    print(result["rewritten_query"])

    print("\nProducts:")
    print(result["products"])

    print("\nIntent:")
    print(result["intent"])

    print("\nTopics:")
    print(result["topics"])

    print("\nTokens:")
    print(result["tokens"])

    print("\nSource:")
    print(result["source"])

    print("=" * 60)


TEST_QUERIES = [
    "اهلا",
    "هل Select POS بيدعم الخصومات؟",
    "هل البرنامج فيه مخازن؟",
    "عندي مطعم هل النظام مناسب ليا؟",
    "البرنامج غالي ومش محتاجه",
    "ايه الفرق بين Select POS و Select ERP؟",
    "عايز اعرف معلومات عن الشركة",
    "عندي برنامج تاني ومش عايز اغيره",
    "هل النظامين بيدعموا المخازن؟",
    "عايز عرض سعر",
    "ما سعر برنامج Select POS؟",
    "سعر Select ERP كام؟",
    "طيب وسعره كام؟",
    "هل فيه اشتراك شهري؟",
    "هل بيدعم طرق الدفع المختلفة؟",
    "هل بيتكامل مع نظام تاني؟",
    "الجو عامل ايه النهارده؟",
]


def run_tests() -> None:
    """Run a small manual test suite."""
    for query in TEST_QUERIES:
        result = understand_with_rules(query)
        print_query_understanding(result)


if __name__ == "__main__":
    run_tests()

