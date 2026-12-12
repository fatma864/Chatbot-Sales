
"""Lightweight explicit-signal rules for Select Code Sales Chatbot.

Rules are responsible only for:
- Detecting explicit product mentions.
- Detecting a pure greeting.
- Detecting a greeting attached to another request.
- Detecting an explicit request to speak to a human.

Semantic intent, domain, topics, query type, and ambiguity are delegated
to the LLM in the query-understanding orchestrator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ============================================================
# 1. RESULT MODEL
# ============================================================

@dataclass
class RuleResult:
    matched: bool = False

    intent: str = "unknown"
    secondary_intents: list[str] = field(default_factory=list)
    domain: str = "unknown"

    products: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)

    query_type: str = "single"
    ambiguity_type: str = "none"

    confidence: float = 0.0

    needs_clarification: bool = False
    clarification_question: str | None = None

    next_action: str = "continue_analysis"
    should_use_llm: bool = True

    matched_rules: list[str] = field(default_factory=list)


# Alias for backward compatibility
RuleMatchResult = RuleResult


# ============================================================
# 2. NORMALIZATION
# ============================================================

ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩",
    "0123456789",
)

CHARACTER_REPLACEMENTS = {
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
    "ة": "ه",
}

DIACRITICS_PATTERN = re.compile(r"[\u064B-\u065F\u0670]")


def normalize_for_rules(text: str) -> str:
    """Normalize text for matching without modifying the original query."""
    if not isinstance(text, str):
        return ""

    text = text.replace("\u0640", "")
    text = DIACRITICS_PATTERN.sub("", text)
    text = text.strip().translate(ARABIC_DIGITS)

    for old, new in CHARACTER_REPLACEMENTS.items():
        text = text.replace(old, new)

    text = text.lower()

    # Normalize punctuation to spaces while preserving word boundaries.
    text = re.sub(r"[؟?!,،؛;:]+", " ", text)
    text = re.sub(r"[.!—–-]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Check normalized phrases using word boundaries."""
    normalized_text = normalize_for_rules(text)

    if not normalized_text:
        return False

    for phrase in phrases:
        normalized_phrase = normalize_for_rules(phrase)

        if not normalized_phrase:
            continue

        escaped_phrase = re.escape(normalized_phrase).replace(
            r"\ ",
            r"\s+",
        )

        pattern = (
            rf"(?<![\u0600-\u06FFa-zA-Z0-9])"
            rf"(?:و)?{escaped_phrase}"
            rf"(?![\u0600-\u06FFa-zA-Z0-9])"
        )

        if re.search(pattern, normalized_text, flags=re.IGNORECASE):
            return True

    return False


def matches_pattern(text: str, pattern: str) -> bool:
    """Check a regular expression against text."""
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# ============================================================
# 3. EXPLICIT PRODUCT DETECTION
# ============================================================

PRODUCT_PATTERNS = {
    "Select POS": (
        r"(?<![a-zA-Z0-9])select\s+pos(?![a-zA-Z0-9])",
        r"(?<![a-zA-Z0-9])pos(?![a-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])سيل(?:ي)?كت\s+بوس(?![\u0600-\u06FFa-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])سيل(?:ي)?كت\s+بي\s+او\s+اس(?![\u0600-\u06FFa-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])بي\s+او\s+اس(?![\u0600-\u06FFa-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])كاشير(?![\u0600-\u06FFa-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])نقاط\s+البيع(?![\u0600-\u06FFa-zA-Z0-9])",
    ),
    "Select ERP": (
        r"(?<![a-zA-Z0-9])select\s+erp(?![a-zA-Z0-9])",
        r"(?<![a-zA-Z0-9])erp(?![a-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])سيل(?:ي)?كت\s+اي\s+ار\s+بي(?![\u0600-\u06FFa-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])اي\s+ار\s+بي(?![\u0600-\u06FFa-zA-Z0-9])",
    ),
    "Select Code": (
        r"(?<![a-zA-Z0-9])select\s+code(?![a-zA-Z0-9])",
        r"(?<![\u0600-\u06FFa-zA-Z0-9])سيل(?:ي)?كت\s+كود(?![\u0600-\u06FFa-zA-Z0-9])",
    ),
}

VALID_PRODUCTS = {
    "Select POS",
    "Select ERP",
    "Select Code",
}


def detect_products(text: str) -> list[str]:
    """Return product names explicitly mentioned in the supplied text."""
    normalized_text = normalize_for_rules(text)
    products: list[str] = []

    if not normalized_text:
        return products

    for product, patterns in PRODUCT_PATTERNS.items():
        if any(
            matches_pattern(normalized_text, pattern)
            for pattern in patterns
        ):
            products.append(product)

    return products


# ============================================================
# 4. EXPLICIT HUMAN-HANDOFF DETECTION
# ============================================================

RAW_HANDOFF_PHRASES = (
    "عايز اكلم موظف",
    "عاوز اكلم موظف",
    "عايز اكلم حد",
    "عاوز اكلم حد",
    "عايز اكلم المبيعات",
    "عاوز اكلم المبيعات",
    "عايز اكلم خدمة العملاء",
    "عاوز اكلم خدمة العملاء",
    "اريد التحدث مع خدمة العملاء",
    "اريد التحدث مع موظف",
    "اريد التحدث مع مبيعات",
    "حولني لموظف",
    "حولني لموظف بشري",
    "عايز مندوب",
    "عاوز مندوب",
    "عايز حد يتواصل معايا",
    "عاوز حد يتواصل معايا",
    "تواصل مع موظف",
    "عايز اتكلم مع شخص",
    "عاوز اتكلم مع شخص",
    "اكلم شخص حقيقي",
    "عايز خدمة العملاء",
    "عاوز خدمة العملاء",
    "ممكن اكلم موظف",
    "ممكن اكلم حد",
    "ممكن اكلم حد من الدعم الفني",
    "human agent",
    "talk to a human",
    "speak to an agent",
    "talk to sales",
    "speak to someone",
    "talk to a representative",
)

HANDOFF_PHRASES = tuple(
    normalize_for_rules(phrase)
    for phrase in RAW_HANDOFF_PHRASES
    if normalize_for_rules(phrase)
)


def _handoff_match(text: str) -> bool:
    """Detect an explicit request for a human or sales representative."""
    return contains_any(text, HANDOFF_PHRASES)


# ============================================================
# 5. GREETING DETECTION
# ============================================================

GREETING_PATTERNS = (
    r"السلام عليكم(?: ورحمة الله(?: وبركاته)?)?",
    r"سلام عليكم(?: ورحمة الله(?: وبركاته)?)?",
    r"صباح الخير(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"مساء الخير(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"اهلا(?: وسهلا)?(?: بك)?(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"مرحبا(?: بك)?(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"ازيك(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"ازايك(?:\s+يا\s+[\w\u0600-\u06FF]+)?",
    r"هاي",
    r"hello",
    r"hi",
    r"hey",
    r"good morning",
    r"good evening",
    r"good afternoon",
)


def _leading_greeting_match(text: str) -> re.Match[str] | None:
    """Return a match only when a greeting occurs at the start."""
    normalized_text = normalize_for_rules(text)

    if not normalized_text:
        return None

    for pattern in GREETING_PATTERNS:
        match = re.match(
            rf"^\s*(?:{pattern})(?=\s|$)",
            normalized_text,
            flags=re.IGNORECASE,
        )

        if match:
            return match

    return None


def is_pure_greeting(text: str) -> bool:
    """Return True only if the whole message consists of a greeting."""
    normalized_text = normalize_for_rules(text)

    if not normalized_text:
        return False

    return any(
        re.fullmatch(pattern, normalized_text, flags=re.IGNORECASE)
        is not None
        for pattern in GREETING_PATTERNS
    )


def remove_leading_greeting(text: str) -> str:
    """Return normalized text without its leading greeting."""
    normalized_text = normalize_for_rules(text)

    if not normalized_text:
        return ""

    match = _leading_greeting_match(normalized_text)

    if match is None:
        return normalized_text

    return normalized_text[match.end():].strip(" \t,،.!؟:;—-")


def detect_secondary_intents(text: str) -> list[str]:
    """Mark a greeting only when it precedes another part of the message."""
    normalized_text = normalize_for_rules(text)

    if not normalized_text or is_pure_greeting(normalized_text):
        return []

    remaining_text = remove_leading_greeting(normalized_text)

    if remaining_text and remaining_text != normalized_text:
        return ["greeting"]

    return []


# ============================================================
# 6. EMPTY RESULT
# ============================================================

def _empty_result(rule_name: str) -> RuleResult:
    """Build a result for an empty or unusable message."""
    return RuleResult(
        matched=True,
        intent="unknown",
        domain="unknown",
        ambiguity_type="missing_information",
        confidence=1.0,
        needs_clarification=True,
        clarification_question=(
            "ممكن توضح سؤالك أو تقول لي محتاج تعرف إيه؟"
        ),
        next_action="clarify",
        should_use_llm=False,
        matched_rules=[rule_name],
    )


# ============================================================
# 7. MAIN RULE ENGINE
# ============================================================

def analyze_with_rules(
    query: str,
    conversation_context: dict[str, Any] | None = None,
) -> RuleResult:
    """Extract explicit signals and delegate semantic understanding to the LLM.

    The conversation_context argument is retained for compatibility.
    This layer does not infer product references from conversation history.
    """
    if not isinstance(query, str) or not query.strip():
        return _empty_result("empty_message")

    text = normalize_for_rules(query)

    if not text or not re.search(r"[\w\u0600-\u06FF]", text):
        return _empty_result("punctuation_only")

    # A pure greeting is the only normal case that skips the LLM.
    if is_pure_greeting(text):
        return RuleResult(
            matched=True,
            intent="greeting",
            secondary_intents=[],
            domain="unknown",
            query_type="single",
            confidence=0.99,
            next_action="greeting",
            should_use_llm=False,
            matched_rules=["pure_greeting"],
        )

    # A leading greeting is a secondary signal only if another request
    # or other message content follows it.
    secondary_intents = detect_secondary_intents(text)

    # Strip the greeting for explicit-signal detection only.
    # The original customer query remains unchanged outside this function.
    analysis_text = (
        remove_leading_greeting(text)
        if secondary_intents
        else text
    )
    analysis_text = analysis_text or text

    explicit_products = detect_products(analysis_text)
    explicit_handoff = _handoff_match(analysis_text)

    matched_rules: list[str] = []

    if secondary_intents:
        matched_rules.append("leading_greeting")

    if explicit_products:
        matched_rules.append("explicit_product_detected")

    if explicit_handoff:
        matched_rules.append("explicit_handoff")

    is_pure_handoff = explicit_handoff and not explicit_products

    return RuleResult(
        matched=bool(matched_rules),
        intent="handoff_request" if explicit_handoff else "unknown",
        secondary_intents=secondary_intents,
        domain="unknown",
        products=explicit_products,
        topics=[],
        query_type="single",
        ambiguity_type="none",
        confidence=0.95 if is_pure_handoff else 0.0,
        needs_clarification=False,
        clarification_question=None,
        next_action="handoff" if explicit_handoff else "continue_analysis",
        should_use_llm=not is_pure_handoff,
        matched_rules=matched_rules,
    )
