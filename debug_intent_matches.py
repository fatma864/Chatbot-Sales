from src.ingestion.taxonomy import (
    normalize,
    detect_intent,
    INTENT_RULES_NORM,
    _intent_matches,
)

queries = [
    "هل الـ POS بيشتغل بدون إنترنت؟",
    "ايه الخدمات اللي بتقدمها الشركة؟",
]

for query in queries:
    normalized = normalize(query)

    print("\n" + "=" * 60)
    print("Question:", query)
    print("Normalized:", normalized)
    print("Detected:", detect_intent(query))

    for intent in ("product_capability", "company_information"):
        aliases = INTENT_RULES_NORM.get(intent, [])
        matches = _intent_matches(normalized, aliases)

        if matches:
            print(f"{intent} matches:", matches)
