
# -*- coding: utf-8 -*-


# -*- coding: utf-8 -*-

import json
from src.query_understanding import understand_query

queries = [
    "هل الـ POS بيشتغل بدون إنترنت؟",
    "ايه الفرق بين Select POS و Select ERP؟",
    "النظام غالي جدًا",
    "ايه الخدمات اللي بتقدمها الشركة؟",
]

for query in queries:
    print("\n" + "=" * 60)
    print("QUESTION:", query)

    try:
        result = understand_query(query)

        print(json.dumps(
            result.model_dump(),
            ensure_ascii=False,
            indent=2
        ))

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")

