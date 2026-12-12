from pprint import pprint
from src.ingestion.rule_analyzer import understand_with_rules

queries = [
    "هل الـ POS بيشتغل بدون إنترنت؟",
    "ايه الفرق بين Select POS و Select ERP؟",
    "النظام غالي جدًا",
    "ايه الخدمات اللي بتقدمها الشركة؟",
]

for query in queries:
    print("\n" + "=" * 60)
    print("QUESTION:", query)
    pprint(understand_with_rules(query), sort_dicts=False)
