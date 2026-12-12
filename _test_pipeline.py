from src.agent_router.bootstrap import build_registry
from src.agent_router.router import AgentRouter
from src.agent_router.pipeline import SalesAgentPipeline

pipeline = SalesAgentPipeline(AgentRouter(build_registry()))

test_messages = [
    "السلام عليكم",
    "ايه هو Select POS؟",
    "عايز أعرف سعر Select ERP",
    "هل Select POS بيدعم الشغل من غير إنترنت؟",
    "عايز أعرف سعر ERP وهل بيدعم مخازن كتير؟",
    "عايز أشتري النظام",
    "عايز أتكلم مع حد من المبيعات",
    "طب هو بيدعم ده؟",
]

for i, message in enumerate(test_messages, 1):
    print("\n" + "=" * 70)
    print(f"TEST {i}: {message}")
    print("=" * 70)

    try:
        result = pipeline.handle(message)

        print("Success:", result.success)
        print("Handler:", result.handler_name)
        print("Handoff required:", result.handoff_required)
        print("Response:", result.response_text)
        print("Error:", result.error_code)

        metadata = result.metadata or {}
        understanding = metadata.get("understanding", {})

        print("Intent:", understanding.get("intent"))
        print("Products:", understanding.get("products"))
        print("Next action:", understanding.get("next_action"))
        print("Route:", metadata.get("route_name"))
        print("Subqueries:", understanding.get("sub_queries"))

    except Exception as exc:
        print("TEST ERROR:", type(exc).__name__, str(exc))
