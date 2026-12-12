from src.agent_router.bootstrap import build_registry
from src.agent_router.pipeline import SalesAgentPipeline
from src.agent_router.router import AgentRouter

registry = build_registry()
router = AgentRouter(registry)
pipeline = SalesAgentPipeline(router=router)

messages = [
    "عندي محل عطور وعايز نظام للمبيعات والمخزون",
    "طب بكام؟",
    "وهل بيدعم أكتر من كاشير؟",
]

for i, message in enumerate(messages, 1):
    print("\n" + "=" * 70)
    print(f"MESSAGE {i}: {message}")
    print("=" * 70)

    result = pipeline.handle(message)

    print("Success:", result.success)
    print("Handler:", result.handler_name)
    print("Response:", result.response_text)
    print("Metadata:", result.metadata)
