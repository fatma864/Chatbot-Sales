from src.agent_router.bootstrap import build_registry
from src.agent_router.pipeline import SalesAgentPipeline
from src.agent_router.router import AgentRouter
from src.conversation.manager import ConversationManager


def main():
    registry = build_registry()
    router = AgentRouter(registry)
    pipeline = SalesAgentPipeline(router=router)

    # Use the real conversation manager and storage.
    manager = ConversationManager(pipeline=pipeline)
    conversation = manager.start_conversation(channel="test")
    conversation_id = conversation.conversation_id

    messages = [
        "عندي محل عطور وعايز نظام للمبيعات والمخزون",
        "طب بكام؟",
        "وهل بيدعم أكتر من كاشير؟",
    ]

    try:
        for index, message in enumerate(messages, start=1):
            print("\n" + "=" * 80)
            print(f"MESSAGE {index}: {message}")
            print("=" * 80)

            result = manager.handle_message(
                conversation_id=conversation_id,
                message=message,
            )

            print("Success:", result.success)
            print("Handler:", result.handler_name)
            print("Response:", result.response_text)

            understanding = (result.metadata or {}).get(
                "understanding", {}
            )

            print("\nUnderstanding:")
            for key in (
                "intent",
                "domain",
                "products",
                "query_type",
                "rewritten_query",
                "needs_clarification",
                "understanding_method",
                "next_action",
                "guardrail_flags",
            ):
                print(f"  {key}: {understanding.get(key)}")

            print("\nSaved conversation context:")
            saved_conversation = manager.get_conversation(conversation_id)
            print(saved_conversation.context)

    finally:
        print("\n" + "=" * 80)
        print("SAVED CONVERSATION HISTORY")
        print("=" * 80)

        for item in manager.get_history(conversation_id):
            print(f"{item.role}: {item.content}")


if __name__ == "__main__":
    main()
