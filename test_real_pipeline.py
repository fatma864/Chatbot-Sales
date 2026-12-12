
"""Test follow-up resolution with explicit conversation context."""

from src.agent_router.bootstrap import build_registry
from src.agent_router.pipeline import SalesAgentPipeline
from src.agent_router.router import AgentRouter


def main():
    registry = build_registry()
    router = AgentRouter(registry)
    pipeline = SalesAgentPipeline(router=router)

    # Simulated conversation history.
    # The assistant's previous recommendation is included explicitly.
    context = {
        "summary": (
            "العميل عنده محل عطور ويحتاج نظامًا للمبيعات والمخزون. "
            "تم ترشيح Select POS له."
        ),
        "last_product": "Select POS",
        "last_products": ["Select POS"],
        "last_question": "عندي محل عطور وعايز نظام للمبيعات والمخزون",
        "recent_messages": [
            {
                "role": "user",
                "content": "عندي محل عطور وعايز نظام للمبيعات والمخزون",
            },
            {
                "role": "assistant",
                "content": (
                    "نظام Select POS مناسب لمحل العطور "
                    "ويدعم إدارة المبيعات والمخزون."
                ),
            },
        ],
    }

    messages = [
        "طب بكام؟",
        "وهل بيدعم أكتر من كاشير؟",
    ]

    for i, message in enumerate(messages, start=1):
        print("\n" + "=" * 80)
        print(f"MESSAGE {i}: {message}")
        print("=" * 80)

        result = pipeline.handle(
            message,
            conversation_context=context,
        )

        print("Success:", result.success)
        print("Handler:", result.handler_name)
        print("Response:", result.response_text)

        understanding = result.metadata.get("understanding", {})
        print("\nUnderstanding:")
        for key in (
            "intent",
            "domain",
            "products",
            "query_type",
            "ambiguity_type",
            "rewritten_query",
            "needs_clarification",
            "clarification_question",
            "understanding_method",
            "next_action",
            "guardrail_flags",
        ):
            print(f"  {key}: {understanding.get(key)}")

        print("\nEffective query:", result.metadata.get("query"))

        # Keep the context aligned with the current conversation.
        # The product remains POS unless the conversation establishes otherwise.
        context["recent_messages"].append(
            {"role": "user", "content": message}
        )
        context["recent_messages"].append(
            {"role": "assistant", "content": result.response_text}
        )
        context["last_question"] = message


if __name__ == "__main__":
    main()

