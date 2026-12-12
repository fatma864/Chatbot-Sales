
"""Streamlit UI for Select Code Sales Chatbot.

Run:
    python -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from typing import Any

import streamlit as st

from src.agent_router.bootstrap import build_registry
from src.agent_router.pipeline import SalesAgentPipeline
from src.agent_router.router import AgentRouter
from src.conversation.manager import ConversationManager


# ---------------------------------------------------------
# 1. إعدادات التطبيق
# ---------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Select Code | مساعد المبيعات",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# 2. تنسيق الواجهة العربية
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stChatMessage"] p {
        text-align: right;
    }

    div[data-testid="stMarkdownContainer"] {
        direction: rtl;
        text-align: right;
    }

    .main-title {
        text-align: right;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .subtitle {
        text-align: right;
        color: #777777;
        margin-bottom: 1.5rem;
    }

    .debug-note {
        color: #777777;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 3. تحويل نتائج الـ Pipeline إلى بيانات قابلة للعرض
# ---------------------------------------------------------

def to_plain_data(value: Any) -> Any:
    """Convert dataclasses, Pydantic models and objects to plain data."""

    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): to_plain_data(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [to_plain_data(item) for item in value]

    if is_dataclass(value) and not isinstance(value, type):
        return to_plain_data(asdict(value))

    # Pydantic v2
    if hasattr(value, "model_dump"):
        try:
            return to_plain_data(value.model_dump(mode="json"))
        except Exception:
            pass

    # Pydantic v1
    if hasattr(value, "dict") and callable(value.dict):
        try:
            return to_plain_data(value.dict())
        except Exception:
            pass

    # Ordinary Python objects
    if hasattr(value, "__dict__"):
        try:
            return to_plain_data(vars(value))
        except Exception:
            pass

    return str(value)


def extract_response(result: Any) -> str:
    """Extract the customer-facing response from HandlerResult."""

    possible_fields = (
        "response",
        "response_text",
        "answer",
        "reply",
        "message",
        "text",
        "content",
    )

    data = to_plain_data(result)

    if isinstance(data, str):
        return data

    if isinstance(data, dict):
        for field in possible_fields:
            value = data.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

            # Some contracts may nest the response in another object.
            if isinstance(value, dict):
                for nested_field in possible_fields:
                    nested_value = value.get(nested_field)
                    if isinstance(nested_value, str) and nested_value.strip():
                        return nested_value.strip()

    return (
        "وصلتني نتيجة من النظام، لكن لم أتمكن من تحديد حقل نص الرد تلقائيًا. "
        "افتحي لوحة Debug لمراجعة شكل النتيجة."
    )


def extract_metadata(result: Any) -> dict[str, Any]:
    """Extract metadata when HandlerResult exposes it."""

    data = to_plain_data(result)

    if not isinstance(data, dict):
        return {}

    metadata = data.get("metadata")

    if isinstance(metadata, dict):
        return metadata

    return {}


def find_understanding(data: Any) -> Any:
    """Find understanding information inside nested result metadata."""

    if isinstance(data, dict):
        for key in ("understanding", "understanding_result"):
            if key in data:
                return data[key]

        for key in ("metadata", "debug", "details", "router_result"):
            nested = data.get(key)
            found = find_understanding(nested)
            if found is not None:
                return found

    return None


def show_json(data: Any) -> None:
    """Display arbitrary debug data safely."""

    try:
        st.json(to_plain_data(data))
    except Exception:
        st.code(str(data))


# ---------------------------------------------------------
# 4. إنشاء مكونات الشات بوت مرة واحدة لكل جلسة Streamlit
# ---------------------------------------------------------

def initialize_application() -> None:
    """Create the existing application components."""

    if "conversation_manager" not in st.session_state:
        registry = build_registry()
        router = AgentRouter(registry)
        pipeline = SalesAgentPipeline(router=router)

        manager = ConversationManager(pipeline=pipeline)

        conversation = manager.start_conversation(channel="streamlit")

        st.session_state.conversation_manager = manager
        st.session_state.conversation_id = conversation.conversation_id
        st.session_state.messages = []
        st.session_state.debug_records = []
        st.session_state.last_result = None
        st.session_state.last_error = None


def start_new_conversation() -> None:
    """Start a clean conversation without rebuilding the pipeline."""

    manager = st.session_state.conversation_manager
    conversation = manager.start_conversation(channel="streamlit")

    st.session_state.conversation_id = conversation.conversation_id
    st.session_state.messages = []
    st.session_state.debug_records = []
    st.session_state.last_result = None
    st.session_state.last_error = None


initialize_application()


# ---------------------------------------------------------
# 5. الشريط الجانبي
# ---------------------------------------------------------

with st.sidebar:
    st.title("إعدادات المحادثة")

    st.caption("Select Code Sales Chatbot")

    st.text("معرّف المحادثة الحالية:")
    st.code(str(st.session_state.conversation_id), language=None)

    show_debug = st.toggle(
        "إظهار لوحة Debug",
        value=True,
        help="عرض نتائج الفهم والتوجيه والبيانات المتاحة من الـ Pipeline.",
    )

    st.divider()

    if st.button("＋ بدء محادثة جديدة", use_container_width=True):
        start_new_conversation()
        st.rerun()

    st.divider()

    st.markdown("**أمثلة لاختبار المحادثة**")

    examples = [
        "عندي محل عطور وعايز نظام للمبيعات والمخزون",
        "طب بكام؟",
        "وهل بيدعم أكتر من كاشير؟",
        "هل عندكم نظام ERP؟",
        "عايز أعرف تفاصيل أكتر",
    ]

    for example in examples:
        if st.button(
            example,
            key=f"example_{example}",
            use_container_width=True,
        ):
            st.session_state.pending_message = example
            st.rerun()

    st.divider()

    st.caption(
        "المحادثات محفوظة في حالة جلسة الواجهة. "
        "أي تخزين إضافي يعتمد على إعدادات ConversationStorage الموجودة بالمشروع."
    )


# ---------------------------------------------------------
# 6. العنوان الرئيسي
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">💬 مساعد مبيعات Select Code</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "اسألي عن Select POS وSelect ERP، واختبري متابعة المحادثة "
    "وقرارات النظام من لوحة Debug."
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 7. عرض سجل الرسائل
# ---------------------------------------------------------

for item in st.session_state.messages:
    role = item.get("role", "assistant")
    content = item.get("content", "")

    with st.chat_message(role):
        st.markdown(content)

        if role == "assistant" and show_debug:
            record_id = item.get("debug_record_id")

            if record_id is not None:
                records = st.session_state.debug_records

                if 0 <= record_id < len(records):
                    with st.expander("تفاصيل هذه الرسالة"):
                        record = records[record_id]

                        st.markdown("**بيانات الفهم المتاحة**")
                        show_json(record.get("understanding"))

                        st.markdown("**البيانات التشخيصية الكاملة**")
                        show_json(record.get("result"))


# ---------------------------------------------------------
# 8. تحديد الرسالة الجديدة
# ---------------------------------------------------------

pending_message = st.session_state.pop("pending_message", None)

user_input = st.chat_input("اكتبي رسالتك هنا...")

message = user_input or pending_message


# ---------------------------------------------------------
# 9. إرسال الرسالة إلى ConversationManager
# ---------------------------------------------------------

if message and message.strip():
    clean_message = message.strip()

    # Show the user's message immediately.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": clean_message,
        }
    )

    with st.chat_message("user"):
        st.markdown(clean_message)

    manager = st.session_state.conversation_manager
    conversation_id = st.session_state.conversation_id

    with st.chat_message("assistant"):
        with st.spinner("جاري تحليل السؤال وتجهيز الرد..."):
            try:
                # Important: use ConversationManager so follow-up context
                # is handled by the existing project implementation.
                result = manager.handle_message(
                    conversation_id=conversation_id,
                    message=clean_message,
                )

                response_text = extract_response(result)
                result_data = to_plain_data(result)
                metadata = extract_metadata(result)

                understanding = find_understanding(metadata)

                # Some implementations may expose understanding elsewhere
                # in HandlerResult, so check the complete result too.
                if understanding is None:
                    understanding = find_understanding(result_data)

                debug_record = {
                    "user_message": clean_message,
                    "response": response_text,
                    "understanding": understanding,
                    "metadata": metadata,
                    "result": result_data,
                }

                debug_record_id = len(st.session_state.debug_records)
                st.session_state.debug_records.append(debug_record)
                st.session_state.last_result = result_data
                st.session_state.last_error = None

                st.markdown(response_text)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "debug_record_id": debug_record_id,
                    }
                )

                if show_debug:
                    with st.expander("تفاصيل الرسالة الحالية", expanded=True):
                        st.markdown("**بيانات الفهم المتاحة**")
                        show_json(understanding)

                        st.markdown("**البيانات التشخيصية الكاملة**")
                        show_json(result_data)

            except Exception as exc:
                logger.exception("Failed to process chatbot message")

                error_message = (
                    "حصل خطأ أثناء معالجة الرسالة. "
                    "راجعي تفاصيل الخطأ في لوحة Debug أو التيرمينال."
                )

                st.error(error_message)

                st.session_state.last_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                    }
                )

                if show_debug:
                    with st.expander("تفاصيل الخطأ", expanded=True):
                        show_json(st.session_state.last_error)


# ---------------------------------------------------------
# 10. لوحة Debug العامة
# ---------------------------------------------------------

if show_debug:
    st.divider()
    st.subheader("لوحة Debug")

    debug_tab, context_tab, result_tab = st.tabs(
        [
            "الفهم والتوجيه",
            "سياق المحادثة",
            "آخر نتيجة",
        ]
    )

    with debug_tab:
        st.markdown(
            '<div class="debug-note">'
            "تعرض هذه اللوحة الحقول الموجودة فعلًا في نتيجة النظام؛ "
            "عدم ظهور حقل لا يعني بالضرورة أن المرحلة غير موجودة."
            "</div>",
            unsafe_allow_html=True,
        )

        if st.session_state.debug_records:
            latest_record = st.session_state.debug_records[-1]

            st.markdown("**آخر سؤال**")
            st.write(latest_record["user_message"])

            st.markdown("**بيانات الفهم**")
            show_json(latest_record.get("understanding"))

            st.markdown("**Metadata**")
            show_json(latest_record.get("metadata"))
        else:
            st.info("ابعتي أول رسالة علشان تظهر بيانات الفهم والتوجيه.")

    with context_tab:
        try:
            manager = st.session_state.conversation_manager
            conversation = manager.get_conversation(
                st.session_state.conversation_id
            )

            context = getattr(conversation, "context", None)

            st.markdown("**سياق المحادثة المحفوظ**")
            show_json(context)

        except Exception as exc:
            st.warning("تعذر قراءة سياق المحادثة من ConversationManager.")
            show_json(
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    with result_tab:
        if st.session_state.last_result is not None:
            show_json(st.session_state.last_result)
        elif st.session_state.last_error is not None:
            show_json(st.session_state.last_error)
        else:
            st.info("لا توجد نتيجة لعرضها حتى الآن.")
