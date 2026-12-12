
"""Handle customer objections using grounded sales responses."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent_router.contracts import HandlerResult, RouterRequest

logger = logging.getLogger(__name__)


class ObjectionHandler:
    """Respond to customer objections using focused, grounded answers."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm

    def handle(self, request: RouterRequest) -> HandlerResult:
        query = (request.original_query or "").strip()

        if not query:
            return self._make_result(
                response="ممكن توضح لي الاعتراض أو المشكلة اللي عندك؟",
                objection_types=["general_objection"],
                generation_method="fallback",
            )

        objection_types = self._detect_objections(query)
        context = self._build_context(request)

        # Resolve the product from the current message first.
        # Use context only if it identifies exactly one product.
        if "price" in objection_types:
            product = self._resolve_product(query, context)

            if product == "unknown":
                return self._make_result(
                    response=self._build_fallback(
                        query=query,
                        objection_types=objection_types,
                        context=context,
                    ),
                    objection_types=objection_types,
                    generation_method="fallback",
                )

        if self.llm is not None:
            try:
                response = self._generate_with_llm(
                    query=query,
                    objection_types=objection_types,
                    context=context,
                )

                if self._validate_response(
                    response=response,
                    objection_types=objection_types,
                    query=query,
                    context=context,
                ):
                    return self._make_result(
                        response=response,
                        objection_types=objection_types,
                        generation_method="llm",
                    )

                logger.warning(
                    "Objection LLM response failed validation; "
                    "using deterministic fallback."
                )

            except Exception:
                logger.exception(
                    "Objection LLM generation failed; "
                    "using deterministic fallback."
                )

        else:
            logger.info(
                "Objection LLM is not configured; "
                "using deterministic fallback."
            )

        return self._make_result(
            response=self._build_fallback(
                query=query,
                objection_types=objection_types,
                context=context,
            ),
            objection_types=objection_types,
            generation_method="fallback",
        )

    @staticmethod
    def _make_result(
        response: str,
        objection_types: list[str],
        generation_method: str,
    ) -> HandlerResult:
        return HandlerResult(
            response_text=response,
            handler_name="objection",
            success=True,
            metadata={
                "output_type": "final_answer",
                "objection_types": objection_types,
                "generation_method": generation_method,
            },
        )

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize Arabic spelling, diacritics, whitespace, and digits."""

        text = (text or "").lower().strip()

        # Remove Arabic diacritics and tatweel.
        text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)

        replacements = {
            "أ": "ا",
            "إ": "ا",
            "آ": "ا",
            "ٱ": "ا",
            "ى": "ي",
            "ة": "ه",
            "ؤ": "و",
            "ئ": "ي",
            "٠": "0",
            "١": "1",
            "٢": "2",
            "٣": "3",
            "٤": "4",
            "٥": "5",
            "٦": "6",
            "٧": "7",
            "٨": "8",
            "٩": "9",
        }

        for source, target in replacements.items():
            text = text.replace(source, target)

        # Fix common accidental repeated alif, e.g. "االسعر".
        text = re.sub(r"ا{2,}", "ا", text)
        text = re.sub(r"\s+", " ", text)

        return text

    @staticmethod
    def _detect_product(normalized_query: str) -> str:
        """Identify an explicitly mentioned ERP or POS product."""

        has_erp = bool(
            re.search(r"(?<![a-z0-9])erp(?![a-z0-9])", normalized_query)
        )
        has_pos = bool(
            re.search(r"(?<![a-z0-9])pos(?![a-z0-9])", normalized_query)
        )

        if has_erp and not has_pos:
            return "erp"

        if has_pos and not has_erp:
            return "pos"

        return "unknown"

    @classmethod
    def _resolve_product(cls, query: str, context: str) -> str:
        """Resolve a product from the message or unambiguous context."""

        product = cls._detect_product(cls._normalize(query))
        if product != "unknown":
            return product

        normalized_context = cls._normalize(context)

        context_erp = bool(
            re.search(r"(?<![a-z0-9])erp(?![a-z0-9])", normalized_context)
        )
        context_pos = bool(
            re.search(r"(?<![a-z0-9])pos(?![a-z0-9])", normalized_context)
        )

        if context_erp and not context_pos:
            return "erp"

        if context_pos and not context_erp:
            return "pos"

        return "unknown"

    @classmethod
    def _detect_objections(cls, query: str) -> list[str]:
        """Detect objection categories from the customer's message."""

        text = cls._normalize(query)

        patterns = {
            "price": (
                r"غالي",
                r"غالي اوي",
                r"السعر عالي",
                r"السعر غالي",
                r"التكلفه",
                r"مش مناسب للميزانيه",
                r"مكلف",
                r"ارخص",
                r"خصم",
                r"تخفيض",
                r"السعر كبير",
                r"سعره كبير",
                r"الميزانيه",
                r"يستاهل التكلفه",
                r"يستاهل السعر",
                r"ليه اشتري",
                r"ليه ادفع",
                r"مقابل السعر",
            ),
            "excel": (
                r"اكسل",
                r"excel",
                r"شيتات",
                r"الشيت",
                r"جداول",
                r"ملفات اكسل",
            ),
            "competitor": (
                r"منافس",
                r"شركه تانيه",
                r"برنامج تاني",
                r"نظام تاني",
                r"غيركم",
                r"بديل",
                r"بقارن",
            ),
            "change_resistance": (
                r"نقل البيانات",
                r"انقل البيانات",
                r"نقل الداتا",
                r"البيانات القديمه",
                r"النظام الحالي",
                r"تغيير النظام",
                r"تغيير البرنامج",
                r"تعطيل الشغل",
                r"الشغل يتعطل",
                r"هياثر على الشغل",
                r"صعب اغير",
                r"مش عايز اغير",
                r"مش عاوز اغير",
                r"خايف من التغيير",
            ),
            "usability": (
                r"صعب",
                r"معقد",
                r"مش هعرف استخدم",
                r"مش مفهوم",
                r"التدريب",
                r"الموظفين",
                r"التعود",
                r"التاقلم",
                r"يتاقلم",
                r"مش هيقدروا يتاقلموا",
                r"مش هيتاقلموا",
                r"صعوبه التعود",
                r"نظام جديد",
                r"مش هيعرفوا يستخدموا",
                r"مش هيعرفوا يتعاملوا",
                r"مش هيتعودوا",
                r"خايف الموظفين",
            ),
        }

        detected = [
            category
            for category, expressions in patterns.items()
            if any(re.search(pattern, text) for pattern in expressions)
        ]

        return detected or ["general_objection"]

    def _generate_with_llm(
        self,
        query: str,
        objection_types: list[str],
        context: str,
    ) -> str:
        """Generate a response and robustly extract text from the result."""

        messages = [
            SystemMessage(content=self._build_system_prompt()),
            HumanMessage(
                content=(
                    f"رسالة العميل:\n{query}\n\n"
                    f"الاعتراضات المكتشفة:\n{', '.join(objection_types)}\n\n"
                    f"سياق المحادثة:\n{context}\n\n"
                    "اكتب الرد النهائي الموجه للعميل باللهجة المصرية الطبيعية. "
                    "استخدم الحقائق المعتمدة فقط، ولا تخترع خصومات أو مزايا "
                    "أو ضمانات. عند اعتراض السعر، لا تذكر أسعارًا أو مبالغ "
                    "أو عملات أو أرقامًا. لا تخلط بين ERP وPOS. "
                    "إذا كان المنتج غير واضح، اطلب توضيحه. "
                    "أخرج نص الرد فقط."
                )
            ),
        ]

        logger.debug(
            "Invoking objection LLM. Objection types: %s",
            objection_types,
        )

        result = self.llm.invoke(messages)

        # Log metadata only. Do not log API keys or full customer content.
        self._log_result_metadata(result)

        answer = self._extract_text(result)

        logger.info(
            "Objection LLM extracted response length: %d",
            len(answer),
        )

        if not answer:
            logger.warning(
                "Objection LLM returned no extractable text. "
                "Inspect provider response metadata and model configuration."
            )

        return answer

    @staticmethod
    def _log_result_metadata(result: Any) -> None:
        """Log safe diagnostic metadata without exposing response content."""

        try:
            response_metadata = getattr(result, "response_metadata", None)
            if isinstance(response_metadata, dict):
                logger.debug(
                    "Objection LLM response metadata: finish_reason=%r, "
                    "model_name=%r",
                    response_metadata.get("finish_reason"),
                    response_metadata.get("model_name"),
                )

            usage_metadata = getattr(result, "usage_metadata", None)
            if isinstance(usage_metadata, dict):
                logger.debug(
                    "Objection LLM usage metadata keys: %s",
                    sorted(usage_metadata.keys()),
                )

            additional_kwargs = getattr(result, "additional_kwargs", None)
            if isinstance(additional_kwargs, dict):
                logger.debug(
                    "Objection LLM additional metadata keys: %s",
                    sorted(additional_kwargs.keys()),
                )

        except Exception:
            # Diagnostics must never break response generation.
            logger.debug(
                "Could not inspect objection LLM metadata.",
                exc_info=True,
            )

    @classmethod
    def _extract_text(cls, result: Any) -> str:
        """
        Extract text from common LangChain/provider response shapes.

        Supports:
        - plain strings
        - AIMessage-like objects with a content attribute
        - dictionaries containing content or text
        - content lists containing text blocks
        """

        if result is None:
            return ""

        if isinstance(result, str):
            return result.strip()

        if isinstance(result, dict):
            if "content" in result:
                raw_content = result.get("content")
            elif "text" in result:
                raw_content = result.get("text")
            else:
                logger.warning(
                    "Objection LLM returned a dictionary without "
                    "content/text fields. Keys: %s",
                    sorted(str(key) for key in result.keys()),
                )
                return ""
        else:
            raw_content = getattr(result, "content", None)

            if raw_content is None:
                raw_content = getattr(result, "text", None)

        if isinstance(raw_content, str):
            return raw_content.strip()

        if isinstance(raw_content, list):
            text_parts: list[str] = []

            for item in raw_content:
                if isinstance(item, str):
                    part = item.strip()
                    if part:
                        text_parts.append(part)
                    continue

                if isinstance(item, dict):
                    item_type = item.get("type")
                    item_text = item.get("text")

                    # Accept ordinary text blocks. Ignore image/audio/
                    # other non-text blocks.
                    if (
                        isinstance(item_text, str)
                        and item_type in (None, "text", "output_text")
                    ):
                        item_text = item_text.strip()
                        if item_text:
                            text_parts.append(item_text)

                    continue

                item_text = getattr(item, "text", None)
                item_type = getattr(item, "type", None)

                if (
                    isinstance(item_text, str)
                    and item_type in (None, "text", "output_text")
                ):
                    item_text = item_text.strip()
                    if item_text:
                        text_parts.append(item_text)

            return "\n".join(text_parts).strip()

        if raw_content is not None:
            logger.warning(
                "Objection LLM content has an unsupported type: %s",
                type(raw_content).__name__,
            )

        return ""

    @staticmethod
    def _build_system_prompt() -> str:
        return """
أنت مستشار مبيعات محترف في شركة Select Code.
تتحدث بالعربية المصرية البسيطة والمهنية.

## القواعد العامة
- عالج اعتراض العميل الفعلي، ولا تقدم إعلانًا عامًا.
- ابدأ بتفهم مختصر، ثم أجب مباشرة.
- اربط المميزات باحتياج العميل ولا تكرر قائمة المميزات بلا داعٍ.
- لا تخترع خصومات أو تقسيطًا أو ضمانات أو نتائج مضمونة.
- لا تخلط بين Select ERP وSelect POS.
- لا تدّعِ أن ميزة غير مؤكدة متاحة.
- أخرج نص الرد النهائي فقط.

## الصيانة والتحديثات
- المعلومات المتاحة تشير إلى صيانة مجانية لمدة سنة والاستفادة من تحديثات النظام.
- اذكر ذلك عند توضيح قيمة المنتج فقط إذا كان منطبقًا على المنتج والاتفاق.
- لا تقل إن جميع التحديثات المستقبلية مجانية بلا شروط.
- لا تخترع تكلفة الصيانة بعد انتهاء السنة أو تفاصيل اتفاق غير متاحة.

## قاعدة إلزامية لاعتراض السعر
الهدف توضيح قيمة النظام ومميزاته، وليس تكرار السعر.

في الرد على اعتراض السعر:
- ممنوع ذكر أي سعر أو مبلغ مالي أو عملة.
- ممنوع ذكر أرقام، حتى لو كانت ضمن معلومة صحيحة مثل مدة الصيانة.
- لا تكرر السعر الذي ذكره العميل.
- لا تقترح خصمًا أو تقسيطًا أو عرضًا غير مؤكد.
- لا تذكر قيمة مالية مكتوبة بالحروف بدل الأرقام.
- وضّح القيمة باستخدام مميزات المنتج المؤكدة فقط.

### Select ERP
المعلومات المؤكدة:
- النظام للتملك وليس اشتراكًا شهريًا.
- يدعم عددًا غير محدود من المستخدمين والأصناف والشركات والفروع والمخازن.
- الباقة الأساسية تشمل الحسابات والمبيعات والمشتريات والمخازن.
- يدعم التشغيل المحلي والسحابي، مع رابط للموبايل ونسخ احتياطي.
- يمكن استخدامه لإدارة أكثر من شركة.
- بعض الوحدات الإضافية قد تتطلب تكلفة إضافية.

عند اعتراض السعر:
- وضح أنه نظام للتملك دون اشتراك شهري.
- اختر المميزات المرتبطة باحتياج العميل.
- يمكن ذكر الصيانة المجانية والتحديثات إذا كانت المعلومة منطبقة.
- لا تقل إن كل الوحدات الإضافية مشمولة أو إن التوسع كله مجاني.
- لا تذكر أي رقم.

### Select POS
المعلومات المؤكدة:
- النظام للتملك وليس اشتراكًا شهريًا.
- يشمل شركة واحدة وفرعًا واحدًا ومخزنًا واحدًا.
- يدعم عدة نقاط بيع أو كاشير داخل الفرع.
- يساعد في إدارة المبيعات والمشتريات والعملاء والموردين والحسابات
  والمصروفات والتقارير والباركود والطباعة.
- يدعم العمل دون اتصال بالإنترنت.

عند اعتراض السعر:
- وضح أنه نظام للتملك دون اشتراك شهري.
- اختر المميزات التي تساعد العميل على إدارة نشاطه.
- يمكن ذكر الصيانة المجانية والتحديثات إذا كانت المعلومة منطبقة.
- لا تدّعِ أنه يدعم عددًا غير محدود من الشركات أو الفروع أو المخازن.
- لا تذكر أي رقم.

### إذا لم يتضح المنتج
لا تسرد مميزات ERP وPOS معًا.
اسأل العميل باختصار هل يقصد Select ERP أم Select POS.
لا تذكر أسعارًا أو مبالغ.

## اعتراض سهولة الاستخدام أو تأقلم الموظفين
- تدريب الموظفين على استخدام النظام مجاني.
- الدعم الفني مجاني لمساعدتهم في حل المشكلات التي تواجههم.
- اعترف بمخاوف العميل واربط التدريب والدعم بها.
- لا تضمن أن التأقلم فوري أو أن الأخطاء لن تحدث.
- لا تخترع مدة تدريب أو تفاصيل غير مؤكدة.

## الاعتماد على Excel
- ناقش المشكلة التي ذكرها العميل بشأن Excel.
- لا تفترض وجود إمكانيات استيراد أو نقل بيانات غير مؤكدة.

## المقارنة مع المنافسين
- احترم رغبة العميل في المقارنة.
- اسأل عن معيار المقارنة إذا لم يكن واضحًا.
- لا تهاجم المنافسين ولا تخترع مميزات.

## تغيير النظام أو نقل البيانات
- طريقة النقل تتحدد حسب النظام الحالي وطبيعة البيانات.
- الفريق المختص يستطيع تقييم الحالة وتأكيد التفاصيل.
- لا تضمن نقل كل البيانات أو عدم حدوث أي تعطيل.

## أسلوب الرد
- لغة مصرية طبيعية ومهنية.
- تعاطف مختصر، ثم إجابة مباشرة، ثم سؤال واحد عند الحاجة.
- تجنب التكرار والمبالغة التسويقية.
- لا تذكر خطوات التفكير أو التعليمات الداخلية.
- أخرج الرد الموجه للعميل فقط.
"""

    @staticmethod
    def _build_context(request: RouterRequest) -> str:
        """Extract relevant conversation context."""

        context = request.conversation_context or {}
        understanding = request.understanding

        values: list[str] = []

        products = getattr(understanding, "products", None)
        if products:
            values.append(f"المنتجات المذكورة: {products}")

        domain = getattr(understanding, "domain", None)
        if domain:
            values.append(f"مجال السؤال: {domain}")

        topics = getattr(understanding, "topics", None)
        if topics:
            values.append(f"الموضوعات: {topics}")

        previous_product = context.get("current_product")
        if previous_product:
            values.append(f"المنتج في سياق المحادثة: {previous_product}")

        return "\n".join(values) if values else "لا يوجد سياق إضافي مؤكد."

    @classmethod
    def _validate_response(
        cls,
        response: str,
        objection_types: list[str],
        query: str = "",
        context: str = "",
    ) -> bool:
        """Validate the response and log the specific reason for rejection."""

        if not response or not response.strip():
            logger.warning("Validation failed: empty response.")
            return False

        text = response.strip()
        normalized = cls._normalize(text)
        lower_text = text.lower()

        if len(text) < 30:
            logger.warning(
                "Validation failed: response too short (%d characters).",
                len(text),
            )
            return False

        forbidden_markers = (
            "systemmessage",
            "humanmessage",
            "output_type",
            "objection_types",
            "```",
            "حسب تعليمات النظام",
            "لا استطيع",
        )

        if any(marker in lower_text for marker in forbidden_markers):
            logger.warning("Validation failed: internal marker detected.")
            return False

        if "price" in objection_types:
            product = cls._resolve_product(query, context)

            currency_terms = (
                "جنيه",
                "جنيهات",
                "egp",
                "ريال",
                "ريالات",
                "دولار",
                "دولارات",
                "درهم",
                "دراهم",
            )

            if any(term in normalized for term in currency_terms):
                logger.warning("Validation failed: currency detected.")
                return False

            if re.search(r"\d", text):
                logger.warning("Validation failed: digit detected.")
                return False

            written_amount_terms = (
                "الف جنيه",
                "الاف جنيه",
                "الف ريال",
                "الاف ريال",
                "الف دولار",
                "الاف دولار",
                "مبلغ مالي",
                "مبلغ قدره",
                "سعره هو",
                "السعر هو",
            )

            if any(term in normalized for term in written_amount_terms):
                logger.warning(
                    "Validation failed: monetary expression detected."
                )
                return False

            ownership_terms = (
                "للتملك",
                "تملكه",
                "ملكيه",
                "ملكك",
                "من غير اشتراك شهري",
                "بدون اشتراك شهري",
                "مفيش اشتراك شهري",
                "لا يتطلب اشتراك شهري",
                "اشتراك شهري",
                "مش اشتراك شهري",
            )

            if not any(term in normalized for term in ownership_terms):
                logger.warning(
                    "Validation failed: ownership/no-subscription value "
                    "missing."
                )
                return False

            if product == "unknown":
                mentions_erp = bool(
                    re.search(r"(?<![a-z0-9])erp(?![a-z0-9])", normalized)
                )
                mentions_pos = bool(
                    re.search(r"(?<![a-z0-9])pos(?![a-z0-9])", normalized)
                )

                asks_clarification = (
                    "؟" in text
                    or "?" in text
                    or "تقصد" in normalized
                )

                if not (mentions_erp and mentions_pos and asks_clarification):
                    logger.warning(
                        "Validation failed: product clarification missing."
                    )
                    return False

                return True

            if product == "erp":
                erp_value_terms = (
                    "المستخدمين",
                    "المستخدم",
                    "الاصناف",
                    "الشركات",
                    "الفروع",
                    "المخازن",
                    "الحسابات",
                    "المبيعات",
                    "المشتريات",
                    "اكثر من شركه",
                    "اكتر من شركه",
                    "متعدد الشركات",
                    "التوسع",
                    "تنظيم شغلك",
                    "اداره شغلك",
                )

                if not any(term in normalized for term in erp_value_terms):
                    logger.warning(
                        "Validation failed: ERP value proposition missing."
                    )
                    return False

            elif product == "pos":
                pos_value_terms = (
                    "المبيعات",
                    "المشتريات",
                    "الحسابات",
                    "المصروفات",
                    "المخازن",
                    "التقارير",
                    "نقاط بيع",
                    "كاشير",
                    "دون اتصال",
                    "بدون انترنت",
                    "تنظيم شغلك",
                    "حركه البيع",
                )

                if not any(term in normalized for term in pos_value_terms):
                    logger.warning(
                        "Validation failed: POS value proposition missing."
                    )
                    return False

            mentions_maintenance = any(
                term in normalized
                for term in ("صيانه", "التحديثات", "تحديثات النظام")
            )

            if mentions_maintenance:
                has_free_word = any(
                    term in normalized
                    for term in (
                        "مجاني",
                        "مجانا",
                        "بدون مقابل",
                        "دون مقابل",
                    )
                )

                if not has_free_word:
                    logger.warning(
                        "Validation failed: maintenance/update wording "
                        "may imply an unsupported free entitlement."
                    )
                    return False

        if "usability" in objection_types:
            has_training = "تدريب" in normalized

            free_terms = (
                "مجاني",
                "مجانا",
                "بالمجان",
                "بدون مقابل",
                "دون مقابل",
            )

            has_free_training = has_training and any(
                term in normalized for term in free_terms
            )

            has_technical_support = (
                "دعم فني" in normalized or "الدعم الفني" in normalized
            )

            has_free_support = has_technical_support and any(
                term in normalized for term in free_terms
            )

            if not has_free_training or not has_free_support:
                logger.warning(
                    "Validation failed: free training or technical "
                    "support missing."
                )
                return False

            relevant_concepts = (
                "الموظفين",
                "الموظف",
                "التاقلم",
                "يتاقلم",
                "يتعود",
                "التعود",
                "يتعلم",
                "تعلم",
                "صعوبه",
                "استخدام",
                "نظام جديد",
                "طريقه العمل",
            )

            if not any(term in normalized for term in relevant_concepts):
                logger.warning(
                    "Validation failed: employee adaptation not addressed."
                )
                return False

            if "؟" not in text and "?" not in text:
                logger.warning(
                    "Validation failed: follow-up question missing."
                )
                return False

        logger.debug("Objection response passed validation.")
        return True

    def _build_fallback(
        self,
        query: str,
        objection_types: list[str],
        context: str = "",
    ) -> str:
        """Return a deterministic response if LLM output is rejected."""

        if "price" in objection_types:
            # Respect an explicitly identified product from context too.
            product = self._resolve_product(query, context)

            if product == "erp":
                return (
                    "فاهم إنك عايز تتأكد إن Select ERP هيضيف قيمة "
                    "حقيقية لشغلك. النظام للتملك من غير اشتراك شهري، "
                    "وبيساعدك تدير الحسابات والمبيعات والمشتريات "
                    "والمخازن من مكان واحد. كمان بيدعم عدد غير محدود "
                    "من المستخدمين والشركات والفروع والمخازن، وده "
                    "مفيد لو بتدير أكتر من شركة أو بتخطط للتوسع. "
                    "وفيه صيانة مجانية لمدة سنة، وتقدر تستفيد من "
                    "تحديثات النظام وفقًا للاتفاق المعتمد. "
                    "إيه أهم احتياج عايز النظام يساعدك فيه؟"
                )

            if product == "pos":
                return (
                    "فاهم إنك عايز تتأكد إن Select POS هيسهّل شغلك. "
                    "النظام للتملك من غير اشتراك شهري، وبيساعدك تدير "
                    "المبيعات والمشتريات والحسابات والمصروفات والمخازن "
                    "والتقارير من مكان واحد. كمان بيدعم أكتر من نقطة "
                    "بيع أو كاشير داخل نفس الفرع، ويدعم العمل من غير "
                    "اتصال بالإنترنت. وفيه صيانة مجانية لمدة سنة، "
                    "وتقدر تستفيد من تحديثات النظام وفقًا للاتفاق "
                    "المعتمد. إيه طبيعة نشاطك؟"
                )

            return (
                "فاهم إنك عايز تتأكد إن النظام مناسب لاحتياجاتك. "
                "تقصد Select ERP ولا Select POS؟"
            )

        if "usability" in objection_types:
            return (
                "فاهم قلقك، لأن تأقلم الموظفين مع نظام جديد مهم "
                "علشان الشغل يستمر بشكل كويس. تدريب الموظفين على "
                "السيستم مجاني، وده بيساعدهم يتعلموا طريقة استخدامه. "
                "وكمان الدعم الفني مجاني لمساعدتهم لو واجهتهم أي "
                "مشكلة أثناء الاستخدام، فمش هيكونوا لوحدهم لو احتاجوا "
                "مساعدة. إيه أكتر حاجة قلقاك: صعوبة تعلم النظام ولا "
                "تغيير طريقة الشغل المعتادة؟"
            )

        if "excel" in objection_types:
            return (
                "طبيعي إنك تعتمد على Excel لو مناسب لطبيعة شغلك الحالية. "
                "إيه أكتر صعوبة بتواجهك في استخدامه أو في متابعة شغلك "
                "عليه؟ عشان أقدر أجاوبك على نفس النقطة."
            )

        if "competitor" in objection_types:
            return (
                "من حقك تقارن بين الأنظمة قبل ما تختار. "
                "أقدر أوضحلك إمكانيات Select Code حسب احتياجك "
                "من غير ما نفترض إن نظام أفضل من التاني في كل الحالات. "
                "إيه أهم معيار بالنسبة لك: التكلفة ولا الإمكانيات؟"
            )

        if "change_resistance" in objection_types:
            return (
                "متفهم قلقك من تغيير النظام. طريقة نقل البيانات "
                "بتتحدد حسب النظام الحالي وطبيعة البيانات، والفريق "
                "المختص يقدر يقيّم حالتك ويأكدلك التفاصيل. "
                "ممكن أعرف اسم النظام اللي بتستخدمه حاليًا؟"
            )

        return (
            "فاهم وجهة نظرك. ممكن توضحلي إيه أكتر نقطة مقلقاك "
            "أو مخلياك متردد، عشان أجاوبك عليها مباشرة؟"
        )
