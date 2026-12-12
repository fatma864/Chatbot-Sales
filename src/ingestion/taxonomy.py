
"""
taxonomy.py
===========

Single source of truth for:
- Text normalization
- Product names and explicit aliases
- Intent definitions and rule-based detection
- Knowledge types
- Topics and topic aliases
- Section-title cleaning
- Tokenization

Important:
- Select Code is the company, NOT a product.
- Products are Select POS and Select ERP.
- Product detection is explicit only.
- Topic detection does not infer product or intent.
- Intent detection is rule-based and does not call an LLM.
- Unknown intent is not automatically out of scope.
- Chunk topics are not required in chunks.json.
"""

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


# ============================================================
# NORMALIZATION
# ============================================================

_CHAR_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ة": "ه",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
})

_DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_TASHKEEL_TATWEEL = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")
_AKTAR = re.compile(r"(?<!\w)(?:اكتر|اكثر)(?!\w)")


def normalize(text: Any) -> str:
    """Normalize Arabic/English text consistently."""

    if text is None:
        return ""

    text = str(text).lower()
    text = text.translate(_CHAR_MAP)
    text = text.translate(_DIGIT_MAP)
    text = _TASHKEEL_TATWEEL.sub("", text)
    text = _PUNCT.sub(" ", text)
    text = _AKTAR.sub("اكثر", text)

    return _SPACES.sub(" ", text).strip()


def has_term(norm_text: str, norm_term: str) -> bool:
    """Check whether a normalized term occurs in normalized text."""

    if not norm_text or not norm_term:
        return False

    if re.search(r"[a-z0-9]", norm_term):
        pattern = (
            rf"(?<![a-z0-9])"
            rf"{re.escape(norm_term)}"
            rf"(?![a-z0-9])"
        )
        return re.search(pattern, norm_text) is not None

    return norm_term in norm_text


# ============================================================
# PRODUCTS
# ============================================================

PRODUCT_POS = "Select POS"
PRODUCT_ERP = "Select ERP"

# Select Code is the company, not a product.
COMPANY_NAME = "Select Code"

PRODUCTS = {
    PRODUCT_POS,
    PRODUCT_ERP,
}

PRODUCT_EXPLICIT_ALIASES: Dict[str, List[str]] = {
    PRODUCT_POS: [
        "select pos",
        "selectpos",
        "pos",
        "نقطة البيع",
        "نقاط البيع",
        "نقطة بيع",
    ],
    PRODUCT_ERP: [
        "select erp",
        "selecterp",
        "erp",
    ],
}

COMPANY_EXPLICIT_ALIASES = [
    "select code",
    "selectcode",
    "شركة select code",
    "شركة سيلكت كود",
    "سيلكت كود",
]

MULTI_PRODUCT_QUERY_CUES = (
    "النظامين",
    "النظامان",
    "الاتنين",
    "كلا النظامين",
    "البرنامجين",
    "المنتجين",
    "المنتجان",
)


def is_multi_product_query(text: Any) -> bool:
    """Return True when the query explicitly refers to multiple products."""

    norm_text = normalize(text)

    return any(
        has_term(norm_text, normalize(cue))
        for cue in MULTI_PRODUCT_QUERY_CUES
    )


def detect_explicit_products(text: Any) -> List[str]:
    """Return only explicitly mentioned products."""

    norm_text = normalize(text)
    found: List[str] = []

    for product, aliases in PRODUCT_EXPLICIT_ALIASES.items():
        if any(
            has_term(norm_text, normalize(alias))
            for alias in aliases
        ):
            found.append(product)

    return found


def mentions_company(text: Any) -> bool:
    """Return True if the company name is explicitly mentioned."""

    norm_text = normalize(text)

    return any(
        has_term(norm_text, normalize(alias))
        for alias in COMPANY_EXPLICIT_ALIASES
    )


# ============================================================
# INTENTS
# ============================================================

INTENT_CAPABILITY = "product_capability"
INTENT_BUSINESS = "business_use_case"
INTENT_OBJECTION = "objection"
INTENT_COMPARISON = "comparison"
INTENT_COMPANY = "company_information"
INTENT_COMPANY_SERVICES = "company_services"
INTENT_PRODUCT_INFO = "product_information"
INTENT_PRICING = "pricing"
INTENT_DEMO = "demo_request"
INTENT_SUPPORT = "support"
INTENT_MAINTENANCE = "maintenance"
INTENT_TRAINING = "training"
INTENT_INTEGRATION = "integration"
INTENT_MIGRATION = "data_migration"
INTENT_HANDOFF = "handoff"
INTENT_PURCHASE = "purchase_intent"
INTENT_GENERAL = "general_information"
INTENT_GREETING = "greeting"
INTENT_QUALIFICATION = "qualification"
INTENT_OUT_OF_SCOPE = "out_of_scope"


INTENTS = {
    INTENT_CAPABILITY,
    INTENT_BUSINESS,
    INTENT_OBJECTION,
    INTENT_COMPARISON,
    INTENT_COMPANY,
    INTENT_COMPANY_SERVICES,
    INTENT_PRODUCT_INFO,
    INTENT_PRICING,
    INTENT_DEMO,
    INTENT_SUPPORT,
    INTENT_MAINTENANCE,
    INTENT_TRAINING,
    INTENT_INTEGRATION,
    INTENT_MIGRATION,
    INTENT_HANDOFF,
    INTENT_PURCHASE,
    INTENT_GENERAL,
    INTENT_GREETING,
    INTENT_QUALIFICATION,
    INTENT_OUT_OF_SCOPE,
}

INTENT_TO_SHAPE = {
    intent: intent
    for intent in INTENTS
}


INTENT_RULES: Dict[str, List[str]] = {
    INTENT_CAPABILITY: [
        "هل النظام يدعم",
        "هل البرنامج يدعم",
        "هل النظام بيشتغل",
        "هل البرنامج بيشتغل",
        "هل النظام فيه",
        "هل البرنامج فيه",
        "هل فيه",
        "هل النظام يسمح",
        "هل البرنامج يسمح",
        "هل النظام ممكن",
        "هل البرنامج ممكن",
        "هل اقدر",
        "هل اقدر اعمل",
        "هل اقدر استخدم",
        "هل يمكن",
        "هل متاح",
        "هل الخاصية موجودة",
        "هل الميزة موجودة",
        "فيه امكانية",
        "يدعم",
        "بيشتغل",
        "يسمح ب",
        "موجود في النظام",
        "موجود في البرنامج",
        "مميزات البرنامج",
        "مميزات النظام",
        "خصائص البرنامج",
        "امكانيات البرنامج",
        "مميزات select pos",
        "مميزات select erp",
        "امكانيات select pos",
        "امكانيات select erp",
        "خصائص select pos",
        "خصائص select erp",
    ],

    INTENT_BUSINESS: [
        "عندي مطعم",
        "عندي كافيه",
        "عندي محل",
        "عندي شركة",
        "عندي مصنع",
        "عندي مكتب",
        "عندي صيدلية",
        "عندي نشاط",
        "عندي مشروع",
        "شغال في مطعم",
        "شغال في كافيه",
        "شغال في محل",
        "شغال في مصنع",
        "نشاطي",
        "نشاط الشركة",
        "نشاط المحل",
        "نشاط تجاري",
        "ينفع للنشاط",
        "ينفع لنشاط",
        "يناسب النشاط",
        "يناسب نشاط",
        "مناسب للنشاط",
        "مناسب لنشاط",
        "ينفع للمطاعم",
        "ينفع للكافيهات",
        "ينفع للمحلات",
        "ينفع للمصانع",
        "ينفع للشركات",
        "مناسب للمطاعم",
        "مناسب للكافيهات",
        "مناسب للمحلات",
        "مناسب للمصانع",
        "مناسب للشركات",
    ],

    INTENT_OBJECTION: [
        "مش محتاج برنامج",
        "مش محتاج النظام",
        "مش محتاج سيستم",
        "مش عايز برنامج",
        "مش عايز النظام",
        "مش عايز سيستم",
        "مش محتاجه",
        "شغال على excel",
        "شغال بالاكسل",
        "بستخدم excel",
        "بستخدم اكسل",
        "عندي excel",
        "عندي اكسل",
        "بستخدم دفتر",
        "بستخدم دفاتر",
        "بشتغل يدوي",
        "شغال يدوي",
        "تسجيل يدوي",
        "غالي",
        "السعر غالي",
        "البرنامج غالي",
        "النظام غالي",
        "التكلفة عالية",
        "التكلفة غالية",
        "مش مستاهل",
        "مش محتاجين",
        "مش مناسب لينا",
        "عندي برنامج بالفعل",
        "عندي نظام بالفعل",
        "عندي برنامج تاني",
        "عندي نظام تاني",
        "شغال على برنامج تاني",
        "شغال على نظام تاني",
        "مش عايز اغير",
        "مش عايز اغير النظام",
        "مش عايز اغير البرنامج",
        "السعر عالي",
        "مش معايا ميزانية",
        "ميزانيتي مش كفاية",
        "البرنامج مش مناسب",
        "مش شايف اني محتاجه",
        "مش شايف اني محتاج برنامج",
        "مش مقتنع",
        "هكمل بالطريقة الحالية",
    ],

    INTENT_COMPARISON: [
        "مقارنة",
        "الفرق بين",
        "الفرق عن",
        "ايه الفرق",
        "ما الفرق",
        "احسن من",
        "افضل من",
        "ايه الاحسن",
        "ايه الافضل",
        "احسن ولا",
        "افضل ولا",
        "مقارنة بين النظامين",
        "مقارنة بين البرنامجين",
        "نظام اخر",
        "نظام تاني",
        "برنامج اخر",
        "برنامج تاني",
        "منافس",
        "منافسة",
        "النظام الحالي",
        "البرنامج الحالي",
        "انهي افضل",
        "انهي احسن",
        "قارن بين",
        "ايه الاختلاف",
        "الاختلافات بين",
    ],

    INTENT_COMPANY: [
        "مين الشركة",
        "ما هي الشركة",
        "ايه الشركة",
        "عن الشركة",
        "معلومات عن الشركة",
        "نبذة عن الشركة",
        "الشركة اتاسست",
        "تاريخ الشركة",
        "الشركة بدأت",
        "بدأت الشركة",
        "عدد العملاء",
        "عملاء الشركة",
        "عملاءكم",
        "بتخدم كام شركة",
        "بتشتغلوا مع كام شركة",
        "خبرة الشركة",
        "خبرتكم",
        "مقر الشركة",
        "عنوان الشركة",
        "الشركة موجودة في",
        "فين الشركة",
        "مين انتم",
        "عرفني بالشركة",
        "عايز اعرف معلومات عن الشركة",
        "عاوز اعرف معلومات عن الشركة",
        "معلومات عن select code",
        "تاريخ select code",
        "مين select code",
        "ايه هي select code",
        "عرفني على select code",
        "عرفني ب select code",
        "نبذة عن select code",
    ],

    INTENT_COMPANY_SERVICES: [
        "ايه الخدمات اللي الشركة بتقدمها",
        "ما هي خدمات الشركة",
        "ايه هي خدمات الشركة",
        "خدمات الشركة",
        "خدماتكم",
        "الشركة بتقدم ايه",
        "بتقدموا ايه من خدمات",
        "ايه الخدمات المتاحة عندكم",
        "الخدمات اللي بتقدموها",
        "ما الخدمات التي تقدمها الشركة",
        "هل بتقدموا خدمات",
        "الخدمات المتاحة",
        "ايه اللي بتقدموه",
        "بتقدموا ايه",
        "بتعملوا ايه",
        "مجالات شغلكم",
        "مجالات عمل الشركة",
        "حلولكم ايه",
        "الحلول اللي بتقدموها",
        "انواع البرامج عندكم",
        "ايه البرامج اللي عندكم",
        "ايه برامجكم",
        "برامجكم",
        "منتجاتكم",
        "حلول الشركة",
        "خدمات select code",
        "خدمات سيلكت كود",
        "ايه اهم مميزات برامجكم",
        "اهم مميزات برامجكم",
        "مميزات برامجكم",
        "مميزات برامج الشركة",
        "مميزات برامج select code",
        "ايه اهم مميزات منتجاتكم",
        "مميزات منتجاتكم",
        "ايه اللي الشركة بتقدمه",
        "الشركة بتقدم خدمات ايه",
        "هل بتطوروا مواقع",
        "هل بتعملوا مواقع",
        "هل بتطوروا تطبيقات",
        "هل بتعملوا تطبيقات موبايل",
        "تطوير مواقع",
        "تطوير تطبيقات",
        "برامج مخصصة",
        "تطوير برامج مخصصة",
    ],

    INTENT_PRODUCT_INFO: [
        "معلومات عن البرنامج",
        "معلومات عن النظام",
        "عايز اعرف عن البرنامج",
        "عاوز اعرف عن البرنامج",
        "عايز اعرف عن النظام",
        "عاوز اعرف عن النظام",
        "عرفني على البرنامج",
        "عرفني على النظام",
        "اشرحلي البرنامج",
        "اشرحلي النظام",
        "ايه هو البرنامج",
        "ما هو البرنامج",
        "ايه هو select pos",
        "ايه هو select erp",
        "معلومات عن select pos",
        "معلومات عن select erp",
        "شرح select pos",
        "شرح select erp",
        "البرنامج بيقدم ايه",
        "النظام بيقدم ايه",
        "البرنامج عبارة عن ايه",
        "النظام عبارة عن ايه",
        "عايز اعرف تفاصيل select pos",
        "عايز اعرف تفاصيل select erp",
        "تفاصيل select pos",
        "تفاصيل select erp",
    ],

    INTENT_PRICING: [
        "سعر البرنامج",
        "سعر النظام",
        "سعر select",
        "سعر select pos",
        "سعر select erp",
        "select pos بكام",
        "select erp بكام",
        "سعر البرنامج كام",
        "البرنامج بكام",
        "النظام بكام",
        "كام سعر البرنامج",
        "كام سعر النظام",
        "كم سعر البرنامج",
        "كم سعر النظام",
        "السعر كام",
        "الاسعار كام",
        "عايز اعرف السعر",
        "عاوز اعرف السعر",
        "عايز اعرف اسعار",
        "عاوز اعرف اسعار",
        "عايز عرض سعر",
        "عاوز عرض سعر",
        "طلب عرض سعر",
        "عرض سعر",
        "تكلفة البرنامج",
        "تكلفة النظام",
        "تكلفة select pos",
        "تكلفة select erp",
        "تكلفة الاشتراك",
        "الاشتراك الشهري",
        "هل فيه اشتراك شهري",
        "سعر الترخيص",
        "سعر النسخة",
        "اسعار البرامج",
        "اسعاركم",
        "سعركم",
        "كام جنيه",
    ],

    INTENT_DEMO: [
        "عايز اجرب البرنامج",
        "عاوز اجرب البرنامج",
        "عايز اجرب النظام",
        "عاوز اجرب النظام",
        "عايز اجرب select pos",
        "عايز اجرب select erp",
        "عايز نسخة تجريبية",
        "عاوز نسخة تجريبية",
        "عايز ديمو",
        "عاوز ديمو",
        "محتاج ديمو",
        "ممكن ديمو",
        "ممكن اجرب البرنامج",
        "ممكن اجرب النظام",
        "عايز اشوف البرنامج",
        "عايز اشوف النظام",
        "عرض تجريبي",
        "نسخة تجريبية",
        "تجربة مجانية",
        "اجرب البرنامج",
        "اجرب النظام",
        "demo",
        "trial",
    ],

    INTENT_SUPPORT: [
        "البرنامج مش شغال",
        "النظام مش شغال",
        "البرنامج لا يعمل",
        "النظام لا يعمل",
        "في مشكلة في البرنامج",
        "في مشكلة في النظام",
        "عندي مشكلة فنية",
        "مشكلة فنية",
        "البرنامج بيهنج",
        "النظام بيهنج",
        "البرنامج بيفصل",
        "النظام بيفصل",
        "مش عارف اشغل البرنامج",
        "مش عارف افتح البرنامج",
        "مش عارف استخدم البرنامج",
        "مش عارف ادخل على البرنامج",
        "مش عارف اسجل دخول",
        "مشكلة في تسجيل الدخول",
        "مشكلة في الدخول",
        "عايز دعم فني",
        "محتاج دعم فني",
        "عايز اكلم الدعم الفني",
        "محتاج مساعدة فنية",
        "الدعم الفني",
        "technical support",
    ],

    INTENT_MAINTENANCE: [
        "عايز صيانة",
        "محتاج صيانة",
        "صيانة البرنامج",
        "صيانة النظام",
        "تجديد الصيانة",
        "تكلفة الصيانة",
        "عقد الصيانة",
        "صيانة سنوية",
        "صيانة بعد السنة",
        "تحديث البرنامج",
        "تحديثات البرنامج",
        "تحديث النظام",
        "maintenance",
    ],

    INTENT_TRAINING: [
        "عايز تدريب",
        "محتاج تدريب",
        "تدريب على البرنامج",
        "تدريب على النظام",
        "طريقة التدريب",
        "هل فيه تدريب",
        "هل بتقدموا تدريب",
        "شرح استخدام البرنامج",
        "شرح استخدام النظام",
        "تدريب الموظفين",
        "تدريب الكاشير",
        "training",
    ],

    INTENT_INTEGRATION: [
        "عايز اربط البرنامج",
        "عاوز اربط البرنامج",
        "ربط البرنامج",
        "ربط النظام",
        "تكامل مع نظام تاني",
        "تكامل مع برنامج تاني",
        "ربط مع نظام",
        "ربط مع برنامج",
        "ربط مع erp",
        "ربط مع pos",
        "ربط مع api",
        "تكاملات البرنامج",
        "هل فيه api",
        "هل يدعم api",
        "integration",
    ],

    INTENT_MIGRATION: [
        "عايز انقل بياناتي",
        "عاوز انقل بياناتي",
        "نقل البيانات",
        "نقل بيانات",
        "ترحيل البيانات",
        "ترحيل بيانات",
        "استيراد البيانات",
        "استيراد بيانات",
        "نقل بيانات من excel",
        "نقل بيانات من اكسل",
        "انقل بياناتي من البرنامج القديم",
        "نقل البيانات من النظام القديم",
        "تنقلوا بياناتي",
        "migration",
    ],

    INTENT_HANDOFF: [
        "عايز اكلم موظف",
        "عاوز اكلم موظف",
        "عايز اكلم حد",
        "عاوز اكلم حد",
        "عايز اكلم شخص",
        "عايز اكلم المبيعات",
        "عاوز اكلم المبيعات",
        "عايز اكلم موظف من المبيعات",
        "عايز اتكلم مع المبيعات",
        "عايز اكلم خدمة العملاء",
        "عايز اكلم الدعم",
        "عايز اتواصل مع موظف",
        "عايز اتواصل مع حد",
        "عايز حد يكلمني",
        "عايز حد يتواصل معايا",
        "عايز اكلم مسؤول",
        "حولني لموظف",
        "حولني للمبيعات",
        "عايز اكلم انسان",
        "عايز اتكلم مع شخص حقيقي",
        "تواصل مع المبيعات",
        "كلموني",
        "حد يتواصل معايا",
    ],

    INTENT_PURCHASE: [
        "عايز اشتري البرنامج",
        "عاوز اشتري البرنامج",
        "عايز اشتري النظام",
        "عاوز اشتري النظام",
        "عايز اشتري select pos",
        "عايز اشتري select erp",
        "عايز اشتري",
        "عاوز اشتري",
        "عايز اشتراك",
        "عاوز اشتراك",
        "عايز اشترك",
        "عاوز اشترك",
        "عايز ابدأ الشراء",
        "عايز اتعاقد",
        "عاوز اتعاقد",
        "عايز احجز البرنامج",
        "عايز اشتري نسخة",
        "عايز ابدأ استخدام البرنامج",
        "ازاي اشتري",
        "ازاي اشترك",
        "كيفية الشراء",
        "طريقة الشراء",
        "مستعد اشتري",
        "مستعد اتعاقد",
    ],

    INTENT_QUALIFICATION: [
        "ابدا ازاي",
        "اشتري ازاي",
        "اشترك ازاي",
        "ازاي ابدأ",
        "حد يكلمني",
        "حد يتواصل معايا",
        "عايز اتواصل مع حد",
        "عدد الفروع",
        "عدد الموظفين",
        "عدد المستخدمين",
        "عندي فرعين",
        "عندي فرع واحد",
        "عندي ثلاث فروع",
        "عندنا فروع",
        "ميزانيتي",
        "ميزانية",
        "محتاج كام مستخدم",
        "عدد الكاشيرات",
        "عدد المخازن",
        "عندي كام فرع",
    ],

    INTENT_OUT_OF_SCOPE: [
        "الجو عامل ايه",
        "حالة الطقس",
        "الطقس النهارده",
        "درجة الحرارة",
        "هتمطر النهارده",
        "طريقة عمل الكيك",
        "طريقة عمل البيتزا",
        "وصفة طبخ",
        "نتيجة ماتش",
        "مباراة النهارده",
        "الدوري الانجليزي",
        "عاصمة فرنسا",
        "اخبار السياسة",
    ],

    # FIX: These two intents are declared in INTENTS and therefore
    # must also exist as keys in INTENT_RULES.
    INTENT_GENERAL: [
        "معلومات عامة",
        "عايز معلومات",
        "عاوز معلومات",
        "عايز اعرف معلومات",
        "عاوز اعرف معلومات",
        "محتاج معلومات",
        "ممكن معلومات",
        "ممكن اعرف اكتر",
        "عايز اعرف اكتر",
        "عاوز اعرف اكتر",
        "محتاج اعرف اكتر",
        "ممكن توضيح",
        "محتاج توضيح",
        "ممكن شرح",
        "عايز تفاصيل",
        "عاوز تفاصيل",
        "تفاصيل اكتر",
    ],

    INTENT_GREETING: [
        "السلام عليكم",
        "وعليكم السلام",
        "صباح الخير",
        "صباح النور",
        "مساء الخير",
        "مساء النور",
        "اهلا وسهلا",
        "اهلا بحضرتك",
        "اهلا بيك",
        "اهلا",
        "مرحبا",
        "هاي",
        "hello",
        "hi",
        "hey",
    ],
}


# Higher scores win; this order resolves ties.
INTENT_PRIORITY = [
    INTENT_COMPARISON,
    INTENT_OBJECTION,
    INTENT_HANDOFF,
    INTENT_PURCHASE,
    INTENT_PRICING,
    INTENT_DEMO,
    INTENT_SUPPORT,
    INTENT_MAINTENANCE,
    INTENT_TRAINING,
    INTENT_INTEGRATION,
    INTENT_MIGRATION,
    INTENT_QUALIFICATION,
    INTENT_CAPABILITY,
    INTENT_BUSINESS,
    INTENT_COMPANY_SERVICES,
    INTENT_COMPANY,
    INTENT_PRODUCT_INFO,
    INTENT_OUT_OF_SCOPE,
    INTENT_GENERAL,
    INTENT_GREETING,
]


INTENT_RULES_NORM: Dict[str, List[str]] = {
    intent: sorted(
        {
            normalize(alias)
            for alias in aliases
            if normalize(alias)
        },
        key=lambda alias: (-len(alias.split()), -len(alias), alias),
    )
    for intent, aliases in INTENT_RULES.items()
}


# ============================================================
# GREETING / SMALL TALK
# ============================================================

GREETING_PHRASES: List[str] = [
    "السلام عليكم",
    "وعليكم السلام",
    "ورحمة الله وبركاته",
    "سلام",
    "اهلا",
    "اهلا وسهلا",
    "اهلا بيك",
    "اهلا بحضرتك",
    "مرحبا",
    "هاي",
    "هلا",
    "صباح الخير",
    "صباح النور",
    "مساء الخير",
    "مساء النور",
    "ازيك",
    "ازيكم",
    "عامل ايه",
    "شكرا",
    "شكرا جزيلا",
    "متشكر",
    "تسلم",
    "تسلم ايدك",
    "ميرسي",
    "مع السلامة",
    "في امان الله",
    "تمام",
    "اوكي",
    "حاضر",
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "bye",
]

_GREETING_PHRASES_NORM: List[str] = sorted(
    {
        normalize(phrase)
        for phrase in GREETING_PHRASES
        if normalize(phrase)
    },
    key=lambda phrase: (-len(phrase), phrase),
)

_GREETING_FILLERS: Set[str] = {
    normalize(word)
    for word in [
        "يا", "باشا", "استاذ", "استاذة", "دكتور", "دكتورة",
        "فندم", "يافندم", "بيه", "هانم", "مهندس", "حضرتك",
        "لحضرتك", "ليك", "ليكم", "جدا", "كتير", "جزيلا",
        "بكم", "بيكم", "كلكم",
    ]
}


def is_greeting_only(text: Any) -> bool:
    """Return True for a greeting/acknowledgement without another request."""

    norm_text = normalize(text)

    if not norm_text:
        return False

    remaining = f" {norm_text} "
    matched = False

    for phrase in _GREETING_PHRASES_NORM:
        token = f" {phrase} "

        while token in remaining:
            matched = True
            remaining = remaining.replace(token, " ")

    if not matched:
        return False

    leftovers = [
        word
        for word in remaining.split()
        if word not in _GREETING_FILLERS
    ]

    return not leftovers


def _intent_matches(
    norm_text: str,
    aliases: List[str],
) -> List[str]:
    """Return matched aliases, preferring longer phrases."""

    candidates = [
        alias
        for alias in aliases
        if has_term(norm_text, alias)
    ]

    candidates.sort(
        key=lambda alias: (-len(alias), -len(alias.split()), alias)
    )

    kept: List[str] = []

    for alias in candidates:
        if any(alias in longer for longer in kept):
            continue

        kept.append(alias)

    return kept


def detect_intent(text: Any) -> Dict[str, Any]:
    """
    Detect the primary intent using rules only.

    Unknown messages remain general_information unless an explicit
    out-of-scope rule matches.

    Confidence is a rule-strength heuristic, not a calibrated probability.
    """

    norm_text = normalize(text)

    if not norm_text:
        return {
            "name": INTENT_GENERAL,
            "confidence": 0.0,
        }

    if is_greeting_only(norm_text):
        return {
            "name": INTENT_GREETING,
            "confidence": 0.95,
        }

    scores: Dict[str, int] = {}

    for intent, aliases in INTENT_RULES_NORM.items():
        matches = _intent_matches(norm_text, aliases)

        if not matches:
            continue

        weights = [
            min(4, max(1, len(alias.split())))
            for alias in matches
        ]

        scores[intent] = max(weights) + min(
            2,
            max(0, len(weights) - 1),
        )

    if not scores:
        return {
            "name": INTENT_GENERAL,
            "confidence": 0.40,
        }

    # Do not mark a mixed, in-scope message as entirely out of scope.
    if INTENT_OUT_OF_SCOPE in scores:
        has_in_scope_intent = any(
            intent != INTENT_OUT_OF_SCOPE
            for intent in scores
        )

        if has_in_scope_intent:
            scores.pop(INTENT_OUT_OF_SCOPE)

    if set(scores) == {INTENT_OUT_OF_SCOPE}:
        return {
            "name": INTENT_OUT_OF_SCOPE,
            "confidence": 0.90,
        }

    priority_index = {
        intent: index
        for index, intent in enumerate(INTENT_PRIORITY)
    }

    best_intent = min(
        scores,
        key=lambda intent: (
            -scores[intent],
            priority_index.get(intent, 999),
        ),
    )

    best_score = scores[best_intent]

    if best_score >= 4:
        confidence = 0.95
    elif best_score == 3:
        confidence = 0.90
    elif best_score == 2:
        confidence = 0.80
    else:
        confidence = 0.70

    return {
        "name": best_intent,
        "confidence": confidence,
    }


# ============================================================
# KNOWLEDGE TYPES
# ============================================================

KNOWLEDGE_TYPES = {
    "faq",
    "product_knowledge",
    "business_use_case",
    "objection",
    "company_profile",
}


def is_valid_knowledge_type(value: Any) -> bool:
    """Check whether a knowledge_type value is supported."""

    return isinstance(value, str) and value in KNOWLEDGE_TYPES


# ============================================================
# TOPICS AND ALIASES
# ============================================================

TOPICS: Dict[str, List[str]] = {
    # POS / ERP business features
    "sales": [
        "مبيعات", "بيع", "كاشير", "نقطة البيع",
        "نقاط البيع", "نقطة بيع", "مرتجع", "مرتجعات",
    ],
    "discounts": [
        "خصم", "خصومات", "تخفيض", "كوبون", "discount",
        "يدعم العروض", "العروض والخصومات", "عروض وخصومات",
    ],
    # "products" means inventory items inside the software,
    # not Select Code's own products.
    "products": [
        "اصناف", "صنف", "منتج", "منتجات", "product",
    ],
    "units": [
        "وحدات", "وحدة", "وحدات متعددة",
    ],
    "barcode": [
        "باركود", "barcode", "ماسح ضوئي", "scanner", "اسكانر",
    ],
    "inventory": [
        "مخزون", "جرد", "inventory", "stock",
        "FIFO", "first in first out",
        "الوارد اولا يصرف اولا",
    ],
    "warehouses": [
        "مخزن", "مخازن", "مستودع", "warehouse",
    ],
    "purchases": [
        "مشتريات", "فاتورة شراء", "فواتير شراء",
        "طلبات شراء", "اوامر شراء", "مرتجع شراء",
        "purchase", "purchases",
    ],
    "customers": [
        "عملاء", "مستفيد", "customer", "حساب العميل",
        "مديونيات", "حد ائتمان",
    ],
    "suppliers": [
        "مورد", "موردين", "supplier",
    ],
    "accounting": [
        "محاسبة", "حسابات", "قيود", "accounting",
        "خزينة", "خزائن", "بنوك", "حساب بنكي",
        "حسابات بنكية",
    ],
    "payments": [
        "سداد", "مدفوعات", "طرق الدفع", "طرق دفع",
        "طريقة دفع", "دفع", "الدفع", "دفع الاقساط",
        "payment", "visa", "فيزا", "mastercard", "ماستر",
        "كاش", "تحويل", "محفظة", "محافظ الكترونية",
    ],
    "installments": [
        "تقسيط", "اقساط", "قسط",
    ],
    "reports": [
        "تقارير", "تقرير", "لوحة التحكم",
        "dashboard", "report",
    ],
    "branches": [
        "فرع", "فروع", "branch", "branches",
    ],
    "companies": [
        "شركات", "اكثر من شركة", "شركة واحدة",
        "متعدد الشركات", "multi company",
    ],
    "users_permissions": [
        "صلاحيات", "صلاحية", "مستخدم", "مستخدمين",
        "users", "permission", "permissions",
    ],
    "shifts": [
        "وردية", "ورديات", "شيفت", "شيفتات", "shift",
    ],
    "hr": [
        "موارد بشرية", "شئون العاملين", "موظف",
        "موظفين", "حضور وانصراف", "بصمة", "hr",
    ],
    "payroll": [
        "مرتبات", "رواتب", "payroll",
    ],
    "manufacturing": [
        "تصنيع", "مصنع", "مصانع", "اوامر تصنيع",
        "manufacturing",
    ],
    "production": [
        "انتاج", "production",
    ],
    "projects": [
        "مشروع", "مشاريع", "مشروعات", "مستخلصات",
    ],
    "restaurants": [
        "مطعم", "مطاعم", "كافيه", "كافيهات",
        "restaurant", "cafe",
    ],
    "delivery": [
        "توصيل", "دليفري", "ديليفري", "delivery",
    ],
    "tourism": [
        "سياحة", "سياحي", "سياحية",
    ],
    "rentals": [
        "محلات مؤجرة", "محل مؤجر", "ايجار المحلات",
        "محلات الايجار", "محل ايجار", "تاجير",
        "ايجارات", "شغال في الايجار", "نشاط الايجار",
    ],
    "fixed_assets": [
        "اصول ثابتة", "اصل ثابت", "ادارة الاصول",
        "التخلص من الاصل", "fixed assets",
    ],
    "perfumes": [
        "عطور", "عطر", "perfume", "perfumes",
    ],
    "tables": [
        "طاولة", "طاولات", "صالة", "صالات",
        "ترابيزة", "ترابيزات",
    ],
    "ceramics": [
        "سيراميك", "بلاط", "ceramic", "ceramics",
    ],
    "expenses": [
        "مصروف", "مصروفات", "expense", "expenses",
    ],
    "taxes": [
        "ضريبة", "ضرائب", "vat", "tax", "taxes",
    ],
    "printing": [
        "طباعة", "طابعة", "طابعات",
        "printer", "printers", "print",
    ],
    "modules": [
        "موديول", "موديولات", "module", "modules",
    ],

    # Commercial topics
    "pricing": [
        "سعر البرنامج", "سعر النظام", "سعر الموديول",
        "سعر الموديولات", "سعر موديول", "كام سعر",
        "كم سعر", "السعر كام", "سعر select", "سعر عالي",
        "السعر عالي", "اسعار البرنامج", "الاسعار والتكلفة",
        "تكلفة النظام", "تكلفة البرنامج", "تكلفة الموديولات",
        "كام تكلفة", "التكلفة النهائية", "غالي", "ارخص",
        "اغلى", "جنيه", "سعركم", "اسعاركم",
    ],
    "item_pricing": [
        "سعر الصنف", "اسعار الاصناف", "اسعار الصنف",
        "قائمة اسعار", "تغيير السعر", "تغيير سعر",
        "تحديد اسعار", "اسعار مختلفة", "سعر التجزئة",
        "سعر الجملة", "نصف الجملة", "سعر خاص",
        "استعلام عن سعر", "price list", "تغييرات الاسعار",
    ],
    "ownership": [
        "ملكية", "اشتراك", "اشتراك شهري", "ملك العميل",
    ],
    "comparison": [
        "مقارنة", "الفرق بين", "الفرق عن", "نظام اخر",
        "نظام تاني", "برنامج تاني", "برنامج اخر",
        "منافس", "احسن من", "افضل من", "النظام الحالي",
        "البرنامج الحالي", "عندي برنامج", "عندي نظام",
        "برنامج بالفعل",
    ],
    "excel": [
        "excel", "اكسل",
    ],
    "manual_records": [
        "دفتر", "دفاتر", "تسجيل يدوي", "ورقي",
    ],
    "backup": [
        "backup", "باك اب", "نسخ احتياطي", "نسخة احتياطية",
        "افقد البيانات", "فقد البيانات", "ضياع البيانات",
        "البيانات ضاعت",
    ],
    "offline": [
        "offline", "internet", "اوفلاين", "انترنت", "بدون نت",
        "من غير نت", "مفيش نت",
    ],
    "local_cloud": [
        "cloud", "local", "سحابي", "سحابة", "كلاود",
        "لوكال", "تشغيل محلي", "نسخة محلية",
    ],
    "deployment": [
        "deployment", "طريقة التشغيل", "تركيب النظام",
        "سيرفر", "server",
    ],
    "integration": [
        "تكامل", "تكاملات", "integration", "api",
        "ربط مع", "ربط بنظام", "ربط النظام",
        "ربط البرنامج", "اربط البرنامج", "ربط بالموبايل",
        "webhook",
    ],
    "demo": [
        "demo", "trial", "ديمو", "تجربة", "اجرب",
        "نسخة تجريبية",
    ],
    "support": [
        "دعم فني", "support",
    ],
    "maintenance": [
        "صيانة", "maintenance",
    ],
    "training": [
        "تدريب", "training",
    ],
    "migration": [
        "ترحيل", "نقل البيانات", "نقل بيانات",
        "استيراد بيانات", "تنقلوا بياناتي",
        "انقل بياناتي", "انقلها", "migration",
    ],

    # Company services
    "company_services": [
        "خدمات الشركة",
        "خدماتكم",
        "خدمات select code",
        "برامجكم",
        "منتجاتكم",
        "برامج الشركة",
        "تطوير مواقع",
        "مواقع الكترونية",
        "مواقع ويب",
        "تطوير تطبيقات",
        "تطبيقات موبايل",
        "تطبيقات الهاتف",
        "برامج مخصصة",
        "حلول برمجية",
        "تطوير برمجيات",
        "تصميم مواقع",
        "تطوير انظمة",
    ],
    "websites": [
        "موقع الكتروني",
        "مواقع الكترونية",
        "موقع ويب",
        "مواقع ويب",
        "website",
        "websites",
        "web development",
        "تطوير مواقع",
        "تصميم مواقع",
    ],
    "custom_software": [
        "برامج مخصصة",
        "برنامج مخصص",
        "تطوير برامج",
        "تطوير برمجيات",
        "حلول برمجية",
        "software development",
        "custom software",
    ],
    "mobile_apps": [
        "تطبيق موبايل",
        "تطبيقات موبايل",
        "تطبيقات الهاتف",
        "تطبيق للموبايل",
        "تطبيقات الهاتف المحمول",
        "mobile app",
        "mobile apps",
    ],
}


VALID_TOPICS = set(TOPICS)


# ============================================================
# TOPIC ALIAS NORMALIZATION
# ============================================================

_NO_AL_WORDS = {
    "من", "في", "علي", "عن", "مع", "بين",
    "الي", "او", "ما", "هل",
}


def _alias_variants(alias_norm: str) -> Set[str]:
    """Generate conservative Arabic alias variants."""

    variants = {alias_norm}

    if not alias_norm or re.search(r"[a-z]", alias_norm):
        return variants

    words = alias_norm.split()

    if len(words) < 2:
        return variants

    tail = [
        word
        if (
            word in _NO_AL_WORDS
            or word.startswith("ال")
            or len(word) < 3
        )
        else "ال" + word
        for word in words[1:]
    ]

    variants.add(" ".join([words[0], *tail]))

    return variants


def _build_norm_aliases() -> Dict[str, List[str]]:
    """Build normalized topic aliases once at import time."""

    result: Dict[str, List[str]] = {}

    for topic, aliases in TOPICS.items():
        normalized_aliases: Set[str] = set()

        for alias in aliases:
            normalized_aliases.update(
                _alias_variants(normalize(alias))
            )

        normalized_aliases.discard("")

        result[topic] = sorted(
            normalized_aliases,
            key=lambda alias: (-len(alias), alias),
        )

    return result


TOPIC_ALIASES_NORM: Dict[str, List[str]] = _build_norm_aliases()


# ============================================================
# TOPIC DETECTION
# ============================================================

def _find_spans(
    norm_text: str,
    alias: str,
) -> List[Tuple[int, int]]:
    """Find occurrences of an alias in normalized text."""

    if not norm_text or not alias:
        return []

    if re.search(r"[a-z0-9]", alias):
        pattern = (
            rf"(?<![a-z0-9])"
            rf"{re.escape(alias)}"
            rf"(?![a-z0-9])"
        )

        return [
            (match.start(), match.end())
            for match in re.finditer(pattern, norm_text)
        ]

    spans: List[Tuple[int, int]] = []
    start = 0

    while True:
        index = norm_text.find(alias, start)

        if index == -1:
            break

        spans.append((index, index + len(alias)))
        start = index + 1

    return spans


def topic_span_counts(norm_text: str) -> Dict[str, int]:
    """Return mention counts per topic for normalized text."""

    raw: List[Tuple[int, int, str]] = []

    for topic, aliases in TOPIC_ALIASES_NORM.items():
        for alias in aliases:
            for start, end in _find_spans(norm_text, alias):
                raw.append((start, end, topic))

    kept = [
        (start, end, topic)
        for start, end, topic in raw
        if not any(
            other_topic != topic
            and other_start <= start
            and end <= other_end
            and (other_end - other_start) > (end - start)
            for other_start, other_end, other_topic in raw
        )
    ]

    per_topic: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    for start, end, topic in kept:
        per_topic[topic].append((start, end))

    counts: Dict[str, int] = {}

    for topic, spans in per_topic.items():
        spans.sort()

        mentions = 0
        current_end = -1

        for start, end in spans:
            if start >= current_end:
                mentions += 1
                current_end = end
            else:
                current_end = max(current_end, end)

        counts[topic] = mentions

    return counts


def detect_topics(text: Any) -> List[str]:
    """Return detected topics, ordered by mention count."""

    counts = topic_span_counts(normalize(text))

    topic_order = {
        topic: index
        for index, topic in enumerate(TOPICS)
    }

    return sorted(
        counts,
        key=lambda topic: (
            -counts[topic],
            topic_order[topic],
        ),
    )


def validate_topics(
    topics: Iterable[str],
    strict: bool = False,
) -> List[str]:
    """Validate topic names and remove duplicates."""

    valid: List[str] = []
    invalid: List[str] = []
    seen: Set[str] = set()

    for topic in topics:
        if topic not in VALID_TOPICS:
            invalid.append(topic)
            continue

        if topic not in seen:
            valid.append(topic)
            seen.add(topic)

    if strict and invalid:
        raise ValueError(
            f"Unknown topics: {sorted(set(invalid))}. "
            f"Valid topics: {sorted(VALID_TOPICS)}"
        )

    return valid


# ============================================================
# SECTIONS
# ============================================================

_NUM_PREFIX_RE = re.compile(r"^\s*\d+\s*[.\-):]+\s*")
_ORDINAL_PREFIX_RE = re.compile(r"^\s*([^:：]{1,30}?)\s*[:：]\s*")

ORDINAL_WORDS = {
    normalize(word)
    for word in [
        "أولًا", "ثانيًا", "ثالثًا", "رابعًا", "خامسًا",
        "سادسًا", "سابعًا", "ثامنًا", "تاسعًا", "عاشرًا",
        "الحادي عشر", "الثاني عشر", "الثالث عشر",
        "الرابع عشر", "الخامس عشر", "السادس عشر",
        "السابع عشر", "الثامن عشر", "التاسع عشر", "العشرون",
    ]
}


def strip_section_prefix(title: Optional[str]) -> str:
    """Remove a recognized section prefix."""

    title = title or ""
    stripped = _NUM_PREFIX_RE.sub("", title, count=1)

    if stripped != title:
        return stripped.strip()

    match = _ORDINAL_PREFIX_RE.match(title)

    if match and normalize(match.group(1)) in ORDINAL_WORDS:
        return title[match.end():].strip()

    return title.strip()


def clean_section_title(title: Optional[str]) -> str:
    """Return a normalized section title for comparisons."""

    return normalize(strip_section_prefix(title))


def section_titles_from_chunks(
    chunks: Iterable[Any],
) -> List[str]:
    """
    Extract unique, cleaned section titles.

    Supports:
    - Current dictionaries: {"metadata": {"section_path": ...}}
    - Legacy dictionaries: {"section": ...}
    - LangChain Document objects with .metadata

    Chunk topics are not required.
    """

    titles: Set[str] = set()

    for chunk in chunks:
        if isinstance(chunk, dict):
            metadata = chunk.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            section = (
                metadata.get("section_path")
                or metadata.get("section")
                or chunk.get("section")
                or ""
            )
        else:
            metadata = getattr(chunk, "metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            section = (
                metadata.get("section_path")
                or metadata.get("section")
                or ""
            )

        if isinstance(section, (list, tuple)):
            section = " / ".join(
                str(part)
                for part in section
                if part is not None
            )

        cleaned = clean_section_title(str(section))

        if cleaned:
            titles.add(cleaned)

    return sorted(titles)


# ============================================================
# TOKENIZATION
# ============================================================

STOPWORDS = {
    "هل", "اقدر", "يمكن", "ممكن", "عايز", "عاوز", "اريد",
    "انا", "في", "من", "علي", "الي", "عن", "مع", "ده",
    "دي", "دا", "ايه", "اي", "ما", "ماذا", "كيف", "لو",
    "او", "ان", "و", "عندي", "عندنا", "النظام", "البرنامج",
}

_DEFINITE_PREFIXES = (
    "وال", "بال", "كال", "فال", "لل", "ال",
)


def light_stem(token: str) -> str:
    """Remove one common Arabic prefix conservatively."""

    for prefix in _DEFINITE_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]

    return token


def tokenize(text: Any) -> List[str]:
    """
    Prepare text for lexical retrieval with BM25.

    Steps:
    1. Normalize Arabic and English text.
    2. Split into tokens.
    3. Remove stopwords before stemming.
    4. Remove one common Arabic prefix.
    5. Remove stopwords again after stemming.
    6. Discard empty and one-character tokens.
    """

    tokens: List[str] = []

    for token in normalize(text).split():
        if not token or len(token) <= 1:
            continue

        if token in STOPWORDS:
            continue

        stemmed = light_stem(token)

        if not stemmed or len(stemmed) <= 1:
            continue

        if stemmed in STOPWORDS:
            continue

        tokens.append(stemmed)

    return tokens


# ============================================================
# PUBLIC API / SELF-CHECKS
# ============================================================

def get_taxonomy_summary() -> Dict[str, Any]:
    """Return a compact taxonomy summary for debugging."""

    return {
        "company": COMPANY_NAME,
        "products": sorted(PRODUCTS),
        "intents": sorted(INTENTS),
        "knowledge_types": sorted(KNOWLEDGE_TYPES),
        "topics": sorted(VALID_TOPICS),
        "topic_count": len(VALID_TOPICS),
    }


def validate_taxonomy() -> None:
    """Raise an error if taxonomy definitions are inconsistent."""

    if set(INTENT_RULES) != INTENTS:
        raise ValueError(
            "INTENT_RULES and INTENTS do not match. "
            f"Missing rules: {INTENTS - set(INTENT_RULES)}; "
            f"Unknown rules: {set(INTENT_RULES) - INTENTS}"
        )

    if set(INTENT_PRIORITY) - set(INTENT_RULES):
        raise ValueError(
            "INTENT_PRIORITY contains undefined rule groups."
        )

    if set(PRODUCT_EXPLICIT_ALIASES) != PRODUCTS:
        raise ValueError(
            "Every product must have an explicit alias list."
        )

    if COMPANY_NAME in PRODUCTS:
        raise ValueError(
            "The company name must not be included in PRODUCTS."
        )

    if set(TOPIC_ALIASES_NORM) != VALID_TOPICS:
        raise ValueError(
            "Normalized topic aliases do not match VALID_TOPICS."
        )

    if any(
        not aliases
        for aliases in TOPIC_ALIASES_NORM.values()
    ):
        raise ValueError(
            "Every topic must have at least one normalized alias."
        )


if __name__ == "__main__":
    validate_taxonomy()

    test_queries = [
        "اهلا",
        "هل Select POS بيدعم الباركود؟",
        "عايز اعرف معلومات عن الشركة",
        "إيه أهم مميزات برامجكم؟",
        "إيه الخدمات اللي بتقدموها؟",
        "إيه هو Select POS؟",
        "إيه الفرق بين Select POS و Select ERP؟",
        "هل Select Code بتطور مواقع وتطبيقات؟",
        "الجو عامل ايه النهارده؟",
        "طريقة عمل البيتزا",
        "الجو عامل ايه النهارده؟ وهل Select POS بيدعم الباركود؟",
        "سؤال جديد عن ميزة غير معروفة",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        print(f"Normalized: {normalize(query)}")
        print(f"Intent: {detect_intent(query)}")
        print(f"Products: {detect_explicit_products(query)}")
        print(f"Company mentioned: {mentions_company(query)}")
        print(f"Topics: {detect_topics(query)}")
        print(f"Tokens: {tokenize(query)}")

    print("\nTaxonomy validation passed.")
