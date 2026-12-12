# Select Code Sales Chatbot

مساعد مبيعات ذكي باللهجة المصرية لشركة **Select Code**، مصمم للإجابة عن استفسارات العملاء حول منتجات وخدمات الشركة (**Select POS**، **Select ERP**، وتطوير البرمجيات حسب الطلب)، وتأهيل العملاء المحتملين (Lead Qualification)، والتعامل مع الاعتراضات (Objections) بالاعتماد على قاعدة معرفة موثقة عبر نظام **Hybrid RAG** وموجّه وكلاء مبني باستخدام **LangGraph**.

---

## نظرة عامة على دورة العمل (System Cycle)

يمر كل طلب من العميل بدورة متكاملة تبدأ من واجهة **Streamlit** وتنتهي بردّ منسق باللهجة المصرية مع تحديث حالة المحادثة وملف العميل المحتمل (Lead Profile) في قاعدة البيانات:

```mermaid
flowchart TD
    U["العميل (Streamlit UI)"] --> CM["ConversationManager\nتحميل السياق والتاريخ من SQLite"]
    CM --> P["SalesAgentPipeline.handle()"]
    P --> QU["1. Query Understanding\n(Rules + LLM + Context Resolution)"]

    QU -->|needs_clarification = true| CL["رد توضيحي مباشر للعميل"]
    QU -->|واضح| AR["2. AgentRouter (LangGraph)\nroute_node + policies.py"]

    AR -->|single| EH["execute_handler"]
    AR -->|compound| EC["execute_compound\n(تقسيم وتوجيه كل SubQuery)"]

    EH --> H1["RAGHandler\n(Hybrid Retrieval)"]
    EH --> H2["LeadQualificationHandler\n(ترشيح المنتج وتأهيل العميل)"]
    EH --> H3["ObjectionHandler\n(الرد على الاعتراضات)"]
    EH --> H4["ConversationHandler\n(الترحيب والدردشة العامة)"]
    EH --> H5["Handoff / Clarification / Out of Scope"]

    H1 & H2 & H3 & H4 & H5 & EC --> RO["3. ResponseOrchestrator\n& AnswerGenerator"]
    CL --> SAVE
    RO --> SAVE["4. حفظ الرسائل وتحديث LeadProfile\nفي SQLite (conversations.db)"]
    SAVE --> U
```

---

## تفاصيل المراحل والمكونات

### 1. تجهيز البيانات والفهرسة (Offline Ingestion & Indexing)
تُبنى قاعدة المعرفة مسبقًا من ملفات Markdown الموجودة في `Data/raw/` (`Company`، `ERP`، `POS`):
- **معالجة المستندات وإثراء البيانات الوصفية** (`src/ingestion/document_processor.py`، `metadata_enricher.py`): قراءة ملفات `.md` وتوليد معرفات ثابتة وإضافة metadata مثل المنتج والنطاق، وحفظها في `Data/processed/documents_enriched.json`.
- **التقطيع والتصنيف الموضوعي** (`src/ingestion/chunker.py`، `build_chunks.py`، `taxonomy.py`، `topic_classifier.py`، `add_topics_to_chunks.py`): تقسيم المستندات إلى chunks متماسكة مع تصنيف الموضوعات، وإنتاج `Data/processed/chunks.json`.
- **بناء المتجهات وفهرس البحث** (`src/reterival/build_embeddings.py`، `build_faiss.py`): توليد التضمينات باستخدام نموذج `BAAI/bge-m3` وحفظ `Data/processed/embeddings.npy` و `embeddings_meta.json` وبناء فهرس `Data/processed/faiss.index`.

---

### 2. إدارة المحادثة والذاكرة (`src/conversation/`)
- **`ConversationManager`** (`src/conversation/manager.py`): يدير دورة حياة المحادثة، ويسترجع آخر الرسائل (`history_limit`) وسياق المنتجات والـ `lead_qualification` لتمريرها إلى الـ Pipeline، ثم يحفظ رسالة العميل ورد المساعد وتحديثات الـ Lead بعد كل دورة.
- **قاعدة البيانات** (`src/conversation/storge.py`، `models.py`): تخزين دائم باستخدام **SQLite** في `src/conversation/data/conversations.db` للجداول الخاصة بـ `Customer` و `Conversation` و `Message` و `LeadProfile`.

---

### 3. فهم الاستعلام (`src/query_understanding/`)
يعمل `understand_query()` في `src/query_understanding/orchestrator.py` على تحليل رسالة العميل مع سياق المحادثة وإخراج كائن منظم `UnderstandingResult`:
- **تحليل هجين (Rules + LLM)**: يبدأ بقواعد سريعة (`src/query_understanding/rules.py`) لاكتشاف المنتجات والأنماط الواضحة، ويستكمل التحليل الدلالي عبر الـ LLM.
- **استخراج الحقول الدلالية**: تحديد `intent`، `secondary_intents`، `domain`، `products` (`Select POS`، `Select ERP`، `Select Code`)، `topics`، بالإضافة إلى احتياج العميل (`business_type`، `business_goal`، `problem_type`، `required_capabilities`).
- **حل المتابعات (Follow-up Resolution)**: إعادة صياغة الأسئلة المعتمدة على السياق (`rewritten_query`) لكي تصل واضحة لمرحلة الاسترجاع.
- **التفكيك وطلب التوضيح**: تحديد ما إذا كان السؤال مركبًا (`query_type="compound"`) وتفكيكه إلى `SubQuery` مستقلة، أو تفعيل `needs_clarification` مع سؤال توضيحي إذا كانت الرسالة غامضة.

---

### 4. التوجيه وتنفيذ الوكلاء (`src/agent_router/`)
الموجّه مبني باستخدام **LangGraph** (`src/agent_router/graph.py` و `router.py`) ويعتمد على سياسات واضحة في `src/agent_router/policies.py`:
- **ترتيب أولويات التوجيه (`_route_for_intent`)**:
  1. `handoff` (طلب التحويل لموظف بشري)
  2. `out_of_scope` (طلبات خارج نطاق البوت)
  3. `lead_qualification` (طلب ترشيح، نية شراء، تأهيل، أو طلب ديمو)
  4. `clarification` (رسائل تحتاج توضيحًا)
  5. `objection` (اعتراضات العملاء)
  6. `rag` (استفسارات معرفية تحتاج استرجاعًا من قاعدة المعرفة)
  7. `conversation` (التحيات والدردشة العامة)
- **استكمال تأهيل العميل النشط**: إذا كان هناك مسار `lead_qualification` مفتوح (`status == "in_progress"`) وأرسل العميل إجابة قصيرة لسؤال التأهيل، يقوم الموجّه باستكمال التدفق تلقائيًا ما لم تكن الرسالة تنتمي لمسار ذي أولوية أعلى (مثل `rag` أو `objection` أو `handoff`).
- **معالجة الطلبات المركبة (`execute_compound`)**: تقسيم الرسالة المركبة إلى `SubQuery` وتوجيه وتنفيذ كل جزء عبر الـ Handler المناسب له ثم دمج النتائج.
- **الـ Handlers المسجّلة** (`src/agent_router/bootstrap.py`):
  - **`RAGHandler`** (`handlers/rag.py`): استرجاع أدلة موثقة مع تصفية ذكية حسب المنتج أو نظرة عامة على الشركة (`company_services` / `company_information`).
  - **`LeadQualificationHandler`** (`handlers/lead_qualification.py`): مستشار مبيعات يربط احتياج العميل بالأدلة المسترجعة، ويرشح `Select POS` أو `Select ERP` بعد التحقق من الأدلة دون خلط المميزات، ويطرح سؤال تأهيل واحد مفيد عند الحاجة، ويحدث بيانات الـ `LeadProfile`.
  - **`ObjectionHandler`** (`handlers/objection.py`): التعامل مع اعتراضات العميل (مثل اعتراض السعر أو الثقة أو المقارنة) بردود مركزة ومبنية على حقائق الشركة.
  - **`ConversationHandler`** (`handlers/conversation.py`): إدارة الترحيب والمحادثة الطبيعية باللهجة المصرية.

---

### 5. الاسترجاع الهجين (`src/reterival/`)
يدير `RetrievalPipeline` (`src/reterival/retrieval_pipeline.py`) عملية البحث متعددة المراحل:
1. **Metadata Filtering** (`metadata_filter.py`): تصفية الـ chunks حسب المنتج أو النطاق عند الحاجة (مع fallback تلقائي في حال عدم وجود نتائج).
2. **Dense Retrieval** (`search.py`): بحث دلالي عبر **FAISS** وتضمينات `BAAI/bge-m3`.
3. **Sparse Retrieval** (`sparse_retriever.py`): بحث نصي باستخدام **BM25 (`BM25Okapi`)** مع الـ tokenizer الخاص بالمشروع.
4. **Reciprocal Rank Fusion (RRF)** (`rrf.py`): دمج نتائج البحث الدلالي والنصي في قائمة موحدة.
5. **Cross-Encoder Reranking** (`cross_encoder.py`): إعادة ترتيب أفضل النتائج باستخدام نموذج `BAAI/bge-reranker-v2-m3` للوصول لأدق مقاطع المعرفة (`top_k`).

---

### 6. توليد الإجابة النهائية (`src/answer_generation/`)
يتولى `ResponseOrchestrator` (`orchestrator.py`) و `AnswerGenerator` (`generator.py`) المرحلة الأخيرة داخل `SalesAgentPipeline`:
- إذا أعاد الـ Handler أدلة مسترجعة (`output_type == "retrieved_evidence"`، مثل `RAGHandler`)، يتم توليد صياغة طبيعية دقيقة باللهجة المصرية مقيّدة بالأدلة المسترجعة فقط.
- في حالة الطلبات المركبة (`compound_orchestrator`)، يتم دمج ردود وإجابات الأجزاء الفرعية في رد واحد مترابط للعميل.
- إذا كان الـ Handler قد أعاد نصًا جاهزًا للعميل (مثل `ConversationHandler` أو `LeadQualificationHandler` أو `ObjectionHandler`)، يتم تمريره بأمان دون إعادة توليده بلا داعٍ.

---

### 7. نماذج اللغة المستخدمة (`src/config.py` و `src/llm/llm_factory.py`)
يستخدم المشروع مزودي نماذج عبر متغيرات البيئة في `src/.env`:
- **OpenRouter (`OPENROUTER_API_KEY`)**: يُستخدم عبر `create_llm()` (الافتراضي `openai/gpt-4o-mini`) في مكونات الفهم وتوليد الإجابات.
- **Groq (`GROQ_API_KEY`)**: يُستخدم عبر `create_conversation_llm()` (الافتراضي `openai/gpt-oss-20b`) في `ConversationHandler` و `ObjectionHandler` و `LeadQualificationHandler`.

---

## هيكل المشروع (Project Structure)

```text
├── Data/
│   ├── raw/                     # ملفات المعرفة الأصلية (Company, ERP, POS)
│   └── processed/               # chunks.json, embeddings.npy, faiss.index, تقارير المواضيع
├── src/
│   ├── .env                     # مفاتيح API وإعدادات النماذج (OPENROUTER_API_KEY, GROQ_API_KEY)
│   ├── config.py                # المسارات وإعدادات OpenRouter و Groq
│   ├── ingestion/               # تحميل المستندات، التقطيع، إثراء Metadata، تصنيف المواضيع
│   ├── reterival/               # Dense (FAISS) + Sparse (BM25) + RRF + Cross-Encoder
│   ├── query_understanding/     # فهم النوايا، القواعد، تفكيك الاستعلام، حل المتابعات
│   ├── agent_router/            # LangGraph Router, Policies, Pipeline, Handlers
│   ├── answer_generation/       # AnswerGenerator و ResponseOrchestrator
│   ├── conversation/            # ConversationManager, Models, SQLite Storage
│   ├── evalution/               # eval_chunking.py و golden_seed.json لتقييم الاسترجاع
│   └── llm/                     # llm_factory.py
├── tests/                       # اختبارات وحدة وتكامل (مثل test_query_understanding.py)
├── streamlit_app.py             # واجهة الدردشة العربية (RTL) مع عرض حالة الـ Lead وبيانات التصحيح
└── conftest.py                  # إعدادات pytest
```

---

## التشغيل والاستخدام

### 1. إعداد البيئة
تأكد من وجود ملف `src/.env` يحتوي على المفاتيح المطلوبة:
```env
OPENROUTER_API_KEY=your_openrouter_api_key
LLM_MODEL=openai/gpt-4o-mini
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

### 2. تشغيل واجهة الشات بوت (Streamlit)
```bash
python -m streamlit run streamlit_app.py
```

### 3. إعادة بناء قاعدة المعرفة والفهرس (عند تعديل ملفات `Data/raw/`)
```bash
python -m src.ingestion.build_chunks
python -m src.reterival.build_embeddings
python -m src.reterival.build_faiss
```

### 4. تشغيل التقييم والاختبارات
- تقييم استراتيجيات الاسترجاع مقابل `golden_seed.json`:
  ```bash
  python -m src.evalution.eval_chunking
  ```
- تشغيل اختبارات `pytest`:
  ```bash
  pytest
  ```
