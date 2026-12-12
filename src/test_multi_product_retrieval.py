import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "src" / "reterival"))
sys.path.insert(0, str(BASE_DIR / "src" / "ingestion"))

from reterival.search import SearchPipeline
from query_understanding import understand_query


def test_payment_question_detects_both_products_and_topic():
    result = understand_query("هل يوجد طرق دفع مختلفة في النظامين؟")

    assert result["products"] == ["Select POS", "Select ERP"]
    assert result["intent"] == {"name": "comparison", "confidence": 0.95}
    assert "payments" in result["topics"]


def test_single_pos_question_keeps_single_product_intent():
    result = understand_query("هل الـ POS بيشتغل بدون إنترنت؟")

    assert result["products"] == ["Select POS"]
    assert result["intent"]["name"] == "product_capability"


def test_pos_discounts_question_keeps_single_product():
    result = understand_query("هل اقدر اعمل خصومات على Select POS؟")

    assert result["products"] == ["Select POS"]
    assert result["intent"]["name"] != "comparison"
    assert "discounts" in result["topics"]


def test_explicit_pos_erp_question_detects_comparison():
    result = understand_query("ايه الفرق بين Select POS و Select ERP؟")

    assert result["products"] == ["Select POS", "Select ERP"]
    assert result["intent"]["name"] == "comparison"


def test_spaced_product_names_detect_comparison():
    result = understand_query("ايه الفرق بين ال select pos , select erp")

    assert result["products"] == ["Select POS", "Select ERP"]
    assert result["intent"]["name"] == "comparison"


def test_discounts_question_detects_both_products_and_topic():
    result = understand_query("هل النظامين بيدعموا الخصومات؟")

    assert result["products"] == ["Select POS", "Select ERP"]
    assert "discounts" in result["topics"]


class FakeSparseRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k, candidates=None):
        source_chunks = self.chunks if candidates is None else candidates
        return [
            {**chunk, "_bm25_score": 1.0, "_bm25_rank": rank}
            for rank, chunk in enumerate(source_chunks[:top_k], start=1)
        ]


class FakeCrossEncoder:
    def __init__(self):
        self.calls = 0
        self.seen_products = []

    def rerank(self, query, chunks, top_k):
        self.calls += 1
        self.seen_products = [chunk["product"] for chunk in chunks]
        reranked = [
            {**chunk, "cross_encoder_score": 0.9 - index / 10}
            for index, chunk in enumerate(chunks)
        ]
        return reranked[:top_k]


def test_multi_product_retrieval_keeps_evidence_for_each_product():
    chunks = [
        {
            "chunk_uid": "pos-payment",
            "product": "Select POS",
            "content": "النقدي والشيك والفيزا والتحويل البنكي.",
            "topics": ["payments"],
            "knowledge_type": "faq",
            "section": "طرق الدفع",
        },
        {
            "chunk_uid": "erp-payment-disclaimer",
            "product": "Select ERP",
            "content": "تفاصيل طرق الدفع تحتاج إلى تأكيد من فريق المبيعات.",
            "topics": ["payments"],
            "knowledge_type": "faq",
            "section": "طرق الدفع",
        },
        {
            "chunk_uid": "erp-explicit-comparison",
            "product": "Select ERP",
            "content": "Select POS يركز على البيع، بينما Select ERP نظام أشمل.",
            "topics": ["comparison", "payments"],
            "knowledge_type": "faq",
            "section": "الفرق بين POS وERP",
        },
    ]
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline.chunks = chunks
    pipeline.position_by_uid = {
        chunk["chunk_uid"]: index
        for index, chunk in enumerate(chunks)
    }
    pipeline._search_dense = lambda query, top_k, candidates=None: [
        {**chunk, "_dense_score": 0.8, "_dense_rank": index}
        for index, chunk in enumerate(chunks[:top_k], start=1)
    ]
    pipeline.sparse_retriever = FakeSparseRetriever(chunks)
    pipeline.cross_encoder_reranker = FakeCrossEncoder()

    result = pipeline.search(
        "هل يوجد طرق دفع مختلفة في النظامين؟",
        top_k=4,
        candidate_k=2,
    )

    assert result["retrieval_debug"]["multi_product"] is True
    assert result["retrieval_debug"]["merged_candidates"] == 3
    assert result["retrieval_debug"]["products"]["Select POS"]["candidate_count"] == 2
    assert result["retrieval_debug"]["products"]["Select ERP"]["candidate_count"] == 2
    assert set(result["product_evidence"]) == {"Select POS", "Select ERP"}
    assert result["product_evidence"]["Select POS"][0]["product"] == "Select POS"
    shared_erp_chunk = next(
        chunk for chunk in result["product_evidence"]["Select POS"]
        if chunk["chunk_uid"] == "erp-explicit-comparison"
    )
    assert shared_erp_chunk["product"] == "Select ERP"
    assert shared_erp_chunk["evidence_for"] == ["Select POS", "Select ERP"]
    assert result["product_evidence"]["Select ERP"]
    assert all("cross_encoder_score" in chunk for chunk in result["candidates"])
    assert pipeline.cross_encoder_reranker.calls == 1


def test_missing_product_evidence_is_left_empty():
    chunk = {
        "chunk_uid": "pos-only",
        "product": "Select POS",
        "content": "طرق الدفع النقدي والفيزا.",
        "topics": ["payments"],
        "knowledge_type": "faq",
    }
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline.chunks = [chunk]
    pipeline.position_by_uid = {"pos-only": 0}
    pipeline._search_dense = lambda query, top_k: [{**chunk, "_dense_score": 0.8}]
    pipeline.sparse_retriever = FakeSparseRetriever([chunk])
    pipeline.cross_encoder_reranker = FakeCrossEncoder()

    result = pipeline.search(
        "هل يوجد طرق دفع مختلفة في النظامين؟",
        top_k=4,
        candidate_k=4,
    )

    assert result["product_evidence"]["Select POS"]
    assert result["product_evidence"]["Select ERP"] == []
    assert result["retrieval_debug"]["products"]["Select ERP"]["candidate_count"] == 0


def test_single_product_search_uses_product_filtered_hybrid_path():
    chunk = {
        "chunk_uid": "pos-offline",
        "product": "Select POS",
        "content": "يعمل بدون إنترنت.",
    }
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline.chunks = [chunk]
    pipeline.position_by_uid = {"pos-offline": 0}
    pipeline._search_dense = lambda query, top_k, candidates=None: [
        {**chunk, "_dense_score": 0.8, "_dense_rank": 1}
    ]
    pipeline.sparse_retriever = FakeSparseRetriever([chunk])
    pipeline.cross_encoder_reranker = None

    result = pipeline.search(
        "هل الـ POS بيشتغل بدون إنترنت؟",
        top_k=1,
        rerank=False,
    )

    assert result["retrieval_debug"]["multi_product"] is False
    assert result["retrieval_debug"]["product_filter"] == "Select POS"
    assert result["candidates"]
    assert all(candidate["product"] == "Select POS" for candidate in result["candidates"])


def test_explicit_single_product_hybrid_filters_every_candidate_source():
    chunks = [
        {
            "chunk_uid": "pos",
            "product": "Select POS",
            "content": "Select POS يدعم العمل بدون إنترنت.",
            "topics": ["offline"],
            "knowledge_type": "product_knowledge",
        },
        {
            "chunk_uid": "erp",
            "product": "Select ERP",
            "content": "Select ERP يدعم العمل بدون إنترنت.",
            "topics": ["offline"],
            "knowledge_type": "product_knowledge",
        },
    ]

    for product in ("Select POS", "Select ERP"):
        pipeline = SearchPipeline.__new__(SearchPipeline)
        pipeline.chunks = chunks
        pipeline.position_by_uid = {
            chunk["chunk_uid"]: index
            for index, chunk in enumerate(chunks)
        }
        dense_calls = []

        def search_dense(query, top_k, candidates=None):
            dense_calls.append([chunk["product"] for chunk in candidates or []])
            return [
                {**chunk, "_dense_score": 0.9, "_dense_rank": rank}
                for rank, chunk in enumerate(candidates or chunks, start=1)
            ]

        pipeline._search_dense = search_dense
        pipeline.sparse_retriever = FakeSparseRetriever(chunks)
        pipeline.cross_encoder_reranker = FakeCrossEncoder()

        result = pipeline.search(
            f"Does {product} support offline?",
            query_info={
                "products": [product],
                "intent": {"name": "product_capability", "confidence": 1.0},
                "topics": ["offline"],
            },
            top_k=2,
            candidate_k=2,
        )

        assert result["candidates"]
        assert all(chunk["product"] == product for chunk in result["candidates"])
        assert pipeline.cross_encoder_reranker.seen_products
        assert set(pipeline.cross_encoder_reranker.seen_products) == {product}
        assert dense_calls == [[product]]
        assert result["retrieval_debug"]["product_filter"] == product
        assert result["retrieval_debug"]["filtered_candidate_pool_products"] == [
            product
        ]


def test_ambiguous_objection_does_not_assume_a_product():
    chunks = [
        {"chunk_uid": "pos-objection", "product": "Select POS", "content": "السعر"},
        {"chunk_uid": "erp-objection", "product": "Select ERP", "content": "السعر"},
    ]
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline.chunks = chunks
    pipeline.position_by_uid = {
        chunk["chunk_uid"]: index
        for index, chunk in enumerate(chunks)
    }
    pipeline._search_dense = lambda query, top_k, candidates=None: [
        {**chunk, "_dense_score": 0.8, "_dense_rank": rank}
        for rank, chunk in enumerate(chunks, start=1)
    ][:top_k]
    pipeline.sparse_retriever = FakeSparseRetriever(chunks)
    pipeline.cross_encoder_reranker = FakeCrossEncoder()

    result = pipeline.search(
        "النظام غالي",
        query_info={
            "products": [],
            "intent": {"name": "objection", "confidence": 1.0},
            "topics": [],
        },
        top_k=2,
        candidate_k=2,
    )

    assert result["metadata"]["products"] == []
    assert result["retrieval_debug"]["product_filter"] is None
    assert result["retrieval_debug"]["filtered_candidate_pool_products"] == [
        "Select ERP",
        "Select POS",
    ]
    assert {chunk["product"] for chunk in result["candidates"]} == {
        "Select ERP",
        "Select POS",
    }


def test_pos_notebook_comparison_does_not_force_erp_retrieval():
    chunk = {
        "chunk_uid": "pos-notebook",
        "product": "Select POS",
        "content": "POS مقابل الدفتر",
    }
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline.chunks = [chunk]
    pipeline.position_by_uid = {"pos-notebook": 0}
    pipeline._search_dense = lambda query, top_k, candidates=None: [
        {**chunk, "_dense_score": 0.8, "_dense_rank": 1}
    ]
    pipeline.sparse_retriever = FakeSparseRetriever([chunk])
    pipeline.cross_encoder_reranker = None

    result = pipeline.search(
        "ايه الفرق بين Select POS والدفتر؟",
        top_k=1,
        rerank=False,
    )

    assert result["metadata"]["products"] == ["Select POS"]
    assert result["metadata"]["intent"]["name"] == "comparison"
    assert result["retrieval_debug"]["multi_product"] is False
    assert all(candidate["product"] == "Select POS" for candidate in result["candidates"])


def test_two_products_without_comparison_intent_use_normal_path():
    chunk = {"chunk_uid": "normal", "product": "Select POS", "content": "result"}
    pipeline = SearchPipeline.__new__(SearchPipeline)
    pipeline._search_hybrid = lambda query, query_info, top_k: [chunk]
    pipeline.cross_encoder_reranker = None

    result = pipeline.search(
        "a query",
        query_info={
            "products": ["Select POS", "Select ERP"],
            "intent": {"name": "general_information", "confidence": 0.4},
        },
        rerank=False,
    )

    assert result["retrieval_debug"]["multi_product"] is False
    assert result["candidates"] == [chunk]


def test_pos_and_notebook_comparison_does_not_infer_erp():
    result = understand_query("ايه الفرق بين Select POS والدفتر؟")

    assert result["products"] == ["Select POS"]
    assert result["intent"]["name"] == "comparison"


def test_comparison_chunk_must_mention_requested_products():
    unrelated = {
        "product": "Select POS",
        "topics": ["comparison"],
        "content": "ما الفرق بين Select POS والدفتر؟",
    }
    relevant = {
        "product": "Select ERP",
        "topics": ["comparison"],
        "content": "ما الفرق بين Select POS وSelect ERP؟",
    }

    assert not SearchPipeline._matches_comparison_targets(
        unrelated,
        ["Select POS", "Select ERP"],
    )
    assert SearchPipeline._matches_comparison_targets(
        relevant,
        ["Select POS", "Select ERP"],
    )


def test_balanced_selection_respects_per_product_quota():
    candidates = [
        {
            "chunk_uid": f"erp-{rank}",
            "product": "Select ERP",
            "cross_encoder_score": 1.0 - rank / 20,
        }
        for rank in range(10)
    ] + [
        {
            "chunk_uid": f"pos-{rank}",
            "product": "Select POS",
            "cross_encoder_score": 0.5 - rank / 20,
        }
        for rank in range(10)
    ]

    selected = SearchPipeline._select_balanced_candidates(
        candidates,
        ["Select POS", "Select ERP"],
        top_k=6,
    )

    assert len(selected) == 6
    assert sum(chunk["product"] == "Select POS" for chunk in selected) == 3
    assert sum(chunk["product"] == "Select ERP" for chunk in selected) == 3