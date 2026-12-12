"""Regression tests for RAG Retrieval Pipeline improvements.

Covers:
1. "Select Code" queries retrieving company profile chunks (avoiding 0 candidate filter bug).
2. "Internet?" query detecting offline topic and retrieving Select POS offline evidence.
3. Comparison query between Select POS and Select ERP returning ground truth chunks.
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "src" / "reterival"))
sys.path.insert(0, str(BASE_DIR / "src" / "ingestion"))

from search import SearchPipeline
from query_understanding import understand_query


@pytest.fixture(scope="module")
def search_pipeline() -> SearchPipeline:
    return SearchPipeline(load_reranker=False)


def test_select_code_company_info_retrieves_company_chunks(search_pipeline: SearchPipeline):
    query = "إيه معلومات شركة Select Code وسنة تأسيسها ومقراتها وفروعها؟"
    qu = understand_query(query)
    assert "Select Code" in qu["products"]

    res = search_pipeline.search(query, top_k=5, strategy="hybrid", rerank=False)
    candidates = res["candidates"]
    assert len(candidates) > 0, "Select Code company query should not return 0 candidates!"

    top_uids = [c.get("chunk_uid") for c in candidates]
    # Ground truth target chunk for company info
    assert "b094be86ee27706f" in top_uids
    top_chunk = candidates[0]
    assert top_chunk.get("knowledge_type") == "company_profile"
    assert "2018" in top_chunk.get("content", "")


def test_select_code_custom_dev_retrieves_company_chunks(search_pipeline: SearchPipeline):
    query = "هل شركة Select Code بتقدم خدمات برمجة خاصة وتطبيقات موبايل مخصصة بجانب البرامج الجاهزة؟"
    res = search_pipeline.search(query, top_k=5, strategy="hybrid", rerank=False)
    candidates = res["candidates"]
    assert len(candidates) > 0

    top_uids = [c.get("chunk_uid") for c in candidates]
    # Expected target chunks
    assert "dd1b9e613c852e4d" in top_uids or "61e4fb1ea95a0106" in top_uids
    company_chunks = [c for c in candidates if c.get("knowledge_type") == "company_profile"]
    assert len(company_chunks) >= 1


def test_internet_query_retrieves_pos_offline_capability(search_pipeline: SearchPipeline):
    query = "Internet?"
    qu = understand_query(query)
    assert "offline" in qu["topics"], "'internet' should detect 'offline' topic in taxonomy!"

    res = search_pipeline.search(query, top_k=5, strategy="hybrid", rerank=False)
    candidates = res["candidates"]
    assert len(candidates) > 0

    top_uids = [c.get("chunk_uid") for c in candidates]
    # Select POS offline chunks
    assert "6c6aabf2a2d0d662" in top_uids or "ad3e75373a2233a5" in top_uids
    # Rank 1 must be an offline-capable chunk, not an irrelevant FAQ chunk
    rank_1 = candidates[0]
    assert rank_1.get("chunk_uid") in ("6c6aabf2a2d0d662", "ad3e75373a2233a5")


def test_pos_vs_erp_comparison_retrieves_both_products(search_pipeline: SearchPipeline):
    query = "ايه الفرق بين Select POS و Select ERP؟"
    qu = understand_query(query)
    assert set(qu["products"]) == {"Select POS", "Select ERP"}
    assert qu["intent"]["name"] == "comparison"

    res = search_pipeline.search(query, top_k=5, strategy="hybrid", rerank=False)
    candidates = res["candidates"]
    top_uids = [c.get("chunk_uid") for c in candidates]

    # Ground truth comparison chunks
    assert "cb55494b01df1b97" in top_uids
    assert "d2c084f5357be138" in top_uids or "7fe114e238ac8e5d" in top_uids
