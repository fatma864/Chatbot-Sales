
"""Metadata filtering for Select Code sales RAG."""

from __future__ import annotations

import re
from typing import Any


PRODUCT_ERP = "Select ERP"
PRODUCT_POS = "Select POS"


def _get_metadata(chunk: Any) -> dict:
    """Support JSON dictionaries and LangChain Document objects."""
    if isinstance(chunk, dict):
        metadata = chunk.get("metadata", {})
    else:
        metadata = getattr(chunk, "metadata", {})

    return metadata if isinstance(metadata, dict) else {}


def _normalize(text: str) -> str:
    """Normalize text before matching product names."""
    text = (text or "").lower().strip()
    text = re.sub(r"[إأآ]", "ا", text)
    text = re.sub(r"[ى]", "ي", text)
    text = re.sub(r"\s+", " ", text)
    return text


def detect_products(query: str) -> set[str]:
    """Detect explicitly mentioned products in the query."""
    q = _normalize(query)
    products = set()

    if re.search(r"\bselect\s*erp\b|\berp\b", q):
        products.add(PRODUCT_ERP)

    if re.search(r"\bselect\s*pos\b|\bpos\b", q):
        products.add(PRODUCT_POS)

    return products


def is_comparison_query(query: str, products: set[str]) -> bool:
    """Detect explicit comparison questions."""
    q = _normalize(query)

    comparison_terms = (
        "الفرق",
        "قارن",
        "مقارنه",
        "انهي افضل",
        "ايهما افضل",
        "اختار انهي",
        "انهي نظام",
        "difference",
        "compare",
        "comparison",
        "versus",
        " vs ",
    )

    has_comparison_term = any(term in q for term in comparison_terms)

    return len(products) >= 2 or (
        has_comparison_term and len(products) >= 1
    )


def _chunk_products(metadata: dict) -> set[str]:
    """Extract products from both product and products metadata fields."""
    products = set()

    product = metadata.get("product")
    if isinstance(product, str) and product.strip():
        products.add(product.strip())

    listed_products = metadata.get("products", [])

    if isinstance(listed_products, str):
        listed_products = [listed_products]

    if isinstance(listed_products, (list, tuple, set)):
        products.update(
            item.strip()
            for item in listed_products
            if isinstance(item, str) and item.strip()
        )

    return products


def _is_company_or_general(metadata: dict) -> bool:
    """Identify company-wide or general knowledge chunks."""
    scope = str(metadata.get("scope") or "").lower()
    knowledge_type = str(
        metadata.get("knowledge_type") or ""
    ).lower()

    return (
        scope in {"company", "general", "global"}
        or knowledge_type in {"company_profile", "general"}
    )


def filter_chunk_indices(
    query: str,
    chunks: list[Any],
) -> dict:
    """
    Return eligible chunk indices without changing their original order.

    Comparison chunks are checked using both `products` and `scope`,
    because their `product` field may be None.
    """
    detected_products = detect_products(query)
    comparison_query = is_comparison_query(query, detected_products)

    # No explicit product: keep all chunks to avoid incorrect filtering.
    if not detected_products:
        return {
            "query_products": [],
            "is_comparison": comparison_query,
            "filtered": False,
            "indices": list(range(len(chunks))),
            "reason": "No explicit product detected; using all chunks.",
        }

    eligible = []

    for index, chunk in enumerate(chunks):
        metadata = _get_metadata(chunk)
        chunk_products = _chunk_products(metadata)

        scope = str(metadata.get("scope") or "").lower()
        knowledge_type = str(
            metadata.get("knowledge_type") or ""
        ).lower()

        # Preserve general company information.
        if _is_company_or_general(metadata):
            eligible.append(index)
            continue

        # Comparison chunks may have product=None.
        is_comparison_chunk = (
            scope == "comparison"
            or knowledge_type in {
                "product_comparison",
                "comparison",
            }
        )

        if is_comparison_chunk:
            if chunk_products.intersection(detected_products):
                eligible.append(index)
            continue

        # Keep product-specific chunks matching the detected product.
        if chunk_products.intersection(detected_products):
            eligible.append(index)

    # Fallback: never block retrieval because of missing metadata.
    if not eligible:
        return {
            "query_products": sorted(detected_products),
            "is_comparison": comparison_query,
            "filtered": False,
            "indices": list(range(len(chunks))),
            "reason": "No metadata matches; falling back to all chunks.",
        }

    return {
        "query_products": sorted(detected_products),
        "is_comparison": comparison_query,
        "filtered": True,
        "indices": eligible,
        "reason": (
            "Filtered by product metadata while preserving "
            "relevant comparison chunks."
        ),
    }
