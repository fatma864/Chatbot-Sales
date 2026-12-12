"""RAG handler for retrieving grounded Select Code knowledge."""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.agent_router.contracts import HandlerResult, RouterRequest
from src.reterival.retrieval_pipeline import get_retrieval_pipeline

logger = logging.getLogger(__name__)

TOP_K = 5

# ------------------------------------------------------------
# Metadata-aware retrieval settings
# ------------------------------------------------------------
# General "what do you offer / who are you" questions are answered
# from company-level chunks, not from detailed product FAQs.
OVERVIEW_DOMAINS = {
    "company_services",
    "company_information",
    "general_information",
}

# Adjust these to match the real metadata values in your index.
COMPANY_SCOPE = "company"
COMPANY_KNOWLEDGE_PREFIX = "company"

OVERVIEW_QUERY_SUFFIX = (
    "خدمات ومنتجات شركة Select Code: Select POS و Select ERP "
    "وتطوير برمجيات حسب الطلب وتطبيقات الموبايل والمواقع الإلكترونية"
)

# How many overview results are placed first when both searches run.
OVERVIEW_PRIORITY_COUNT = 3

# Restrict single-product questions to that product's chunks
# (the pipeline falls back to unfiltered results if nothing matches).
USE_PRODUCT_FILTER = True

MetadataFilter = Callable[[dict[str, Any]], bool]


def _company_filter(metadata: dict[str, Any]) -> bool:
    """Match company-level chunks (profile, services, general info)."""
    if metadata.get("scope") == COMPANY_SCOPE:
        return True

    knowledge_type = str(metadata.get("knowledge_type") or "")
    return knowledge_type.startswith(COMPANY_KNOWLEDGE_PREFIX)


def _product_filter(product: str) -> MetadataFilter:
    """Match chunks about one product, including shared company chunks."""

    def _matches(metadata: dict[str, Any]) -> bool:
        if metadata.get("product") == product:
            return True

        products = metadata.get("products") or []
        if isinstance(products, (list, tuple, set)) and product in products:
            return True

        return False

    return _matches


def _extract_text(item: Any) -> str:
    """Extract readable content from a retrieval result."""

    if isinstance(item, str):
        return item.strip()

    if isinstance(item, dict):
        for key in ("page_content", "content", "text"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        document = item.get("document")
        if document is not None:
            return _extract_text(document)

        return ""

    for attr in ("page_content", "content", "text"):
        value = getattr(item, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def _extract_score(item: Any) -> float | None:
    """Return the most relevant score available on a result."""
    if not isinstance(item, dict):
        return None

    for key in (
        "rerank_score",
        "cross_encoder_score",
        "reranker_score",
        "rrf_score",
        "score",
    ):
        value = item.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    return None


class RAGHandler:
    """Retrieve evidence for a customer knowledge question."""

    def __init__(self, pipeline: Any | None = None) -> None:
        # Dependency injection is useful for testing.
        # Otherwise, reuse the application's singleton pipeline.
        self._pipeline = pipeline

    # ---------------------------------------------------------
    # Query building
    # ---------------------------------------------------------

    @staticmethod
    def _base_query(request: RouterRequest) -> str:
        understanding = request.understanding

        return (
            understanding.rewritten_query
            or understanding.normalized_query
            or request.original_query
            or ""
        ).strip()

    @staticmethod
    def _is_overview_request(request: RouterRequest) -> bool:
        """General company/services question with no specific product."""
        understanding = request.understanding

        return (
            understanding.domain in OVERVIEW_DOMAINS
            and not (understanding.products or [])
        )

    @staticmethod
    def _with_products(query: str, products: list[str]) -> str:
        """Make sure the identified products appear in the search text."""
        missing = [
            product
            for product in products
            if product.lower() not in query.lower()
        ]

        if not missing:
            return query

        return f"{query} ({' و '.join(missing)})"

    # ---------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------

    def _search(
        self,
        pipeline: Any,
        query: str,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[Any]:
        """Run one retrieval and return its results."""

        retrieval = pipeline.retrieve(
            query,
            dense_k=20,
            sparse_k=20,
            candidate_k=20,
            top_k=TOP_K,
            rerank=True,
            metadata_filter=metadata_filter,
        )

        errors = getattr(retrieval, "errors", {}) or {}
        if errors:
            logger.warning("Partial retrieval errors: %s", errors)

        if not retrieval.success:
            raise RuntimeError(f"Retrieval failed: {errors}")

        return list(getattr(retrieval, "results", []) or [])

    @staticmethod
    def _merge_unique(
        groups: list[list[Any]],
        limit: int,
    ) -> list[Any]:
        """Merge result groups in order, dropping duplicate passages."""

        merged: list[Any] = []
        seen: set[str] = set()

        for group in groups:
            for item in group:
                text = _extract_text(item)

                if not text or text in seen:
                    continue

                seen.add(text)
                merged.append(item)

                if len(merged) >= limit:
                    return merged

        return merged

    # ---------------------------------------------------------
    # Public entry point
    # ---------------------------------------------------------

    def handle(self, request: RouterRequest) -> HandlerResult:
        """Retrieve relevant evidence for the current request."""

        query = self._base_query(request)

        if not query:
            return HandlerResult(
                handler_name="rag",
                success=False,
                error_code="EMPTY_RETRIEVAL_QUERY",
            )

        products = list(request.understanding.products or [])

        primary_query = self._with_products(query, products)

        # Single known product -> restrict to that product's chunks.
        primary_filter: MetadataFilter | None = None
        if USE_PRODUCT_FILTER and len(products) == 1:
            primary_filter = _product_filter(products[0])

        is_overview = self._is_overview_request(request)
        # The customer's own text may carry greetings or small talk
        # ("السلام عليكم عامل ايه ..."), which pollutes the search.
        # For overview questions search with the clean overview text only.
        overview_query = OVERVIEW_QUERY_SUFFIX if is_overview else None

        try:
            pipeline = self._pipeline or get_retrieval_pipeline()

            primary_results: list[Any] = []
            overview_results: list[Any] = []
            primary_error: Exception | None = None

            try:
                primary_results = self._search(
                    pipeline,
                    primary_query,
                    primary_filter,
                )
            except Exception as exc:
                primary_error = exc
                logger.exception("Primary retrieval failed.")

            # General company questions: also search company chunks only.
            # Its failure must not break the answer.
            if overview_query:
                try:
                    overview_results = self._search(
                        pipeline,
                        overview_query,
                        _company_filter,
                    )
                except Exception:
                    logger.exception("Overview retrieval failed.")

            if primary_error is not None and not overview_results:
                raise primary_error

        except Exception:
            logger.exception("RAG retrieval raised an exception.")

            return HandlerResult(
                handler_name="rag",
                success=False,
                error_code="RETRIEVAL_EXECUTION_FAILED",
                metadata={"query": query},
            )

        if is_overview and overview_results:
            # General company question: company-level chunks only.
            # Detailed product FAQs would only add noise to the answer.
            results = self._merge_unique([overview_results], limit=TOP_K)
        else:
            results = self._merge_unique(
                [
                    overview_results[:OVERVIEW_PRIORITY_COUNT],
                    primary_results,
                    overview_results[OVERVIEW_PRIORITY_COUNT:],
                ],
                limit=TOP_K,
            )

        evidence = []
        for rank, item in enumerate(results, start=1):
            content = _extract_text(item)
            if not content:
                continue

            item_metadata = (
                item.get("metadata", {}) if isinstance(item, dict) else {}
            )

            evidence.append({
                "rank": rank,
                "content": content,
                "chunk_id": (
                    item.get("chunk_id") if isinstance(item, dict) else None
                ),
                "score": _extract_score(item),
                "section_path": item_metadata.get("section_path"),
                "knowledge_type": item_metadata.get("knowledge_type"),
                "product": item_metadata.get("product"),
            })

        if not evidence:
            return HandlerResult(
                handler_name="rag",
                success=False,
                error_code="NO_RETRIEVAL_EVIDENCE",
                metadata={
                    "query": query,
                    "retrieved_count": len(results),
                    "evidence_count": 0,
                },
            )

        # Intermediate output for the downstream answer-generation stage.
        # Do not treat raw retrieved passages as a polished final answer.
        evidence_text = "\n\n".join(
            f"[Evidence {item['rank']}]\n{item['content']}"
            for item in evidence
        )

        queries_used = [primary_query]
        if overview_query:
            queries_used.append(overview_query)

        return HandlerResult(
            handler_name="rag",
            success=True,
            response_text=evidence_text,
            metadata={
                "query": query,
                "queries_used": queries_used,
                "retrieval_strategy": (
                    "overview_plus_primary" if overview_query else "primary"
                ),
                "product_filter_applied": primary_filter is not None,
                "retrieved_count": len(results),
                "evidence_count": len(evidence),
                "evidence": evidence,
                "output_type": "retrieved_evidence",
            },
        )