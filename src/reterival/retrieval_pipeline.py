"""Unified retrieval pipeline: Dense + BM25 + RRF + CrossEncoder.

The retrieval components are loaded lazily and shared through
get_retrieval_pipeline(), so they are initialized once per process.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.reterival.rrf import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

# CHANGED: a metadata filter receives a chunk's metadata dict
# and returns True when the chunk may be used.
MetadataFilter = Callable[[Dict[str, Any]], bool]


# ============================================================
# 1. Result contract
# ============================================================

@dataclass
class RetrievalResult:
    """Final retrieval results and optional intermediate-stage details."""

    query: str
    results: List[Dict[str, Any]]
    dense_results: List[Dict[str, Any]] = field(default_factory=list)
    sparse_results: List[Dict[str, Any]] = field(default_factory=list)
    rrf_results: List[Dict[str, Any]] = field(default_factory=list)
    reranked_results: List[Dict[str, Any]] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.results)


# ============================================================
# 2. Chunk normalization helpers
# ============================================================

def _chunk_data(chunk: Any) -> tuple[str, Dict[str, Any]]:
    """Extract text and metadata from dict chunks or LangChain Documents."""

    if isinstance(chunk, dict):
        content = (
            chunk.get("index_text")
            or chunk.get("page_content")
            or chunk.get("content")
            or chunk.get("text")
            or ""
        )
        metadata = chunk.get("metadata", {})
    else:
        content = getattr(chunk, "page_content", "") or ""
        metadata = getattr(chunk, "metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    return str(content), dict(metadata)


def _normalize_chunk_result(
    chunk: Dict[str, Any],
    content: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Keep original fields and expose a consistent result format."""

    result = dict(chunk)
    result["content"] = content
    result["metadata"] = dict(metadata)

    # Preserve identifiers at both top level and in metadata.
    for key in ("chunk_uid", "chunk_id"):
        value = result.get(key)

        if value is None or not str(value).strip():
            value = metadata.get(key)

        if value is not None and str(value).strip():
            result[key] = str(value).strip()

    return result


def _apply_metadata_filter(
    results: List[Dict[str, Any]],
    metadata_filter: MetadataFilter,
    limit: int,
    *,
    rank_key: str,
) -> List[Dict[str, Any]]:
    """Keep matching chunks and renumber their ranks from 1."""

    kept: List[Dict[str, Any]] = []

    for item in results:
        metadata = item.get("metadata", {})

        try:
            allowed = bool(metadata_filter(metadata))
        except Exception:
            logger.exception("metadata_filter raised; keeping chunk.")
            allowed = True

        if allowed:
            kept.append(item)

        if len(kept) >= limit:
            break

    for new_rank, item in enumerate(kept, start=1):
        item[rank_key] = new_rank

    return kept


# ============================================================
# 3. Retrieval pipeline
# ============================================================

class RetrievalPipeline:
    """
    Coordinates:
        Dense retrieval -> BM25 -> RRF -> CrossEncoder reranking.

    All models and indexes are injected into the constructor.
    This class does not load models by itself.
    """

    def __init__(
        self,
        chunks: Sequence[Any],
        model: Any,
        index: Any,
        sparse_retriever: Any,
        reranker: Optional[Any] = None,
        *,
        rrf_k: int = 60,
    ) -> None:

        if not chunks:
            raise ValueError("chunks must not be empty.")

        if model is None:
            raise ValueError("An embedding model is required.")

        if index is None:
            raise ValueError("A FAISS index is required.")

        if sparse_retriever is None:
            raise ValueError("A BM25 sparse retriever is required.")

        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        if int(index.ntotal) != len(chunks):
            raise ValueError(
                "FAISS/chunks count mismatch: "
                f"index={index.ntotal}, chunks={len(chunks)}"
            )

        self.chunks = list(chunks)
        self.model = model
        self.index = index
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k

    # --------------------------------------------------------
    # Stage 1: Dense retrieval
    # --------------------------------------------------------

    def _dense_search(
        self,
        query: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:

        if top_k <= 0:
            return []

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError(
                "Expected one query embedding; "
                f"got shape={query_vector.shape}"
            )

        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                "Embedding/index dimension mismatch: "
                f"embedding={query_vector.shape[1]}, "
                f"FAISS={self.index.d}"
            )

        search_k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(
            query_vector,
            search_k,
        )

        results: List[Dict[str, Any]] = []

        for rank, (idx, score) in enumerate(
            zip(indices[0], scores[0]),
            start=1,
        ):
            if idx < 0 or idx >= len(self.chunks):
                continue

            chunk = self.chunks[int(idx)]
            content, metadata = _chunk_data(chunk)

            original = dict(chunk) if isinstance(chunk, dict) else {}

            result = _normalize_chunk_result(
                original,
                content,
                metadata,
            )

            result.update(
                {
                    "rank": rank,
                    "chunk_index": int(idx),
                    "score": float(score),
                    "dense_score": float(score),
                    "retrieval_source": "dense",
                }
            )

            results.append(result)

        return results

    # --------------------------------------------------------
    # Stage 2: Sparse retrieval (BM25)
    # --------------------------------------------------------

    def _sparse_search(
        self,
        query: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:

        if top_k <= 0:
            return []

        raw_results = self.sparse_retriever.search(
            query=query,
            top_k=top_k,
        )

        results: List[Dict[str, Any]] = []

        for rank, raw in enumerate(raw_results, start=1):
            if not isinstance(raw, dict):
                continue

            content, metadata = _chunk_data(raw)

            result = _normalize_chunk_result(
                raw,
                content,
                metadata,
            )

            score = raw.get(
                "_bm25_score",
                raw.get("bm25_score", 0.0),
            )

            result["_bm25_score"] = float(score)
            result["bm25_score"] = float(score)
            result["sparse_rank"] = rank
            result["retrieval_source"] = "sparse"

            results.append(result)

        return results

    # --------------------------------------------------------
    # Stage 3 + 4: RRF and optional reranking
    # --------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        dense_k: int = 20,
        sparse_k: int = 20,
        candidate_k: int = 20,
        top_k: int = 5,
        rerank: bool = True,
        return_details: bool = False,
        raise_on_error: bool = False,
        metadata_filter: Optional[MetadataFilter] = None,
        overfetch: int = 5,
    ) -> RetrievalResult:
        """
        Retrieve relevant chunks with optional diagnostics.

        metadata_filter:
            Optional predicate over a chunk's metadata. The dense and
            sparse stages fetch `overfetch` times more candidates, keep
            only the matching ones, then continue with RRF. If nothing
            matches, retrieval falls back to the unfiltered candidates
            and records errors["metadata_filter"].
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        for name, value in (
            ("dense_k", dense_k),
            ("sparse_k", sparse_k),
            ("candidate_k", candidate_k),
            ("top_k", top_k),
        ):
            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if overfetch < 1:
            raise ValueError("overfetch must be at least 1.")

        query = query.strip()
        errors: Dict[str, str] = {}

        dense_results: List[Dict[str, Any]] = []
        sparse_results: List[Dict[str, Any]] = []
        rrf_results: List[Dict[str, Any]] = []
        reranked_results: List[Dict[str, Any]] = []

        fetch_dense = dense_k * overfetch if metadata_filter else dense_k
        fetch_sparse = sparse_k * overfetch if metadata_filter else sparse_k

        # Stage 1: Dense retrieval.
        try:
            dense_results = self._dense_search(
                query,
                fetch_dense,
            )
        except Exception as exc:
            if raise_on_error:
                raise

            errors["dense"] = f"{type(exc).__name__}: {exc}"

        # Stage 2: Sparse retrieval.
        try:
            sparse_results = self._sparse_search(
                query,
                fetch_sparse,
            )
        except Exception as exc:
            if raise_on_error:
                raise

            errors["sparse"] = f"{type(exc).__name__}: {exc}"

        # Optional metadata filtering (with safe fallback).
        if metadata_filter is not None:
            unfiltered_dense = dense_results
            unfiltered_sparse = sparse_results

            dense_results = _apply_metadata_filter(
                unfiltered_dense,
                metadata_filter,
                dense_k,
                rank_key="rank",
            )
            sparse_results = _apply_metadata_filter(
                unfiltered_sparse,
                metadata_filter,
                sparse_k,
                rank_key="sparse_rank",
            )

            if not dense_results and not sparse_results:
                errors["metadata_filter"] = (
                    "No chunk matched the filter; "
                    "fell back to unfiltered results."
                )
                dense_results = unfiltered_dense[:dense_k]
                sparse_results = unfiltered_sparse[:sparse_k]

        # Stage 3: Reciprocal Rank Fusion.
        if dense_results or sparse_results:
            try:
                fused = reciprocal_rank_fusion(
                    dense_results=dense_results,
                    sparse_results=sparse_results,
                    k=self.rrf_k,
                )

                rrf_results = fused[:candidate_k]

            except Exception as exc:
                if raise_on_error:
                    raise

                errors["rrf"] = f"{type(exc).__name__}: {exc}"

                # Fall back to whichever retrieval source succeeded.
                fallback = dense_results or sparse_results
                rrf_results = fallback[:candidate_k]

        # Stage 4: CrossEncoder reranking.
        if (
            rerank
            and self.reranker is not None
            and rrf_results
        ):
            try:
                reranked_results = self.reranker.rerank(
                    query=query,
                    chunks=rrf_results,
                    top_k=top_k,
                )

                final_results = reranked_results

            except Exception as exc:
                if raise_on_error:
                    raise

                errors["reranker"] = (
                    f"{type(exc).__name__}: {exc}"
                )

                # If reranking fails, return RRF results.
                final_results = rrf_results[:top_k]

        else:
            final_results = rrf_results[:top_k]

        return RetrievalResult(
            query=query,
            results=final_results,
            dense_results=(
                dense_results if return_details else []
            ),
            sparse_results=(
                sparse_results if return_details else []
            ),
            rrf_results=(
                rrf_results if return_details else []
            ),
            reranked_results=(
                reranked_results if return_details else []
            ),
            errors=errors,
        )


# ============================================================
# 4. Shared pipeline singleton
# ============================================================

_PIPELINE_INSTANCE: Optional[RetrievalPipeline] = None
_PIPELINE_LOCK = Lock()


def get_retrieval_pipeline() -> RetrievalPipeline:
    """
    Return one shared pipeline instance per Python process.

    The embedding model, FAISS index, BM25 retriever, and
    CrossEncoder are initialized on the first call only.
    Subsequent calls reuse the same instances.
    """

    global _PIPELINE_INSTANCE

    # Fast path: reuse the existing pipeline.
    if _PIPELINE_INSTANCE is not None:
        return _PIPELINE_INSTANCE

    # Ensure only one thread initializes the pipeline.
    with _PIPELINE_LOCK:
        # Another thread may have initialized it while we waited.
        if _PIPELINE_INSTANCE is not None:
            return _PIPELINE_INSTANCE

        # Lazy imports avoid loading these modules until needed.
        from src.reterival.test_dense import load_dense_components
        from src.reterival.sparse_retriever import BM25Retriever
        from src.reterival.cross_encoder import CrossEncoderReranker

        logger.info("Initializing RetrievalPipeline...")

        # Load embedding model, chunks, embeddings and FAISS index.
        chunks, model, index = load_dense_components()

        # Build BM25 once.
        sparse_retriever = BM25Retriever(chunks)

        # Load CrossEncoder once.
        reranker = CrossEncoderReranker()

        # Construct and cache the shared pipeline.
        _PIPELINE_INSTANCE = RetrievalPipeline(
            chunks=chunks,
            model=model,
            index=index,
            sparse_retriever=sparse_retriever,
            reranker=reranker,
        )

        logger.info("RetrievalPipeline initialized successfully.")

        return _PIPELINE_INSTANCE