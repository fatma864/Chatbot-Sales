
"""
rrf.py
======

Hybrid Retrieval using Reciprocal Rank Fusion (RRF).

Pipeline:
    Query
      -> Dense Retrieval
      -> Sparse Retrieval (BM25)
      -> Reciprocal Rank Fusion
      -> Final Hybrid Top-K

Responsibilities:
- Run Dense and Sparse retrieval.
- Merge rankings using RRF.
- Deduplicate chunks using stable chunk identifiers.
- Preserve original Dense and BM25 scores separately.
- Return RRF scores and source ranks for debugging.
- Optionally display every retrieval stage.
- Optionally return Dense, Sparse, and Hybrid results separately.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


# ============================================================
# RRF Configuration
# ============================================================

RRF_K = 60

DEFAULT_DENSE_K = 20
DEFAULT_SPARSE_K = 20
DEFAULT_FINAL_K = 20


# ============================================================
# Chunk Helpers
# ============================================================

def _get_metadata(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return metadata safely."""
    metadata = result.get("metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def _get_chunk_id(result: Dict[str, Any]) -> Optional[str]:
    """
    Return a stable chunk identifier.

    Prefer chunk_uid when available because it identifies the
    original chunk independently of its position in a list.
    Fall back to chunk_id when necessary.
    """
    metadata = _get_metadata(result)

    candidates = (
        metadata.get("chunk_uid"),
        result.get("chunk_uid"),
        metadata.get("chunk_id"),
        result.get("chunk_id"),
    )

    for value in candidates:
        if value is not None and str(value).strip():
            return str(value).strip()

    return None


def _get_content(result: Dict[str, Any]) -> str:
    """Extract text from supported retrieval result formats."""
    for field in ("content", "page_content", "index_text", "text"):
        value = result.get(field)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def _prepare_result(
    result: Dict[str, Any],
    chunk_id: str,
) -> Dict[str, Any]:
    """Copy and normalize a retrieval result without losing its fields."""
    prepared = dict(result)
    metadata = dict(_get_metadata(result))

    metadata.setdefault("chunk_uid", chunk_id)
    metadata.setdefault("chunk_id", chunk_id)

    prepared["metadata"] = metadata
    prepared["chunk_id"] = chunk_id

    content = _get_content(result)

    if content and not _get_content(prepared):
        prepared["content"] = content

    return prepared


def _get_bm25_score(result: Dict[str, Any]) -> Optional[float]:
    """Read the original BM25 score, if available."""
    value = result.get("_bm25_score", result.get("bm25_score"))

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _get_dense_score(result: Dict[str, Any]) -> Optional[float]:
    """Read the original Dense score, if available."""
    value = result.get("score", result.get("dense_score"))

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ============================================================
# Display Retrieval Results
# ============================================================

def display_retrieval_results(
    title: str,
    results: Sequence[Dict[str, Any]],
    max_chars: int = 400,
) -> None:
    """Print one retrieval stage with the appropriate score."""

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    if not results:
        print("No results found.")
        return

    for position, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            continue

        metadata = _get_metadata(result)
        chunk_id = _get_chunk_id(result) or "UNKNOWN"
        content = _get_content(result).replace("\n", " ").strip()

        print(f"\nPosition: {position}")
        print(f"Chunk ID: {chunk_id}")

        # Show each score under its actual meaning.
        dense_score = _get_dense_score(result)
        bm25_score = _get_bm25_score(result)

        if dense_score is not None:
            print(f"Dense score: {dense_score:.8f}")

        if bm25_score is not None:
            print(f"BM25 score: {bm25_score:.8f}")

        if "rrf_score" in result:
            print(f"RRF rank: {result.get('rrf_rank', position)}")
            print(f"RRF score: {float(result['rrf_score']):.8f}")
            print(f"Dense rank: {result.get('dense_rank')}")
            print(f"Sparse rank: {result.get('sparse_rank')}")

        print(f"Metadata: {metadata}")
        print(f"Content: {content[:max_chars] or '(No text available)'}")


# ============================================================
# Reciprocal Rank Fusion
# ============================================================

def reciprocal_rank_fusion(
    dense_results: Sequence[Dict[str, Any]],
    sparse_results: Sequence[Dict[str, Any]],
    k: int = RRF_K,
) -> List[Dict[str, Any]]:
    """
    Merge Dense and Sparse rankings using Reciprocal Rank Fusion.

    RRF(document) = sum(1 / (k + rank))

    Ranks start at 1.

    Original Dense and BM25 scores are preserved separately.
    They are NOT added to the RRF score.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("RRF k must be a positive integer.")

    if dense_results is None or sparse_results is None:
        raise ValueError("Dense and Sparse results must not be None.")

    rrf_scores: Dict[str, float] = {}
    documents: Dict[str, Dict[str, Any]] = {}

    dense_ranks: Dict[str, int] = {}
    sparse_ranks: Dict[str, int] = {}

    # --------------------------------------------------------
    # 1. Process Dense results
    # --------------------------------------------------------

    for rank, result in enumerate(dense_results, start=1):
        if not isinstance(result, dict):
            continue

        chunk_id = _get_chunk_id(result)

        if chunk_id is None:
            continue

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0.0)
            + 1.0 / (k + rank)
        )

        dense_ranks.setdefault(chunk_id, rank)

        if chunk_id not in documents:
            documents[chunk_id] = _prepare_result(result, chunk_id)

        else:
            existing = documents[chunk_id]

            for key, value in _get_metadata(result).items():
                existing["metadata"].setdefault(key, value)

            if not _get_content(existing):
                content = _get_content(result)
                if content:
                    existing["content"] = content

        # Preserve Dense's original score explicitly.
        dense_score = _get_dense_score(result)

        if dense_score is not None:
            documents[chunk_id].setdefault("_dense_score", dense_score)

    # --------------------------------------------------------
    # 2. Process Sparse / BM25 results
    # --------------------------------------------------------

    for rank, result in enumerate(sparse_results, start=1):
        if not isinstance(result, dict):
            continue

        chunk_id = _get_chunk_id(result)

        if chunk_id is None:
            continue

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0.0)
            + 1.0 / (k + rank)
        )

        sparse_ranks.setdefault(chunk_id, rank)

        if chunk_id not in documents:
            documents[chunk_id] = _prepare_result(result, chunk_id)

        else:
            existing = documents[chunk_id]

            for key, value in _get_metadata(result).items():
                existing["metadata"].setdefault(key, value)

            if not _get_content(existing):
                content = _get_content(result)
                if content:
                    existing["content"] = content

        # Preserve BM25's original score explicitly.
        bm25_score = _get_bm25_score(result)

        if bm25_score is not None:
            documents[chunk_id]["_bm25_score"] = bm25_score

    # --------------------------------------------------------
    # 3. Sort by the actual RRF score
    # --------------------------------------------------------

    ranked_chunk_ids = sorted(
        rrf_scores.keys(),
        key=lambda chunk_id: (
            -rrf_scores[chunk_id],
            chunk_id,
        ),
    )

    # --------------------------------------------------------
    # 4. Build the unified results
    # --------------------------------------------------------

    fused_results: List[Dict[str, Any]] = []

    for rank, chunk_id in enumerate(ranked_chunk_ids, start=1):
        result = dict(documents[chunk_id])
        result["metadata"] = dict(result.get("metadata", {}))

        result["chunk_id"] = chunk_id
        result["rrf_score"] = float(rrf_scores[chunk_id])
        result["rrf_rank"] = rank
        result["dense_rank"] = dense_ranks.get(chunk_id)
        result["sparse_rank"] = sparse_ranks.get(chunk_id)

        fused_results.append(result)

    return fused_results


# ============================================================
# Hybrid Search
# ============================================================

def hybrid_search(
    query: str,
    chunks: Sequence[Dict[str, Any]],
    model: Any,
    index: Any,
    sparse_retriever: Any,
    dense_k: int = DEFAULT_DENSE_K,
    sparse_k: int = DEFAULT_SPARSE_K,
    final_k: int = DEFAULT_FINAL_K,
    rrf_k: int = RRF_K,
    dense_search_fn: Any = None,
    verbose: bool = False,
    return_details: bool = False,
) -> Any:
    """
    Run Dense + Sparse + RRF.

    Default return:
        List of final Hybrid results.

    If return_details=True:
        {
            "dense_results": [...],
            "sparse_results": [...],
            "hybrid_results": [...]
        }

    If verbose=True:
        Print all three retrieval stages.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    for name, value in (
        ("dense_k", dense_k),
        ("sparse_k", sparse_k),
        ("final_k", final_k),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")

    if sparse_retriever is None:
        raise ValueError("sparse_retriever must be initialized.")

    # --------------------------------------------------------
    # 1. Resolve Dense search function
    # --------------------------------------------------------

    if dense_search_fn is None:
        try:
            from src.reterival.test_dense import dense_search
        except ImportError as error:
            raise ImportError(
                "Could not import dense_search from "
                "src.reterival.test_dense. Pass dense_search_fn "
                "explicitly if your Dense function is elsewhere."
            ) from error

        dense_search_fn = dense_search

    # --------------------------------------------------------
    # 2. Dense Retrieval
    # --------------------------------------------------------

    dense_results = dense_search_fn(
        query=query,
        chunks=chunks,
        model=model,
        index=index,
        top_k=dense_k,
    )

    if dense_results is None:
        dense_results = []

    if not isinstance(dense_results, (list, tuple)):
        raise TypeError("Dense search must return a list or tuple of results.")

    # --------------------------------------------------------
    # 3. Sparse Retrieval
    # --------------------------------------------------------

    sparse_results = sparse_retriever.search(
        query=query,
        top_k=sparse_k,
    )

    if sparse_results is None:
        sparse_results = []

    if not isinstance(sparse_results, (list, tuple)):
        raise TypeError("Sparse search must return a list or tuple of results.")

    # --------------------------------------------------------
    # 4. Reciprocal Rank Fusion
    # --------------------------------------------------------

    all_hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=rrf_k,
    )

    # Keep only the requested final top-K.
    hybrid_results = all_hybrid_results[:final_k]

    # --------------------------------------------------------
    # 5. Optional diagnostic output
    # --------------------------------------------------------

    if verbose:
        display_retrieval_results(
            "1) DENSE RESULTS",
            dense_results,
        )

        display_retrieval_results(
            "2) SPARSE / BM25 RESULTS",
            sparse_results,
        )

        display_retrieval_results(
            "3) FINAL HYBRID RESULTS (RRF)",
            hybrid_results,
        )

    # --------------------------------------------------------
    # 6. Return results
    # --------------------------------------------------------

    if return_details:
        return {
            "dense_results": list(dense_results),
            "sparse_results": list(sparse_results),
            "hybrid_results": hybrid_results,
        }

    return hybrid_results


# ============================================================
# Display Hybrid Results
# ============================================================

def display_hybrid_results(
    results: Sequence[Dict[str, Any]],
    max_chars: int = 700,
) -> None:
    """Display final RRF results with the correct RRF scores."""

    display_retrieval_results(
        title="HYBRID RESULTS (RRF)",
        results=results,
        max_chars=max_chars,
    )

