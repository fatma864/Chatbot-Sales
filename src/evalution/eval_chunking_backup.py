"""
eval_chunking.py
================

Evaluation script for the RAG retrieval pipeline.

Current evaluation:

    1. Metadata Filter Only
    2. BM25 Only
    3. Dense Only
    4. Metadata → BM25
    5. Dense + BM25 + Metadata (RRF + Cross-Encoder)

Metrics:

    - Recall@1
    - Recall@4
    - Recall@3
    - Recall@5
    - Recall@10
    - MRR
    - Average First Hit Rank
    - Misses

Golden Seed:
    src/ingestion/golden_seed.json

Default Chunks:
    Data/processed/chunks_topic_mapped.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from search import (
    CHUNKS_FILE as DEFAULT_CHUNKS_PATH,
    EMBEDDINGS_FILE as DEFAULT_EMBEDDINGS_PATH,
    EMBEDDINGS_META_FILE as DEFAULT_EMBEDDINGS_META_PATH,
    FAISS_INDEX_FILE as DEFAULT_FAISS_INDEX_PATH,
    SearchPipeline,
)


# ============================================================
# PATHS
# ============================================================

DEFAULT_GOLDEN_PATH = (
    Path(__file__).resolve().parent
    / "golden_seed.json"
)


# ============================================================
# IMPORTS
# ============================================================

# ============================================================
# LOAD GOLDEN
# ============================================================

def load_golden(
    path: Path,
) -> List[Dict[str, Any]]:
    """
    Load Golden Seed evaluation questions.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Golden Seed file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Expected Golden Seed JSON to contain a list."
        )

    return data


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(
    value: Any,
) -> str:
    """
    Normalize text for evaluation matching.

    This is ONLY for evaluation.

    It does not modify the production
    taxonomy or retrieval pipeline.
    """

    if value is None:
        return ""

    text = str(value)

    return " ".join(
        text.lower().split()
    )


# ============================================================
# HIT CHECK
# ============================================================

def is_hit(
    chunk: Dict[str, Any],
    golden_item: Dict[str, Any],
) -> bool:
    """
    Determine whether a retrieved chunk is a valid hit.

    A chunk is considered a hit when:

        1. It contains the required answer evidence
           from must_contain.

        AND

        2. If Golden Seed specifies a product,
           the chunk belongs to that product.

    Important:

    The product from Golden Seed is evaluation ground truth.

    It is NOT injected into query understanding
    or metadata filtering.
    """

    # --------------------------------------------------------
    # Product ground truth
    # --------------------------------------------------------

    expected_product = golden_item.get(
        "product"
    )

    if expected_product:

        chunk_product = normalize_text(
            chunk.get(
                "product",
                ""
            )
        )

        expected_product_normalized = normalize_text(
            expected_product
        )

        if (
            chunk_product
            != expected_product_normalized
        ):
            return False

    # --------------------------------------------------------
    # Answer evidence
    # --------------------------------------------------------

    must_contain = golden_item.get(
        "must_contain",
        []
    )

    if not must_contain:
        return True

    # --------------------------------------------------------
    # Search across useful chunk fields.
    #
    # Content is the main evidence field.
    # index_text is included because it may contain
    # section/subsection context.
    # --------------------------------------------------------

    content = normalize_text(
        chunk.get(
            "content",
            ""
        )
    )

    index_text = normalize_text(
        chunk.get(
            "index_text",
            ""
        )
    )

    combined_text = (
        content
        + " "
        + index_text
    )

    # --------------------------------------------------------
    # Every required phrase must exist.
    # --------------------------------------------------------

    for phrase in must_contain:

        phrase_normalized = normalize_text(
            phrase
        )

        if (
            phrase_normalized
            not in combined_text
        ):
            return False

    return True


# ============================================================
# FIND FIRST HIT
# ============================================================

def find_first_hit_rank(
    results: Sequence[
        Dict[str, Any]
    ],
    golden_item: Dict[str, Any],
) -> Optional[int]:
    """
    Return the rank of the first valid hit.

    Example:

        rank 1 → return 1
        rank 2 → return 2
        no hit → return None
    """

    for rank, chunk in enumerate(
        results,
        start=1,
    ):

        if is_hit(
            chunk,
            golden_item,
        ):
            return rank

    return None


# ============================================================
# EVALUATE RETRIEVER
# ============================================================

def evaluate_results(
    results_by_query: Sequence[
        Dict[str, Any]
    ],
    golden: Sequence[
        Dict[str, Any]
    ],
    show_ranks: bool = False,
    show_results: bool = False,
    strategy_name: str = "RETRIEVAL",
) -> Dict[str, Any]:
    """
    Calculate retrieval metrics from precomputed results.
    """

    first_hit_ranks: List[int] = []

    hits_at_1 = 0
    hits_at_4 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    hits_at_10 = 0

    misses: List[str] = []

    if show_results:
        print()
        print("=" * 90)
        print(f"RETRIEVED RESULTS — {strategy_name}")
        print("=" * 90)

    # --------------------------------------------------------
    # Evaluate every Golden question
    # --------------------------------------------------------

    for item, entry in zip(
        golden,
        results_by_query,
    ):

        results = entry["results"]

        hit_rank = find_first_hit_rank(
            results=results,
            golden_item=item,
        )

        if show_results:
            item_id = item.get("id", "unknown")
            hit_text = f"rank {hit_rank}" if hit_rank is not None else "MISS"
            print(f"\n[{item_id}] {item['question']} | first correct result: {hit_text}")

            display_results = list(enumerate(results[:4], start=1))
            if hit_rank is not None and hit_rank > 4:
                display_results.append((hit_rank, results[hit_rank - 1]))

            for rank, chunk in display_results:
                status = "CORRECT" if is_hit(chunk, item) else "WRONG"
                chunk_id = chunk.get("chunk_uid", chunk.get("chunk_id", "unknown"))
                scores = []
                for key in (
                    "_rrf_score",
                    "cross_encoder_score",
                    "_dense_score",
                    "_bm25_score",
                    "metadata_score",
                ):
                    if key in chunk:
                        scores.append(f"{key}={float(chunk[key]):.4f}")

                content = str(chunk.get("content") or chunk.get("index_text") or "")
                content = " ".join(content.split())
                score_text = " | " + ", ".join(scores) if scores else ""
                print(f"  {rank}. {status} | chunk={chunk_id}{score_text}")
                print(f"     {content[:350]}")

            if not display_results:
                print("  No results returned.")

        if show_ranks:

            item_id = item.get(
                "id",
                "unknown",
            )

            if hit_rank is None:

                print(
                    f"{item_id:<32} "
                    f"MISS"
                )

            else:

                print(
                    f"{item_id:<32} "
                    f"rank={hit_rank}"
                )

        # ----------------------------------------------------
        # Miss
        # ----------------------------------------------------

        if hit_rank is None:

            misses.append(
                item.get(
                    "id",
                    "unknown",
                )
            )

            continue

        # ----------------------------------------------------
        # Store first hit
        # ----------------------------------------------------

        first_hit_ranks.append(
            hit_rank
        )

        # ----------------------------------------------------
        # Recall@K
        # ----------------------------------------------------

        if hit_rank <= 1:
            hits_at_1 += 1

        if hit_rank <= 4:
            hits_at_4 += 1

        if hit_rank <= 3:
            hits_at_3 += 1

        if hit_rank <= 5:
            hits_at_5 += 1

        if hit_rank <= 10:
            hits_at_10 += 1

    # --------------------------------------------------------
    # Number of evaluation questions
    # --------------------------------------------------------

    n = len(golden)

    if n == 0:

        return {
            "n": 0,
            "recall@1": 0.0,
            "recall@4": 0.0,
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "avg_first_hit_rank": 0.0,
            "misses": [],
        }

    # --------------------------------------------------------
    # Recall
    # --------------------------------------------------------

    recall_at_1 = (
        hits_at_1 / n
    )

    recall_at_4 = (
        hits_at_4 / n
    )

    recall_at_3 = (
        hits_at_3 / n
    )

    recall_at_5 = (
        hits_at_5 / n
    )

    recall_at_10 = (
        hits_at_10 / n
    )

    # --------------------------------------------------------
    # MRR
    #
    # For each query:
    #
    #   rank 1 → 1.0
    #   rank 2 → 0.5
    #   rank 3 → 0.333
    #
    # Miss → 0
    # --------------------------------------------------------

    reciprocal_sum = 0.0

    for rank in first_hit_ranks:

        reciprocal_sum += (
            1.0 / rank
        )

    mrr = (
        reciprocal_sum / n
    )

    # --------------------------------------------------------
    # Average first hit rank
    #
    # Only successful queries are included.
    # --------------------------------------------------------

    if first_hit_ranks:

        avg_first_hit_rank = (
            sum(first_hit_ranks)
            / len(first_hit_ranks)
        )

    else:

        avg_first_hit_rank = 0.0

    return {
        "n": n,
        "recall@1": recall_at_1,
        "recall@4": recall_at_4,
        "recall@3": recall_at_3,
        "recall@5": recall_at_5,
        "recall@10": recall_at_10,
        "mrr": mrr,
        "avg_first_hit_rank": avg_first_hit_rank,
        "misses": misses,
    }


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(
    name: str,
    metrics: Dict[str, Any],
) -> None:
    """
    Pretty-print evaluation metrics.
    """

    print()
    print("=" * 90)
    print(name)
    print("=" * 90)

    print(
        f"n                  = "
        f"{metrics['n']}"
    )

    print(
        f"recall@1           = "
        f"{metrics['recall@1']:.4f}"
    )

    print(
        f"recall@4           = "
        f"{metrics['recall@4']:.4f}"
    )

    print(
        f"recall@3           = "
        f"{metrics['recall@3']:.4f}"
    )

    print(
        f"recall@5           = "
        f"{metrics['recall@5']:.4f}"
    )

    print(
        f"recall@10          = "
        f"{metrics['recall@10']:.4f}"
    )

    print(
        f"mrr                = "
        f"{metrics['mrr']:.4f}"
    )

    print(
        f"avg_first_hit_rank = "
        f"{metrics['avg_first_hit_rank']:.4f}"
    )

    print(
        f"misses             = "
        f"{metrics['misses']}"
    )


# ============================================================
# BM25 ONLY
# ============================================================

def evaluate_bm25_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[
        Dict[str, Any]
    ],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate pure BM25 retrieval.

    Pipeline:

        Query
          ↓
        BM25
          ↓
        Top-K
    """

    results_by_query = []

    for item in golden:

        query = item["question"]

        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="sparse",
        )["candidates"]

        results_by_query.append(
            {
                "id": item.get(
                    "id"
                ),
                "query": query,
                "results": results,
            }
        )

    # --------------------------------------------------------
    # Print ranks
    # --------------------------------------------------------

    if show_ranks:

        print()
        print("=" * 90)
        print(
            "BM25 ONLY — FIRST HIT RANKS"
        )
        print("=" * 90)

    metrics = evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="BM25 ONLY",
    )

    return metrics


# ============================================================
# METADATA ONLY
# ============================================================

def evaluate_metadata_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[
        Dict[str, Any]
    ],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate metadata ranking without BM25 scoring."""

    results_by_query = []

    for item in golden:

        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="metadata",
        )["candidates"]

        results_by_query.append(
            {
                "id": item.get("id"),
                "query": query,
                "results": results,
            }
        )

    if show_ranks:
        print()
        print("=" * 90)
        print("METADATA ONLY — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="METADATA ONLY",
    )


# ============================================================
# DENSE SEARCH
# ============================================================

def evaluate_dense_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate dense FAISS retrieval without metadata or BM25 reranking."""

    results_by_query = []
    for item in golden:
        query = item["question"]
        results_by_query.append(
            {
                "id": item.get("id"),
                "query": query,
                "results": search_pipeline.search(
                    query=query,
                    top_k=top_k,
                    strategy="dense",
                )["candidates"],
            }
        )

    if show_ranks:
        print()
        print("=" * 90)
        print("DENSE ONLY — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="DENSE ONLY",
    )


def evaluate_dense_sparse_metadata(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    candidate_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate RRF fusion followed by Cross-Encoder reranking."""

    results_by_query = []

    for item in golden:
        query = item["question"]
        results_by_query.append(
            {
                "id": item.get("id"),
                "query": query,
                "results": search_pipeline.search(
                    query=query,
                    top_k=top_k,
                    strategy="hybrid",
                    candidate_k=candidate_k,
                )["candidates"],
            }
        )

    if show_ranks:
        print()
        print("=" * 90)
        print("HYBRID + CROSS-ENCODER — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="HYBRID + CROSS-ENCODER",
    )


# ============================================================
# METADATA → BM25
# ============================================================

def evaluate_metadata_bm25(
    search_pipeline: SearchPipeline,
    golden: Sequence[
        Dict[str, Any]
    ],
    top_k: int = 10,
    metadata_candidates: int = 100,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate:

        Query
          ↓
        Query Understanding
          ↓
        Metadata
          ↓
        BM25
          ↓
        Top-K
    """

    results_by_query = []

    for item in golden:

        query = item["question"]

        results = search_pipeline.search(
            query=query,
            strategy="metadata_bm25",
            metadata_candidates=metadata_candidates,
            top_k=top_k,
        )["candidates"]

        results_by_query.append(
            {
                "id": item.get(
                    "id"
                ),
                "query": query,
                "results": results,
            }
        )

    # --------------------------------------------------------
    # Print ranks
    # --------------------------------------------------------

    if show_ranks:

        print()
        print("=" * 90)
        print(
            "METADATA → BM25 — FIRST HIT RANKS"
        )
        print("=" * 90)

    metrics = evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="METADATA → BM25",
    )

    return metrics


# ============================================================
# COMPARE
# ============================================================

def print_comparison(
    metadata_only_metrics: Dict[str, Any],
    bm25_metrics: Dict[str, Any],
    dense_metrics: Dict[str, Any],
    metadata_bm25_metrics: Dict[str, Any],
    dense_sparse_metadata_metrics: Dict[str, Any],
) -> None:
    print()
    print("=" * 90)
    print("RETRIEVAL STRATEGY COMPARISON")
    print("=" * 90)

    print()
    strategies = [
        ("Metadata only", metadata_only_metrics),
        ("BM25 only", bm25_metrics),
        ("Dense only", dense_metrics),
        ("Metadata + BM25", metadata_bm25_metrics),
        ("Hybrid + Cross-Encoder", dense_sparse_metadata_metrics),
    ]

    print(f"{'Metric':<14}" + "".join(f"{name:>24}" for name, _ in strategies))
    print("-" * (14 + 24 * len(strategies)))

    metrics = [
        ("Recall@1", "recall@1"),
        ("Recall@4", "recall@4"),
        ("MRR", "mrr"),
    ]

    for label, key in metrics:
        values = "".join(f"{strategy[key]:>24.4f}" for _, strategy in strategies)
        print(f"{label:<14}{values}")
    print("-" * (14 + 24 * len(strategies)))


# ============================================================
# STRUCTURAL REPORT
# ============================================================

def structural_report(
    chunks: Sequence[
        Dict[str, Any]
    ],
) -> None:
    """
    Basic structural diagnostics for the chunk dataset.
    """

    print()
    print("=" * 90)
    print(
        "STRUCTURAL REPORT"
    )
    print("=" * 90)

    print(
        f"chunks: {len(chunks)}"
    )

    # --------------------------------------------------------
    # Knowledge type counts
    # --------------------------------------------------------

    knowledge_type_counts: Dict[
        str,
        int,
    ] = {}

    for chunk in chunks:

        knowledge_type = str(
            chunk.get(
                "knowledge_type",
                "",
            )
        )

        knowledge_type_counts[
            knowledge_type
        ] = (
            knowledge_type_counts.get(
                knowledge_type,
                0,
            )
            + 1
        )

    print()
    print(
        "knowledge type:"
    )

    for key in sorted(
        knowledge_type_counts
    ):

        print(
            f"  {key}: "
            f"{knowledge_type_counts[key]}"
        )

    # --------------------------------------------------------
    # Token counts
    # --------------------------------------------------------

    token_counts: List[int] = []

    for chunk in chunks:

        tokens = chunk.get(
            "tokens"
        )

        if isinstance(
            tokens,
            list,
        ):

            token_counts.append(
                len(tokens)
            )

        else:

            index_text = str(
                chunk.get(
                    "index_text",
                    "",
                )
            )

            token_counts.append(
                len(
                    index_text.split()
                )
            )

    if token_counts:

        sorted_counts = sorted(
            token_counts
        )

        n = len(
            sorted_counts
        )

        median = sorted_counts[
            n // 2
        ]

        p90_index = min(
            n - 1,
            int(
                0.90 * n
            ),
        )

        p90 = sorted_counts[
            p90_index
        ]

        print()
        print(
            "tokens:"
        )

        print(
            f"  min    {min(sorted_counts)}"
        )

        print(
            f"  median {median}"
        )

        print(
            f"  p90    {p90}"
        )

        print(
            f"  max    {max(sorted_counts)}"
        )

    # --------------------------------------------------------
    # Empty content
    # --------------------------------------------------------

    empty_content = 0

    for chunk in chunks:

        content = str(
            chunk.get(
                "content",
                "",
            )
        ).strip()

        if not content:
            empty_content += 1

    print()
    print(
        f"empty content: "
        f"{empty_content}"
    )


# ============================================================
# ARGUMENT PARSER
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """
    Build CLI argument parser.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Compare metadata, BM25, dense FAISS, and fused retrieval."
        )
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help=(
            "Path to processed chunks JSON. "
            "Default: "
            f"{DEFAULT_CHUNKS_PATH}"
        ),
    )

    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help=(
            "Path to Golden Seed JSON. "
            "Default: "
            f"{DEFAULT_GOLDEN_PATH}"
        ),
    )

    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_EMBEDDINGS_PATH,
        help="Path to aligned dense embeddings.",
    )

    parser.add_argument(
        "--embeddings-meta",
        type=Path,
        default=DEFAULT_EMBEDDINGS_META_PATH,
        help="Path to embeddings metadata used for alignment verification.",
    )

    parser.add_argument(
        "--faiss-index",
        type=Path,
        default=DEFAULT_FAISS_INDEX_PATH,
        help="Path to the FAISS index.",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Embedding model override; defaults to embeddings metadata.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help=(
            "Number of retrieval results "
            "used for evaluation. Default: 10"
        ),
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
        help="Hybrid candidates to rerank before returning top-k. Default: 10",
    )

    parser.add_argument(
        "--metadata-candidates",
        type=int,
        default=100,
        help=(
            "Number of candidates passed from "
            "Metadata to BM25. Default: 100"
        ),
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help=(
            "Show structural report."
        ),
    )

    parser.add_argument(
        "--show-ranks",
        action="store_true",
        help=(
            "Show first-hit rank for every "
            "Golden Seed question."
        ),
    )

    parser.add_argument(
        "--show-results",
        action="store_true",
        help="Print the top 4 retrieved chunks per query, marked CORRECT or WRONG.",
    )

    return parser


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = build_parser()

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate top-k
    # --------------------------------------------------------

    if args.top_k <= 0:

        parser.error(
            "--top-k must be greater than 0."
        )

    if args.candidate_k <= 0:
        parser.error("--candidate-k must be greater than 0.")

    # --------------------------------------------------------
    # Validate metadata candidates
    # --------------------------------------------------------

    if args.metadata_candidates <= 0:

        parser.error(
            "--metadata-candidates "
            "must be greater than 0."
        )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print(
        "RAG RETRIEVAL EVALUATION"
    )
    print("=" * 90)

    print()
    print(
        f"Chunks: "
        f"{args.chunks}"
    )

    print(
        f"Golden: "
        f"{args.golden}"
    )

    print(
        f"FAISS index: "
        f"{args.faiss_index}"
    )

    print(
        f"Top-K: "
        f"{args.top_k}"
    )

    print(
        f"Hybrid candidates: "
        f"{args.candidate_k}"
    )

    print(
        f"Metadata candidates: "
        f"{args.metadata_candidates}"
    )

    print()
    print("Initializing shared SearchPipeline...")
    search_pipeline = SearchPipeline(
        chunks_path=args.chunks,
        embeddings_path=args.embeddings,
        embeddings_meta_path=args.embeddings_meta,
        faiss_index_path=args.faiss_index,
        model_name=args.model,
    )
    chunks = search_pipeline.chunks
    print(f"Loaded chunks: {len(chunks)}")
    print(f"BM25 index size: {len(search_pipeline.sparse_retriever)}")
    print(f"Dense index size: {search_pipeline.faiss_index.ntotal}")

    # --------------------------------------------------------
    # Load Golden Seed
    # --------------------------------------------------------

    golden = load_golden(
        args.golden
    )

    print(
        f"Loaded golden questions: "
        f"{len(golden)}"
    )

    # --------------------------------------------------------
    # Structural report
    # --------------------------------------------------------

    if args.show:

        structural_report(
            chunks
        )

    # ========================================================
    # 1. METADATA ONLY
    # ========================================================

    metadata_only_metrics = evaluate_metadata_only(
        search_pipeline=search_pipeline,
        golden=golden,
        top_k=args.top_k,
        show_ranks=args.show_ranks,
        show_results=args.show_results,
    )

    print_metrics(
        "METADATA ONLY",
        metadata_only_metrics,
    )

    # ========================================================
    # 2. BM25 ONLY
    # ========================================================

    bm25_metrics = evaluate_bm25_only(
        search_pipeline=search_pipeline,
        golden=golden,
        top_k=args.top_k,
        show_ranks=args.show_ranks,
        show_results=args.show_results,
    )

    print_metrics(
        "BM25 ONLY",
        bm25_metrics,
    )

    # ========================================================
    # 3. DENSE ONLY
    # ========================================================

    dense_metrics = evaluate_dense_only(
        search_pipeline=search_pipeline,
        golden=golden,
        top_k=args.top_k,
        show_ranks=args.show_ranks,
        show_results=args.show_results,
    )

    print_metrics(
        "DENSE ONLY",
        dense_metrics,
    )

    # ========================================================
    # 3. METADATA → BM25
    # ========================================================

    metadata_metrics = evaluate_metadata_bm25(
        search_pipeline=search_pipeline,
        golden=golden,
        top_k=args.top_k,
        metadata_candidates=args.metadata_candidates,
        show_ranks=args.show_ranks,
        show_results=args.show_results,
    )

    print_metrics(
        "METADATA → BM25",
        metadata_metrics,
    )

    # ========================================================
    # 4. DENSE + SPARSE + METADATA
    # ========================================================

    dense_sparse_metadata_metrics = evaluate_dense_sparse_metadata(
        search_pipeline=search_pipeline,
        golden=golden,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        show_ranks=args.show_ranks,
        show_results=args.show_results,
    )

    print_metrics(
        "DENSE + BM25 + METADATA + CROSS-ENCODER",
        dense_sparse_metadata_metrics,
    )

    # ========================================================
    # 5. COMPARISON
    # ========================================================

    print_comparison(
        metadata_only_metrics=metadata_only_metrics,
        bm25_metrics=bm25_metrics,
        dense_metrics=dense_metrics,
        metadata_bm25_metrics=metadata_metrics,
        dense_sparse_metadata_metrics=dense_sparse_metadata_metrics,
    )

    # ========================================================
    # FINAL INTERPRETATION
    # ========================================================

    print()
    print("=" * 90)
    print(
        "EVALUATION COMPLETE"
    )
    print("=" * 90)

    print()
    print(
        "Interpretation:"
    )

    strategies = [
        ("Metadata only", metadata_only_metrics),
        ("BM25 only", bm25_metrics),
        ("Dense only", dense_metrics),
        ("Metadata + BM25", metadata_metrics),
        ("Hybrid + Cross-Encoder", dense_sparse_metadata_metrics),
    ]

    best_recall = max(strategies, key=lambda item: item[1]["recall@1"])
    best_mrr = max(strategies, key=lambda item: item[1]["mrr"])

    print(f"Best Recall@1: {best_recall[0]} ({best_recall[1]['recall@1']:.4f})")
    print(f"Best MRR: {best_mrr[0]} ({best_mrr[1]['mrr']:.4f})")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()