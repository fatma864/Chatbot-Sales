"""
eval_chunking.py
================

Comprehensive, scientifically sound evaluation script for the RAG retrieval pipeline.
Select Code Sales Chatbot Retrieval Evaluation.

Evaluates the following strategies:
    1. Metadata Only
    2. BM25 Only
    3. Dense / FAISS Only
    4. Metadata -> BM25
    5. Hybrid (Dense + BM25 + Metadata + RRF) without Cross-Encoder
    6. Hybrid + Cross-Encoder Reranking

Key Features:
    - Ground Truth: Strictly based on relevant_chunk_uids from golden_seed.json.
    - True Recall@K: Proportion of relevant chunks retrieved relative to all ground truth chunks.
    - Hit Rate@K: Proportion of queries where at least one relevant chunk is retrieved within top-K.
    - MRR: Mean Reciprocal Rank of the first relevant chunk across answerable queries.
    - Unanswerable Queries: Separated cleanly from answerable metrics; reports abstention status.
    - Strict Data Integrity: Validates chunk counts, embeddings, and FAISS index alignment.
    - Exporting: Saves evaluation results to JSON, CSV, and Markdown reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

# Ensure local imports work cleanly
CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
for import_dir in (
    str(CURRENT_DIR),
    str(SRC_DIR),
    str(PROJECT_ROOT),
    str(SRC_DIR / "reterival"),
    str(SRC_DIR / "ingestion"),
):
    if import_dir not in sys.path:
        sys.path.insert(0, import_dir)

try:
    import reterival.search as search_module
    from reterival.search import (
        CHUNKS_FILE as DEFAULT_CHUNKS_PATH,
        EMBEDDINGS_FILE as DEFAULT_EMBEDDINGS_PATH,
        EMBEDDINGS_META_FILE as DEFAULT_EMBEDDINGS_META_PATH,
        FAISS_INDEX_FILE as DEFAULT_FAISS_INDEX_PATH,
        SearchPipeline,
    )
except ImportError:
    import search as search_module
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

DEFAULT_GOLDEN_PATH = CURRENT_DIR / "golden_seed.json"
DEFAULT_OUTPUT_JSON = CURRENT_DIR / "eval_results.json"
DEFAULT_OUTPUT_CSV = CURRENT_DIR / "eval_comparison.csv"
DEFAULT_OUTPUT_MD = CURRENT_DIR / "eval_report.md"


# ============================================================
# EXCEPTIONS
# ============================================================

class EvaluationIntegrityError(ValueError):
    """Raised when evaluation data, chunks, or alignment checks fail."""
    pass


# ============================================================
# LOAD & VALIDATE GOLDEN DATASET
# ============================================================

def load_golden(path: Path | str) -> List[Dict[str, Any]]:
    """Load Golden Seed evaluation questions."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Golden Seed file not found:\n{path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected Golden Seed JSON to contain a list of questions.")

    return data


def validate_golden_dataset(
    golden: Sequence[Dict[str, Any]],
    corpus_chunks: Sequence[Dict[str, Any]],
    search_pipeline: Optional[SearchPipeline] = None,
) -> None:
    """
    Perform rigorous integrity checks:
      1. Check for duplicate question IDs.
      2. Check that relevant_chunk_uids exist in the corpus chunks.
      3. Ensure answerable questions have non-empty relevant_chunk_uids.
      4. Ensure unanswerable questions have empty relevant_chunk_uids.
      5. Verify FAISS index size matches chunks count.
    """
    if not golden:
        raise EvaluationIntegrityError("Golden dataset is empty.")

    corpus_uids = {
        chunk.get("chunk_uid")
        for chunk in corpus_chunks
        if chunk.get("chunk_uid")
    }

    seen_ids = set()
    errors: List[str] = []

    for idx, item in enumerate(golden, start=1):
        qid = item.get("id")
        if not qid:
            errors.append(f"Question at index {idx} has missing or empty 'id'.")
            continue

        if qid in seen_ids:
            errors.append(f"Duplicate question ID found: '{qid}'.")
        seen_ids.add(qid)

        is_answerable = item.get("answerable", True)
        relevant_uids = item.get("relevant_chunk_uids", [])

        if not isinstance(relevant_uids, list):
            errors.append(f"Question '{qid}': 'relevant_chunk_uids' must be a list.")
            continue

        if is_answerable:
            if len(relevant_uids) == 0:
                errors.append(f"Question '{qid}' is marked answerable but has empty relevant_chunk_uids.")
        else:
            if len(relevant_uids) > 0:
                errors.append(
                    f"Question '{qid}' is marked unanswerable but specifies relevant_chunk_uids: {relevant_uids}."
                )

        for uid in relevant_uids:
            if uid not in corpus_uids:
                errors.append(
                    f"Question '{qid}' references chunk_uid '{uid}' which does not exist in the corpus."
                )

    if search_pipeline is not None:
        if len(corpus_chunks) != search_pipeline.faiss_index.ntotal:
            errors.append(
                f"Mismatch: Chunks count ({len(corpus_chunks)}) != "
                f"FAISS index count ({search_pipeline.faiss_index.ntotal})."
            )

    if errors:
        error_msg = f"Golden dataset validation failed with {len(errors)} error(s):\n" + "\n".join(
            f"  - {err}" for err in errors[:20]
        )
        if len(errors) > 20:
            error_msg += f"\n  ... and {len(errors) - 20} more errors."
        raise EvaluationIntegrityError(error_msg)


# ============================================================
# TEXT NORMALIZATION (DIAGNOSTICS ONLY)
# ============================================================

def normalize_text(value: Any) -> str:
    """Normalize text for evaluation probes. Does not alter production pipeline."""
    if value is None:
        return ""
    text = str(value)
    return " ".join(text.lower().split())


# ============================================================
# RELEVANCE & HIT CHECKS (GROUND TRUTH DRIVEN)
# ============================================================

def is_relevant_chunk(
    chunk: Dict[str, Any],
    golden_item: Dict[str, Any],
) -> bool:
    """
    Determine whether a retrieved chunk is relevant to the question.
    Relevance is STRICTLY defined by chunk_uid being in relevant_chunk_uids.
    """
    if not golden_item.get("answerable", True):
        return False

    relevant_uids = golden_item.get("relevant_chunk_uids", [])
    if not relevant_uids:
        return False

    chunk_uid = chunk.get("chunk_uid")
    return bool(chunk_uid and chunk_uid in relevant_uids)


def is_hit(
    chunk: Dict[str, Any],
    golden_item: Dict[str, Any],
) -> bool:
    """Alias for is_relevant_chunk for backwards compatibility."""
    return is_relevant_chunk(chunk, golden_item)


def check_content_probe(
    chunk: Dict[str, Any],
    golden_item: Dict[str, Any],
) -> bool:
    """
    Optional content diagnostic probe checking if must_contain phrases appear.
    Used for reporting and diagnostics, NOT for primary ground truth relevance.
    """
    must_contain = golden_item.get("must_contain", [])
    if not must_contain:
        return True

    content = normalize_text(chunk.get("content", ""))
    index_text = normalize_text(chunk.get("index_text", ""))
    combined = content + " " + index_text

    return all(normalize_text(phrase) in combined for phrase in must_contain)


def find_first_relevant_rank(
    results: Sequence[Dict[str, Any]],
    golden_item: Dict[str, Any],
) -> Optional[int]:
    """Return 1-based rank of the first relevant chunk in results, or None if miss."""
    for rank, chunk in enumerate(results, start=1):
        if is_relevant_chunk(chunk, golden_item):
            return rank
    return None


# ============================================================
# SINGLE-QUERY METRICS CALCULATION
# ============================================================

def compute_query_metrics(
    results: Sequence[Dict[str, Any]],
    golden_item: Dict[str, Any],
    k_list: Sequence[int] = (1, 3, 4, 5, 10),
) -> Dict[str, Any]:
    """Compute Hit Rate, True Recall, Precision, and RR for a single query."""
    is_ans = golden_item.get("answerable", True)
    qid = golden_item.get("id", "unknown")
    target_uids = set(golden_item.get("relevant_chunk_uids", []))
    n_targets = len(target_uids)

    if not is_ans or n_targets == 0:
        return {
            "id": qid,
            "is_answerable": False,
            "target_count": 0,
            "first_relevant_rank": None,
            "reciprocal_rank": 0.0,
            "hit_at_k": {k: False for k in k_list},
            "recall_at_k": {k: 0.0 for k in k_list},
            "precision_at_k": {k: 0.0 for k in k_list},
            "relevant_retrieved_uids": [],
            "retrieved_count": len(results),
        }

    first_rank: Optional[int] = None
    retrieved_relevant_uids = []

    for rank, chunk in enumerate(results, start=1):
        uid = chunk.get("chunk_uid")
        if uid in target_uids:
            if first_rank is None:
                first_rank = rank
            if uid not in retrieved_relevant_uids:
                retrieved_relevant_uids.append(uid)

    reciprocal_rank = 1.0 / first_rank if first_rank is not None else 0.0

    hit_at_k = {}
    recall_at_k = {}
    precision_at_k = {}

    for k in k_list:
        top_k_chunks = results[:k]
        top_k_uids = {c.get("chunk_uid") for c in top_k_chunks if c.get("chunk_uid")}
        intersect_uids = top_k_uids & target_uids
        hit_at_k[k] = (first_rank is not None and first_rank <= k)
        recall_at_k[k] = len(intersect_uids) / n_targets
        precision_at_k[k] = len(intersect_uids) / k if k > 0 else 0.0

    return {
        "id": qid,
        "is_answerable": True,
        "target_count": n_targets,
        "first_relevant_rank": first_rank,
        "reciprocal_rank": reciprocal_rank,
        "hit_at_k": hit_at_k,
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "relevant_retrieved_uids": retrieved_relevant_uids,
        "retrieved_count": len(results),
    }


# ============================================================
# AGGREGATE EVALUATION
# ============================================================

def evaluate_results(
    results_by_query: Sequence[Dict[str, Any]],
    golden: Sequence[Dict[str, Any]],
    show_ranks: bool = False,
    show_results: bool = False,
    strategy_name: str = "RETRIEVAL",
    k_list: Sequence[int] = (1, 3, 4, 5, 10),
) -> Dict[str, Any]:
    """
    Calculate aggregate retrieval metrics from precomputed results.
    Strictly pairs results with golden items by 'id'.
    """
    results_map = {entry.get("id"): entry for entry in results_by_query}

    if len(golden) != len(results_by_query):
        raise EvaluationIntegrityError(
            f"Count mismatch: Golden has {len(golden)} questions, "
            f"but results_by_query has {len(results_by_query)}."
        )

    for item in golden:
        qid = item.get("id")
        if qid not in results_map:
            raise EvaluationIntegrityError(
                f"Missing result for question ID '{qid}' in results_by_query."
            )

    if show_results:
        print()
        print("=" * 90)
        print(f"RETRIEVED RESULTS — {strategy_name}")
        print("=" * 90)

    answerable_items = []
    unanswerable_items = []
    per_query_metrics: List[Dict[str, Any]] = []

    for item in golden:
        qid = item["id"]
        entry = results_map[qid]
        results = entry["results"]

        q_metrics = compute_query_metrics(results, item, k_list=k_list)
        per_query_metrics.append(q_metrics)

        hit_rank = q_metrics["first_relevant_rank"]

        if q_metrics["is_answerable"]:
            answerable_items.append((item, q_metrics))
        else:
            unanswerable_items.append((item, q_metrics))

        if show_results:
            is_ans = item.get("answerable", True)
            ans_tag = "" if is_ans else " [UNANSWERABLE]"
            hit_text = f"first relevant rank {hit_rank}" if hit_rank is not None else "MISS"
            if not is_ans:
                hit_text = "N/A (No Ground Truth Evidence)"
            print(f"\n[{qid}]{ans_tag} {item['question']} | {hit_text}")

            display_results = list(enumerate(results[:4], start=1))
            if hit_rank is not None and hit_rank > 4:
                display_results.append((hit_rank, results[hit_rank - 1]))

            for rank, chunk in display_results:
                is_rel = is_relevant_chunk(chunk, item)
                status = "CORRECT" if is_rel else ("UNSUPPORTED" if not is_ans else "WRONG")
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
                print(f"     {content[:300]}")

            if not display_results:
                print("  No results returned.")

        if show_ranks and q_metrics["is_answerable"]:
            hit_str = f"rank={hit_rank}" if hit_rank is not None else "MISS"
            print(f"{qid:<35} {hit_str}")

    # Compute metrics for answerable questions
    n_ans = len(answerable_items)
    n_unans = len(unanswerable_items)
    total_n = len(golden)

    hit_counts = {k: 0 for k in k_list}
    recall_sums = {k: 0.0 for k in k_list}
    precision_sums = {k: 0.0 for k in k_list}
    mrr_sum = 0.0
    first_hit_ranks: List[int] = []
    misses: List[str] = []

    for item, q_metrics in answerable_items:
        rank = q_metrics["first_relevant_rank"]
        if rank is not None:
            first_hit_ranks.append(rank)
            mrr_sum += q_metrics["reciprocal_rank"]
        else:
            misses.append(item["id"])

        for k in k_list:
            if q_metrics["hit_at_k"][k]:
                hit_counts[k] += 1
            recall_sums[k] += q_metrics["recall_at_k"][k]
            precision_sums[k] += q_metrics["precision_at_k"][k]

    denom_ans = max(1, n_ans)
    hit_rate = {f"hit_rate@{k}": hit_counts[k] / denom_ans for k in k_list}
    # Keep backwards-compatible recall@k keys pointing to hit_rate for callers that expect it,
    # but provide explicit true_recall@k keys.
    legacy_recall = {f"recall@{k}": hit_counts[k] / denom_ans for k in k_list}
    true_recall = {f"true_recall@{k}": recall_sums[k] / denom_ans for k in k_list}
    precision = {f"precision@{k}": precision_sums[k] / denom_ans for k in k_list}

    mrr = mrr_sum / denom_ans
    avg_first_hit_rank = sum(first_hit_ranks) / len(first_hit_ranks) if first_hit_ranks else 0.0

    summary = {
        "strategy": strategy_name,
        "n_total": total_n,
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        "n": n_ans,  # Main evaluated denominator for retrieval metrics
        **legacy_recall,
        **hit_rate,
        **true_recall,
        **precision,
        "mrr": mrr,
        "avg_first_hit_rank": avg_first_hit_rank,
        "misses": misses,
        "unanswerable_summary": {
            "count": n_unans,
            "note": (
                "Unanswerable questions lack ground truth evidence chunks. "
                "Retrievers return top-k candidates without confidence filtering. "
                "Full abstention evaluation requires an abstention classifier or confidence threshold."
            ),
        },
        "per_query_metrics": per_query_metrics,
    }

    return summary


# ============================================================
# STRATEGY EVALUATORS
# ============================================================

def evaluate_metadata_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate metadata ranking without BM25 or Dense scoring."""
    results_by_query = []
    for item in golden:
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="metadata",
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})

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


def evaluate_bm25_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate pure BM25 retrieval."""
    results_by_query = []
    for item in golden:
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="sparse",
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})

    if show_ranks:
        print()
        print("=" * 90)
        print("BM25 ONLY — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="BM25 ONLY",
    )


def evaluate_dense_only(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate dense FAISS retrieval."""
    results_by_query = []
    for item in golden:
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="dense",
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})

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


def evaluate_metadata_bm25(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    metadata_candidates: int = 100,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate Metadata filtering followed by BM25 ranking."""
    results_by_query = []
    for item in golden:
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            strategy="metadata_bm25",
            metadata_candidates=metadata_candidates,
            top_k=top_k,
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})

    if show_ranks:
        print()
        print("=" * 90)
        print("METADATA -> BM25 — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name="METADATA -> BM25",
    )


def evaluate_hybrid_no_cross_encoder(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    candidate_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate Hybrid (Dense + BM25 + Metadata + RRF) WITHOUT Cross-Encoder reranking."""
    results_by_query = []
    for item in golden:
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="hybrid",
            candidate_k=candidate_k,
            rerank=False,
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})

    if show_ranks:
        print()
        print("=" * 90)
        print(f"HYBRID (RRF ONLY, cand_k={candidate_k}) — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name=f"HYBRID RRF (NO RERANK, cand_k={candidate_k})",
    )


def evaluate_dense_sparse_metadata(
    search_pipeline: SearchPipeline,
    golden: Sequence[Dict[str, Any]],
    top_k: int = 10,
    candidate_k: int = 10,
    show_ranks: bool = False,
    show_results: bool = False,
) -> Dict[str, Any]:
    """Evaluate Hybrid (Dense + BM25 + Metadata + RRF) WITH Cross-Encoder reranking."""
    results_by_query = []
    total = len(golden)
    print(f"  Running CE inference on {total} queries (CPU may take several minutes)...")
    for idx, item in enumerate(golden, start=1):
        query = item["question"]
        results = search_pipeline.search(
            query=query,
            top_k=top_k,
            strategy="hybrid",
            candidate_k=candidate_k,
            rerank=True,
        )["candidates"]
        results_by_query.append({"id": item["id"], "query": query, "results": results})
        # Print progress every 5 queries so we know inference is not stuck
        if idx % 5 == 0 or idx == total:
            print(f"  CE progress: {idx}/{total} queries done.", flush=True)

    if show_ranks:
        print()
        print("=" * 90)
        print(f"HYBRID + CROSS-ENCODER (cand_k={candidate_k}) — FIRST HIT RANKS")
        print("=" * 90)

    return evaluate_results(
        results_by_query=results_by_query,
        golden=golden,
        show_ranks=show_ranks,
        show_results=show_results,
        strategy_name=f"HYBRID + CROSS-ENCODER (cand_k={candidate_k})",
    )


# ============================================================
# DISPLAY & COMPARISON
# ============================================================

def print_metrics(name: str, metrics: Dict[str, Any]) -> None:
    """Pretty-print evaluation metrics."""
    print()
    print("=" * 90)
    print(name)
    print("=" * 90)
    print(f"Total questions      = {metrics['n_total']}")
    print(f"Answerable queries   = {metrics['n_answerable']}")
    print(f"Unanswerable queries = {metrics['n_unanswerable']}")
    print("-" * 45)
    print(f"Hit Rate@1           = {metrics['hit_rate@1']:.4f}")
    print(f"Hit Rate@3           = {metrics['hit_rate@3']:.4f}")
    print(f"Hit Rate@5           = {metrics['hit_rate@5']:.4f}")
    print(f"Hit Rate@10          = {metrics['hit_rate@10']:.4f}")
    print("-" * 45)
    print(f"True Recall@1        = {metrics['true_recall@1']:.4f}")
    print(f"True Recall@3        = {metrics['true_recall@3']:.4f}")
    print(f"True Recall@5        = {metrics['true_recall@5']:.4f}")
    print(f"True Recall@10       = {metrics['true_recall@10']:.4f}")
    print("-" * 45)
    print(f"MRR                  = {metrics['mrr']:.4f}")
    print(f"Avg First Hit Rank   = {metrics['avg_first_hit_rank']:.4f}")
    print(f"Misses count         = {len(metrics['misses'])} / {metrics['n_answerable']}")
    if metrics["misses"]:
        print(f"Misses IDs           = {metrics['misses']}")


def print_comparison(strategies: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
    """Print multi-strategy comparison table."""
    print()
    print("=" * 110)
    print("RETRIEVAL STRATEGY COMPARISON (Evaluated on Answerable Questions Ground Truth)")
    print("=" * 110)

    col_width = 18
    header = f"{'Metric':<18}" + "".join(f"{name[:col_width-1]:>{col_width}}" for name, _ in strategies)
    print(header)
    print("-" * len(header))

    metric_rows = [
        ("Hit Rate@1", "hit_rate@1"),
        ("Hit Rate@3", "hit_rate@3"),
        ("Hit Rate@5", "hit_rate@5"),
        ("Hit Rate@10", "hit_rate@10"),
        ("True Recall@1", "true_recall@1"),
        ("True Recall@3", "true_recall@3"),
        ("True Recall@5", "true_recall@5"),
        ("True Recall@10", "true_recall@10"),
        ("MRR", "mrr"),
        ("Avg Hit Rank", "avg_first_hit_rank"),
    ]

    for label, key in metric_rows:
        row_str = f"{label:<18}"
        for _, strat_metrics in strategies:
            val = strat_metrics.get(key, 0.0)
            row_str += f"{val:>{col_width}.4f}"
        print(row_str)

    # Misses count row
    miss_row = f"{'Misses (count)':<18}"
    for _, strat_metrics in strategies:
        m_count = len(strat_metrics.get("misses", []))
        miss_row += f"{m_count:>{col_width}}"
    print(miss_row)
    print("-" * len(header))


def structural_report(chunks: Sequence[Dict[str, Any]]) -> None:
    """Display basic corpus structural statistics."""
    print()
    print("=" * 90)
    print("CORPUS STRUCTURAL REPORT")
    print("=" * 90)
    print(f"Total chunks: {len(chunks)}")

    kt_counts: Dict[str, int] = {}
    for c in chunks:
        kt = str(c.get("knowledge_type", ""))
        kt_counts[kt] = kt_counts.get(kt, 0) + 1

    print("\nKnowledge Type Distribution:")
    for kt, count in sorted(kt_counts.items()):
        print(f"  {kt:<20}: {count}")


# ============================================================
# PERSISTENCE: JSON, CSV & MARKDOWN REPORTS
# ============================================================

def save_reports(
    strategies: Sequence[Tuple[str, Dict[str, Any]]],
    golden: Sequence[Dict[str, Any]],
    output_json_path: Path,
    output_csv_path: Path,
    output_md_path: Path,
) -> None:
    """Export evaluation summary to JSON, CSV, and Markdown."""
    # 1. JSON Export
    json_data = {
        "golden_count": len(golden),
        "answerable_count": sum(1 for g in golden if g.get("answerable", True)),
        "unanswerable_count": sum(1 for g in golden if not g.get("answerable", True)),
        "strategies": {name: metrics for name, metrics in strategies},
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"Exported JSON report to: {output_json_path}")

    # 2. CSV Export
    metric_keys = [
        "hit_rate@1", "hit_rate@3", "hit_rate@5", "hit_rate@10",
        "true_recall@1", "true_recall@3", "true_recall@5", "true_recall@10",
        "mrr", "avg_first_hit_rank",
    ]
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["strategy", "n_answerable", "n_unanswerable"] + metric_keys + ["misses_count"]
        writer.writerow(header)
        for name, metrics in strategies:
            row = [
                name,
                metrics["n_answerable"],
                metrics["n_unanswerable"],
            ] + [f"{metrics.get(k, 0.0):.4f}" for k in metric_keys] + [len(metrics.get("misses", []))]
            writer.writerow(row)
    print(f"Exported CSV comparison to: {output_csv_path}")

    # 3. Markdown Export
    md_lines = [
        "# Retrieval Strategy Scientific Evaluation Report",
        "",
        f"- **Dataset Source**: `golden_seed.json` ({len(golden)} total questions)",
        f"- **Answerable Questions**: {json_data['answerable_count']} (with verified `relevant_chunk_uids`)",
        f"- **Unanswerable Questions**: {json_data['unanswerable_count']} (negative controls)",
        "",
        "## Performance Comparison Table",
        "",
        "| Strategy | Hit Rate@1 | Hit Rate@5 | Hit Rate@10 | True Recall@1 | True Recall@5 | True Recall@10 | MRR | Misses |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, metrics in strategies:
        md_lines.append(
            f"| **{name}** | {metrics['hit_rate@1']:.4f} | {metrics['hit_rate@5']:.4f} | {metrics['hit_rate@10']:.4f} | "
            f"{metrics['true_recall@1']:.4f} | {metrics['true_recall@5']:.4f} | {metrics['true_recall@10']:.4f} | "
            f"{metrics['mrr']:.4f} | {len(metrics['misses'])} / {metrics['n_answerable']} |"
        )

    md_lines.extend([
        "",
        "## Metric Definitions & Methodological Notes",
        "",
        "1. **Ground Truth**: Evaluation is strictly determined by `relevant_chunk_uids`. Chunks are not falsely rejected if product metadata differs from query intent.",
        "2. **Hit Rate@K**: Percentage of answerable queries where at least one relevant chunk was retrieved within the top-K results.",
        "3. **True Recall@K**: Average proportion of all ground truth chunks retrieved for each query ($|\\text{Retrieved@K} \\cap \\text{Relevant}| / |\\text{Relevant}|$).",
        "4. **MRR (Mean Reciprocal Rank)**: Mean reciprocal rank of the first relevant chunk ($1/\\text{rank}$ for hits, $0.0$ for misses).",
        "5. **Unanswerable Handling**: Unanswerable questions are isolated from answerable retrieval recall/MRR denominators. They test candidate pool behavior and show that without a score threshold/abstention module, retrievers return top-K candidates unconditionally.",
        "",
    ])

    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Exported Markdown report to: {output_md_path}")


# ============================================================
# CLI PARSER
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Scientific Evaluation of Retrieval Pipeline over Golden Dataset.",
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks JSON.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Path to golden questions JSON.")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH, help="Path to embeddings.npy.")
    parser.add_argument("--embeddings-meta", type=Path, default=DEFAULT_EMBEDDINGS_META_PATH, help="Path to embeddings metadata.")
    parser.add_argument("--faiss-index", type=Path, default=DEFAULT_FAISS_INDEX_PATH, help="Path to FAISS index.")
    parser.add_argument("--model", default=None, help="Embedding model override.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K retrieval cutoff (default: 10).")
    parser.add_argument("--candidate-k", type=int, default=10, help="Hybrid candidate pool before Cross-Encoder (default: 10).")
    parser.add_argument("--candidate-k-experiments", default=None, help="Comma-separated candidate_k values to experiment with (e.g. '10,30,50').")
    parser.add_argument("--metadata-candidates", type=int, default=100, help="Candidates passed from Metadata to BM25 (default: 100).")
    parser.add_argument("--show", action="store_true", help="Show structural corpus report.")
    parser.add_argument("--show-ranks", action="store_true", help="Show first-hit rank for every question.")
    parser.add_argument("--show-results", action="store_true", help="Show top retrieved chunks marked CORRECT or WRONG.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Path to save results JSON.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Path to save results CSV.")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD, help="Path to save report Markdown.")
    parser.add_argument(
        "--no-cross-encoder",
        action="store_true",
        help="Skip Hybrid+CrossEncoder strategy (faster evaluation without loading CE model).",
    )
    return parser


# ============================================================
# MAIN EXECUTION
# ============================================================

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be greater than 0.")
    if args.candidate_k <= 0:
        parser.error("--candidate-k must be greater than 0.")
    if args.metadata_candidates <= 0:
        parser.error("--metadata-candidates must be greater than 0.")

    print()
    print("=" * 90)
    print("SCIENTIFIC RAG RETRIEVAL EVALUATION")
    print("=" * 90)
    print(f"Chunks path          : {args.chunks}")
    print(f"Golden seed path     : {args.golden}")
    print(f"FAISS index path     : {args.faiss_index}")
    print(f"Top-K                : {args.top_k}")
    print(f"Hybrid candidate-K   : {args.candidate_k}")
    print(f"Metadata candidates  : {args.metadata_candidates}")

    print("\nInitializing shared SearchPipeline (no Cross-Encoder yet)...")
    import torch
    from sentence_transformers import SentenceTransformer

    model_to_use = args.model or "BAAI/bge-m3"
    if model_to_use not in search_module._DENSE_MODEL_CACHE:
        if not torch.cuda.is_available():
            print(f"CPU environment detected: pre-caching float32 {model_to_use}...")
            search_module._DENSE_MODEL_CACHE[model_to_use] = SentenceTransformer(model_to_use)

    # Load shared pipeline WITHOUT Cross-Encoder to speed up all non-CE strategies.
    search_pipeline = SearchPipeline(
        chunks_path=args.chunks,
        embeddings_path=args.embeddings,
        embeddings_meta_path=args.embeddings_meta,
        faiss_index_path=args.faiss_index,
        model_name=args.model,
        load_reranker=False,  # CE loaded lazily below only if needed
    )
    chunks = search_pipeline.chunks
    print(f"Loaded chunks        : {len(chunks)}")
    print(f"BM25 index size      : {len(search_pipeline.sparse_retriever.chunks)}")
    print(f"Dense index size     : {search_pipeline.faiss_index.ntotal}")

    golden = load_golden(args.golden)
    print(f"Loaded questions     : {len(golden)}")

    # 1. Strict Dataset and Alignment Validation
    print("\nValidating dataset and index integrity...")
    validate_golden_dataset(golden, chunks, search_pipeline)
    print("Data validation passed successfully: 100% of Ground Truth UIDs exist in corpus.")

    if args.show:
        structural_report(chunks)

    # 2. Evaluate Strategies
    strategies_results: List[Tuple[str, Dict[str, Any]]] = []

    # Strategy 1: Metadata Only
    meta_metrics = evaluate_metadata_only(
        search_pipeline, golden, top_k=args.top_k,
        show_ranks=args.show_ranks, show_results=args.show_results,
    )
    print_metrics("1. METADATA ONLY", meta_metrics)
    strategies_results.append(("Metadata only", meta_metrics))

    # Strategy 2: BM25 Only
    bm25_metrics = evaluate_bm25_only(
        search_pipeline, golden, top_k=args.top_k,
        show_ranks=args.show_ranks, show_results=args.show_results,
    )
    print_metrics("2. BM25 ONLY", bm25_metrics)
    strategies_results.append(("BM25 only", bm25_metrics))

    # Strategy 3: Dense Only
    dense_metrics = evaluate_dense_only(
        search_pipeline, golden, top_k=args.top_k,
        show_ranks=args.show_ranks, show_results=args.show_results,
    )
    print_metrics("3. DENSE ONLY", dense_metrics)
    strategies_results.append(("Dense only", dense_metrics))

    # Strategy 4: Metadata -> BM25
    meta_bm25_metrics = evaluate_metadata_bm25(
        search_pipeline, golden, top_k=args.top_k,
        metadata_candidates=args.metadata_candidates,
        show_ranks=args.show_ranks, show_results=args.show_results,
    )
    print_metrics("4. METADATA -> BM25", meta_bm25_metrics)
    strategies_results.append(("Metadata + BM25", meta_bm25_metrics))

    # Strategy 5: Hybrid RRF without Cross-Encoder
    hybrid_no_ce_metrics = evaluate_hybrid_no_cross_encoder(
        search_pipeline, golden, top_k=args.top_k,
        candidate_k=args.candidate_k,
        show_ranks=args.show_ranks, show_results=args.show_results,
    )
    print_metrics("5. HYBRID (RRF ONLY, NO CROSS-ENCODER)", hybrid_no_ce_metrics)
    strategies_results.append(("Hybrid (RRF)", hybrid_no_ce_metrics))

    # Strategy 6: Hybrid + Cross-Encoder (skip if --no-cross-encoder)
    if args.no_cross_encoder:
        print()
        print("[INFO] Skipping Hybrid+CrossEncoder strategy (--no-cross-encoder flag set).")
    else:
        print("\nLoading Cross-Encoder for Strategy 6...")
        if search_pipeline.cross_encoder_reranker is None:
            try:
                from reterival.cross_encoder import CrossEncoderReranker
            except ImportError:
                from cross_encoder import CrossEncoderReranker
            search_pipeline.cross_encoder_reranker = CrossEncoderReranker()
        search_pipeline_ce = search_pipeline
        hybrid_ce_metrics = evaluate_dense_sparse_metadata(
            search_pipeline_ce, golden, top_k=args.top_k,
            candidate_k=args.candidate_k,
            show_ranks=args.show_ranks, show_results=args.show_results,
        )
        print_metrics(f"6. HYBRID + CROSS-ENCODER (cand_k={args.candidate_k})", hybrid_ce_metrics)
        strategies_results.append((f"Hybrid + CE (k={args.candidate_k})", hybrid_ce_metrics))

        # Optional Candidate-K experiments
        if args.candidate_k_experiments:
            cand_list = [int(x.strip()) for x in args.candidate_k_experiments.split(",") if x.strip()]
            for ck in cand_list:
                if ck == args.candidate_k:
                    continue
                exp_metrics = evaluate_dense_sparse_metadata(
                    search_pipeline_ce, golden, top_k=args.top_k,
                    candidate_k=ck, show_ranks=False, show_results=False,
                )
                strategies_results.append((f"Hybrid + CE (k={ck})", exp_metrics))

    # 3. Print Comparison Table
    print_comparison(strategies_results)

    # 4. Save Persistent Reports
    save_reports(
        strategies_results,
        golden,
        args.output_json,
        args.output_csv,
        args.output_md,
    )

    # 5. Interpretation Summary
    print()
    print("=" * 90)
    print("EVALUATION COMPLETE & SUMMARY")
    print("=" * 90)
    best_hit = max(strategies_results, key=lambda s: s[1]["hit_rate@1"])
    best_recall = max(strategies_results, key=lambda s: s[1]["true_recall@5"])
    best_mrr = max(strategies_results, key=lambda s: s[1]["mrr"])
    print(f"Best Hit Rate@1    : {best_hit[0]} ({best_hit[1]['hit_rate@1']:.4f})")
    print(f"Best True Recall@5 : {best_recall[0]} ({best_recall[1]['true_recall@5']:.4f})")
    print(f"Best MRR           : {best_mrr[0]} ({best_mrr[1]['mrr']:.4f})")


if __name__ == "__main__":
    main()