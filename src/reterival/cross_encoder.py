
"""
Cross-Encoder Reranking for Select Code Sales Chatbot.

Pipeline:
    Query + RRF Results
        -> Prepare Query-Document Pairs
        -> Cross-Encoder Scoring
        -> Sort by Cross-Encoder Score
        -> Return Top-K Results

Memory-conscious CPU configuration.
"""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence

import torch
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# Keep the original context length to avoid unnecessarily
# truncating documents and changing ranking behavior.
DEFAULT_MAX_LENGTH = 256

# Smaller batches reduce inference-time memory usage.
DEFAULT_BATCH_SIZE = 4

DEFAULT_TOP_K = 5

# Shared model: load once per process.
_CROSS_ENCODER_MODEL: Optional[CrossEncoder] = None
_CROSS_ENCODER_MODEL_NAME: Optional[str] = None
_CROSS_ENCODER_LOCK = Lock()


# ============================================================
# Chunk Helpers
# ============================================================

def _get_document_text(chunk: Dict[str, Any]) -> str:
    """Extract document text from a retrieval result."""

    for field in ("index_text", "content", "page_content", "text"):
        value = chunk.get(field)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def _get_chunk_id(chunk: Dict[str, Any]) -> str:
    """Get a stable chunk identifier."""

    metadata = chunk.get("metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    candidates = (
        chunk.get("chunk_id"),
        metadata.get("chunk_id"),
        chunk.get("chunk_uid"),
        metadata.get("chunk_uid"),
    )

    for value in candidates:
        if value is not None and str(value).strip():
            return str(value).strip()

    return "UNKNOWN"


# ============================================================
# Cross-Encoder Reranker
# ============================================================

class CrossEncoderReranker:
    """Score and rerank previously retrieved chunks."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

        global _CROSS_ENCODER_MODEL
        global _CROSS_ENCODER_MODEL_NAME

        # Lock model initialization so concurrent requests cannot
        # accidentally initialize multiple copies.
        with _CROSS_ENCODER_LOCK:
            if (
                _CROSS_ENCODER_MODEL is None
                or _CROSS_ENCODER_MODEL_NAME != model_name
            ):
                logger.info(
                    "Loading Cross-Encoder model on CPU: %s",
                    model_name,
                )

                print(
                    f"Loading Cross-Encoder model on CPU: {model_name}",
                    flush=True,
                )

                # CPU-only configuration. Do not request FP16:
                # the current environment uses CPU-only PyTorch.
                loaded_model = CrossEncoder(
                    model_name,
                    max_length=max_length,
                    device="cpu",
                    automodel_args={
                        "low_cpu_mem_usage": True,
                    },
                )

                _CROSS_ENCODER_MODEL = loaded_model
                _CROSS_ENCODER_MODEL_NAME = model_name

                logger.info("Cross-Encoder model loaded successfully.")
                print("Cross-Encoder model loaded successfully.", flush=True)

        self.model = _CROSS_ENCODER_MODEL

        if self.model is None:
            raise RuntimeError("Cross-Encoder model initialization failed.")

    # ========================================================
    # Score Query-Document Pairs
    # ========================================================

    def score(
        self,
        query: str,
        documents: Sequence[str],
    ) -> List[float]:
        """
        Return one relevance score per document.

        Scores retain the same order as the input documents.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if isinstance(documents, (str, bytes)):
            raise TypeError(
                "documents must be a sequence of document strings, "
                "not a single string."
            )

        if not documents:
            return []

        normalized_documents: List[str] = []

        for document in documents:
            if not isinstance(document, str):
                raise TypeError("Every document must be a string.")

            if not document.strip():
                raise ValueError(
                    "All documents must contain non-empty text."
                )

            normalized_documents.append(document.strip())

        pairs = [
            [query.strip(), document]
            for document in normalized_documents
        ]

        # Inference mode avoids gradient tracking during scoring.
        # Smaller batches reduce peak inference memory.
        with torch.inference_mode():
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        # Handle a scalar output defensively.
        if isinstance(scores, (int, float)):
            scores = [scores]

        # Handle a possible single-column output shape.
        normalized_scores: List[float] = []

        for score in scores:
            if isinstance(score, (list, tuple)):
                if len(score) != 1:
                    raise RuntimeError(
                        "Unexpected multi-value Cross-Encoder output."
                    )
                score = score[0]

            normalized_scores.append(float(score))

        if len(normalized_scores) != len(normalized_documents):
            raise RuntimeError(
                "The number of scores does not match "
                "the number of documents."
            )

        return normalized_scores

    # ========================================================
    # Rerank Retrieved Chunks
    # ========================================================

    def rerank(
        self,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        top_k: int = DEFAULT_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Rerank existing retrieval results.

        Does not run Dense retrieval, BM25, or RRF again.
        Preserves the original chunk data and retrieval scores.
        """

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not chunks:
            return []

        valid_chunks: List[Dict[str, Any]] = []
        documents: List[str] = []

        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue

            document = _get_document_text(chunk)

            if not document:
                continue

            valid_chunks.append(chunk)
            documents.append(document)

        if not valid_chunks:
            return []

        scores = self.score(
            query=query,
            documents=documents,
        )

        reranked_chunks: List[Dict[str, Any]] = []

        for chunk, score in zip(valid_chunks, scores):
            # Preserve all original retrieval fields.
            reranked_chunk = dict(chunk)

            metadata = chunk.get("metadata", {})

            if isinstance(metadata, dict):
                reranked_chunk["metadata"] = dict(metadata)

            # Preserve RRF scores and retrieval ranks.
            reranked_chunk["cross_encoder_score"] = score

            reranked_chunks.append(reranked_chunk)

        # Higher Cross-Encoder scores rank first.
        reranked_chunks.sort(
            key=lambda item: item["cross_encoder_score"],
            reverse=True,
        )

        return reranked_chunks[:top_k]


# ============================================================
# Display Reranked Results
# ============================================================

def display_reranked_results(
    results: Sequence[Dict[str, Any]],
    max_chars: int = 400,
) -> None:
    """Print reranked results for debugging."""

    print("\n" + "=" * 90)
    print("CROSS-ENCODER RERANKED RESULTS")
    print("=" * 90)

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        content = _get_document_text(result).replace("\n", " ").strip()
        chunk_id = _get_chunk_id(result)

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk_id}")

        if "cross_encoder_score" in result:
            print(
                "Cross-Encoder score: "
                f"{result['cross_encoder_score']:.6f}"
            )

        if "rrf_score" in result:
            print(
                "Original RRF score: "
                f"{result['rrf_score']:.8f}"
            )

        print(f"Original RRF rank: {result.get('rrf_rank')}")
        print(f"Content: {content[:max_chars] or '(No text available)'}")
