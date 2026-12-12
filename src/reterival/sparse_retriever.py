
"""
sparse_retriever.py
===================

Sparse retrieval باستخدام BM25 فوق chunks.json.

Pipeline:
    Query
      -> Query Understanding
      -> Metadata Filter
      -> BM25 Retriever
      -> Hybrid Retrieval / RRF
      -> Cross-Encoder Reranker

المسؤوليات:
- استخدام tokenizer المركزي من src.ingestion.taxonomy.
- قراءة النص من index_text أو page_content أو content.
- دعم metadata المتداخلة.
- استخدام chunk_id أو chunk_uid كمعرّف للـ chunk.
- ترتيب النتائج حسب BM25.
- دعم البحث في كل corpus أو مجموعة candidates.
- عدم إعادة تحليل intent أو product أو topics داخل BM25.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi

try:
    from src.ingestion.taxonomy import tokenize
except ImportError:
    from ingestion.taxonomy import tokenize


# ============================================================
# Paths and defaults
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT / "Data" / "processed" / "chunks.json"
)

DEFAULT_TEXT_FIELD = "index_text"


# ============================================================
# BM25 Retriever
# ============================================================

class BM25Retriever:
    """BM25 sparse retriever supporting the current chunks.json format."""

    def __init__(
        self,
        chunks: Sequence[Dict[str, Any]],
        text_field: str = DEFAULT_TEXT_FIELD,
    ) -> None:
        # 1. Normalize chunks and flatten metadata fields.
        self.chunks: List[Dict[str, Any]] = []

        for original_chunk in chunks:
            if isinstance(original_chunk, dict):
                self.chunks.append(
                    self._flatten_metadata(original_chunk)
                )

        self.text_field = text_field

        # 2. Tokenize all chunk texts using the shared tokenizer.
        self.tokenized_corpus: List[List[str]] = [
            tokenize(self._get_chunk_text(chunk))
            for chunk in self.chunks
        ]

        self._token_sets = [
            set(tokens) for tokens in self.tokenized_corpus
        ]

        # 3. Build BM25 only when the corpus contains tokens.
        has_tokens = any(self.tokenized_corpus)

        self.bm25: Optional[BM25Okapi] = (
            BM25Okapi(self.tokenized_corpus)
            if has_tokens
            else None
        )

        # 4. Build a consistent ID index.
        # Current chunks.json uses metadata["chunk_id"].
        # Other sources may use chunk_uid.
        self._uid_index: Dict[str, int] = {}

        for position, chunk in enumerate(self.chunks):
            chunk_id = self._get_chunk_id(chunk)

            if chunk_id is not None and chunk_id not in self._uid_index:
                self._uid_index[chunk_id] = position

    # ========================================================
    # Normalization helpers
    # ========================================================

    @staticmethod
    def _flatten_metadata(
        original_chunk: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Copy metadata fields to the top level while preserving
        the original metadata dictionary.

        Existing top-level fields take precedence.
        """
        chunk = dict(original_chunk)
        metadata = chunk.get("metadata", {})

        if isinstance(metadata, dict):
            for key, value in metadata.items():
                chunk.setdefault(key, value)

        return chunk

    @staticmethod
    def _get_chunk_id(
        chunk: Dict[str, Any],
    ) -> Optional[str]:
        """
        Return the existing chunk identifier.

        Priority:
        1. chunk_id
        2. chunk_uid

        Both top-level and nested metadata are supported.
        """
        normalized = BM25Retriever._flatten_metadata(chunk)

        value = normalized.get("chunk_id")

        if value is None or not str(value).strip():
            value = normalized.get("chunk_uid")

        if value is None:
            return None

        value = str(value).strip()

        return value or None

    def _get_chunk_text(
        self,
        chunk: Dict[str, Any],
    ) -> str:
        """
        Return searchable text.

        Priority:
        1. Configured text field.
        2. page_content.
        3. content.
        """
        text = chunk.get(self.text_field)

        if isinstance(text, str) and text.strip():
            return text

        for field in ("page_content", "content"):
            text = chunk.get(field)

            if isinstance(text, str) and text.strip():
                return text

        return ""

    # ========================================================
    # Query tokenization
    # ========================================================

    @staticmethod
    def tokenize_query(query: str) -> List[str]:
        """Tokenize a query using the central taxonomy tokenizer."""
        if not isinstance(query, str) or not query.strip():
            return []

        return tokenize(query)

    # ========================================================
    # Internal scoring
    # ========================================================

    def _score_all(self, query: str) -> List[float]:
        """Score a query against the full corpus."""
        if self.bm25 is None:
            return [0.0] * len(self.chunks)

        query_tokens = self.tokenize_query(query)

        if not query_tokens:
            return [0.0] * len(self.chunks)

        return [
            float(score)
            for score in self.bm25.get_scores(query_tokens)
        ]

    @staticmethod
    def _has_shared_tokens(
        query_tokens: Sequence[str],
        chunk_tokens: Sequence[str],
    ) -> bool:
        """Check whether query and chunk share at least one token."""
        return bool(set(query_tokens).intersection(chunk_tokens))

    # ========================================================
    # Full-corpus search
    # ========================================================

    def search_with_scores(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search the full corpus.

        Each returned chunk includes _bm25_score.
        Chunks without shared query tokens are excluded.
        """
        if (
            top_k <= 0
            or not isinstance(query, str)
            or not query.strip()
            or not self.chunks
            or self.bm25 is None
        ):
            return []

        query_tokens = self.tokenize_query(query)

        if not query_tokens:
            return []

        scores = self._score_all(query)
        ranked: List[Tuple[int, float]] = []

        for position, score in enumerate(scores):
            chunk_tokens = self.tokenized_corpus[position]

            if not self._has_shared_tokens(
                query_tokens,
                chunk_tokens,
            ):
                continue

            ranked.append((position, score))

        ranked.sort(key=lambda item: item[1], reverse=True)

        results: List[Dict[str, Any]] = []

        for position, score in ranked[:top_k]:
            result = dict(self.chunks[position])
            result["_bm25_score"] = float(score)
            results.append(result)

        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search the full corpus and return scored chunks."""
        return self.search_with_scores(query, top_k)

    # ========================================================
    # Candidate mapping
    # ========================================================

    def _candidate_positions(
        self,
        candidates: Sequence[Dict[str, Any]],
    ) -> List[Tuple[int, Dict[str, Any]]]:
        """
        Map candidate chunks to indexed corpus positions.

        Supports chunk_id or chunk_uid at the top level or
        inside metadata.
        """
        pool: List[Tuple[int, Dict[str, Any]]] = []
        seen_positions = set()

        for original_candidate in candidates:
            if not isinstance(original_candidate, dict):
                continue

            candidate = self._flatten_metadata(original_candidate)
            chunk_id = self._get_chunk_id(candidate)

            if chunk_id is None:
                continue

            position = self._uid_index.get(chunk_id)

            if position is None or position in seen_positions:
                continue

            seen_positions.add(position)
            pool.append((position, candidate))

        return pool

    # ========================================================
    # Candidate search
    # ========================================================

    def search_candidates(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Rank a supplied candidate set using BM25.

        If all candidates map to the indexed corpus, use the
        existing corpus BM25 scores.

        Otherwise, build a temporary BM25 index over the
        supplied candidates.
        """
        if (
            top_k <= 0
            or not isinstance(query, str)
            or not query.strip()
            or not candidates
        ):
            return []

        query_tokens = self.tokenize_query(query)

        if not query_tokens:
            return []

        normalized_candidates = [
            self._flatten_metadata(candidate)
            for candidate in candidates
            if isinstance(candidate, dict)
        ]

        if not normalized_candidates:
            return []

        mapped_candidates = self._candidate_positions(
            normalized_candidates
        )

        all_candidates_mapped = (
            len(mapped_candidates) == len(normalized_candidates)
            and len(mapped_candidates) > 0
        )

        # Path A: use the existing corpus index.
        if all_candidates_mapped:
            scores = self._score_all(query)
            ranked: List[Tuple[Dict[str, Any], float]] = []

            for position, candidate in mapped_candidates:
                score = scores[position]
                corpus_tokens = self.tokenized_corpus[position]

                if not self._has_shared_tokens(
                    query_tokens,
                    corpus_tokens,
                ):
                    continue

                result = dict(candidate)
                result["_bm25_score"] = float(score)
                ranked.append((result, float(score)))

            ranked.sort(key=lambda item: item[1], reverse=True)

            return [
                result
                for result, _ in ranked[:top_k]
            ]

        # Path B: candidates cannot all be mapped to the index.
        candidate_texts = [
            self._get_chunk_text(candidate)
            for candidate in normalized_candidates
        ]

        candidate_tokens = [
            tokenize(text)
            for text in candidate_texts
        ]

        if not any(candidate_tokens):
            return []

        temporary_bm25 = BM25Okapi(candidate_tokens)
        scores = temporary_bm25.get_scores(query_tokens)

        ranked_positions: List[Tuple[int, float]] = []

        for position, score in enumerate(scores):
            if not self._has_shared_tokens(
                query_tokens,
                candidate_tokens[position],
            ):
                continue

            ranked_positions.append((position, float(score)))

        ranked_positions.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        results: List[Dict[str, Any]] = []

        for position, score in ranked_positions[:top_k]:
            result = dict(normalized_candidates[position])
            result["_bm25_score"] = score
            results.append(result)

        return results

    # ========================================================
    # Metadata-filtered search
    # ========================================================

    def search_with_metadata(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        chunks: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Optionally filter chunks before BM25 ranking.

        The metadata filter remains responsible for filtering.
        BM25 remains responsible for lexical ranking.

        Note: filter_and_rank_chunks must accept the supplied
        chunks and filters keyword arguments.
        """
        source_chunks = (
            list(chunks)
            if chunks is not None
            else self.chunks
        )

        if not filters:
            if chunks is None:
                return self.search(query, top_k=top_k)

            return self.search_candidates(
                query=query,
                candidates=source_chunks,
                top_k=top_k,
            )

        try:
            from src.reterival.metadata_filter import (
                filter_and_rank_chunks,
            )
        except ImportError:
            from reterival.metadata_filter import (
                filter_and_rank_chunks,
            )

        filtered_chunks = filter_and_rank_chunks(
            chunks=source_chunks,
            filters=filters,
        )

        return self.search_candidates(
            query=query,
            candidates=filtered_chunks,
            top_k=top_k,
        )

    # ========================================================
    # Utilities
    # ========================================================

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def from_file(
        cls,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        text_field: str = DEFAULT_TEXT_FIELD,
    ) -> "BM25Retriever":
        """Create a retriever from a JSON file."""
        return cls(
            chunks=load_chunks(chunks_path),
            text_field=text_field,
        )


# ============================================================
# Load chunks
# ============================================================

def load_chunks(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
) -> List[Dict[str, Any]]:
    """Load a JSON list of chunk dictionaries."""
    chunks_path = Path(chunks_path)

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    with chunks_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Expected chunks.json to contain a JSON list."
        )

    valid_chunks = [
        chunk for chunk in data
        if isinstance(chunk, dict)
    ]

    if not valid_chunks:
        raise ValueError(
            f"No valid chunk dictionaries found in {chunks_path}"
        )

    return valid_chunks


# ============================================================
# Display results
# ============================================================

def display_results(
    results: Sequence[Dict[str, Any]],
    max_chars: int = 500,
) -> None:
    """Print ranked chunks with their IDs, scores, and text."""
    if not results:
        print("\nNo matching chunks found.")
        return

    print(f"\nResults found: {len(results)}")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):
        chunk_id = BM25Retriever._get_chunk_id(result)
        score = result.get("_bm25_score", 0.0)
        product = result.get("product", "N/A")

        content = (
            result.get("index_text")
            or result.get("page_content")
            or result.get("content")
            or ""
        )

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk_id or 'N/A'}")
        print(f"Product: {product}")
        print(f"BM25 score: {float(score):.4f}")
        print("-" * 80)
        print(str(content)[:max_chars])
        print("=" * 80)


# ============================================================
# Interactive demo
# ============================================================

def run_demo() -> None:
    """Run an interactive BM25 test from the project root."""
    retriever = BM25Retriever.from_file()

    tokenized_count = sum(
        bool(tokens)
        for tokens in retriever.tokenized_corpus
    )

    print("BM25 Sparse Retriever")
    print("-" * 50)
    print(f"Chunks loaded: {len(retriever)}")
    print(f"Chunks with tokens: {tokenized_count}")
    print(f"Indexed chunk IDs: {len(retriever._uid_index)}")
    print(f"Chunks path: {DEFAULT_CHUNKS_PATH}")

    if retriever.bm25 is None:
        print(
            "\nWARNING: No usable tokens were found. "
            "Check the chunk text and tokenizer."
        )
        return

    while True:
        try:
            query = input(
                "\nEnter a query (or 'exit' to quit): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if query.lower() in {"exit", "quit", "q"}:
            break

        if not query:
            continue

        print("Query tokens:", retriever.tokenize_query(query))

        results = retriever.search(query, top_k=5)
        display_results(results)


if __name__ == "__main__":
    run_demo()
