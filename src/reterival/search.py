
"""
Unified retrieval entry point for the Select Code sales chatbot.

Pipeline:
1. Load chunks, embeddings, metadata, and FAISS index.
2. Validate that all artifacts are aligned.
3. Apply Metadata Filter.
4. Encode the query using local BGE-M3.
5. Search the filtered candidates using Dense FAISS.
6. Print ranked results and metadata.

Run:
    python -m src.reterival.search
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.reterival.build_embeddings import (
    get_index_texts,
    load_chunks,
    texts_fingerprint,
)
from src.reterival.metadata_filter import filter_chunk_indices


# ============================================================
# 1. Paths and settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "processed"

CHUNKS_PATH = DATA_DIR / "chunks.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
EMBEDDINGS_META_PATH = DATA_DIR / "embeddings_meta.json"
FAISS_PATH = DATA_DIR / "faiss.index"

DEFAULT_MODEL_PATH = (
    Path(r"D:\hf_cache\hub\models--BAAI--bge-m3\snapshots")
    / "5617a9f61b028005a4858fdac845db406aefb181"
)

MODEL_PATH = Path(
    os.environ.get(
        "BGE_M3_MODEL_PATH",
        str(DEFAULT_MODEL_PATH),
    )
)

TOP_K = 5


# ============================================================
# 2. Chunk helpers
# ============================================================

def get_chunk_text(chunk: Any) -> str:
    """Support both JSON dictionaries and LangChain Documents."""

    if isinstance(chunk, dict):
        return str(chunk.get("page_content", "") or "")

    return str(getattr(chunk, "page_content", "") or "")


def get_chunk_metadata(chunk: Any) -> dict:
    """Extract metadata safely."""

    if isinstance(chunk, dict):
        metadata = chunk.get("metadata", {})
    else:
        metadata = getattr(chunk, "metadata", {})

    return metadata if isinstance(metadata, dict) else {}


# ============================================================
# 3. Load and validate retrieval artifacts
# ============================================================

def load_artifacts():
    """Load chunks, embeddings, metadata and FAISS index."""

    required_paths = [
        CHUNKS_PATH,
        EMBEDDINGS_PATH,
        EMBEDDINGS_META_PATH,
        FAISS_PATH,
    ]

    missing = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing retrieval files:\n- "
            + "\n- ".join(missing)
        )

    print("Loading chunks...")
    chunks = load_chunks(str(CHUNKS_PATH))

    print("Loading embeddings...")
    embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r",
    )

    print("Loading embeddings metadata...")
    with EMBEDDINGS_META_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        embeddings_meta = json.load(file)

    print("Loading FAISS index...")
    base_index = faiss.read_index(str(FAISS_PATH))

    # Validate chunk and embedding alignment.
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks, "
            f"{embeddings.shape[0]} embeddings. "
            "Rebuild embeddings and FAISS."
        )

    # Validate FAISS and chunk alignment.
    if base_index.ntotal != len(chunks):
        raise ValueError(
            f"Mismatch: {base_index.ntotal} FAISS vectors, "
            f"{len(chunks)} chunks. "
            "Rebuild embeddings and FAISS."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embeddings, got {embeddings.shape}."
        )

    if embeddings.shape[1] != base_index.d:
        raise ValueError(
            f"Dimension mismatch: embeddings={embeddings.shape}, "
            f"FAISS dimension={base_index.d}."
        )

    # Validate that the chunks match the embedding metadata.
    expected_fingerprint = embeddings_meta.get("fingerprint")
    current_fingerprint = texts_fingerprint(
        get_index_texts(chunks)
    )

    if (
        expected_fingerprint
        and current_fingerprint != expected_fingerprint
    ):
        raise ValueError(
            "Chunk fingerprint mismatch. "
            "Rebuild embeddings and FAISS from the current chunks.json."
        )

    print(f"Loaded chunks: {len(chunks)}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"FAISS vectors: {base_index.ntotal}")

    return chunks, embeddings, base_index


# ============================================================
# 4. Load local BGE-M3
# ============================================================

def load_embedding_model():
    """Load the locally cached BGE-M3 model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"BGE-M3 model not found:\n{MODEL_PATH}\n"
            "Set BGE_M3_MODEL_PATH to the correct model directory."
        )

    print("Loading local BGE-M3 model...")

    model = SentenceTransformer(
        str(MODEL_PATH),
        device="cpu",
        local_files_only=True,
    )

    print("BGE-M3 loaded.")

    return model


# ============================================================
# 5. Metadata Filter + Dense FAISS Search
# ============================================================

def dense_search_filtered(
    query: str,
    chunks: list[Any],
    embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = TOP_K,
):
    """
    Filter chunks by metadata, then search only eligible candidates.

    Returned chunk_index always refers to the original chunks.json index.
    """

    filter_result = filter_chunk_indices(
        query,
        chunks,
    )

    candidate_indices = filter_result["indices"]

    if not candidate_indices:
        return filter_result, []

    # Encode the user query.
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # Select embeddings by the original chunk indices.
    candidate_vectors = np.asarray(
        embeddings[candidate_indices],
        dtype=np.float32,
    ).copy()

    # Normalize vectors for cosine similarity through inner product.
    faiss.normalize_L2(candidate_vectors)
    faiss.normalize_L2(query_vector)

    # Build a temporary FAISS index for eligible candidates only.
    candidate_index = faiss.IndexFlatIP(
        candidate_vectors.shape[1]
    )

    candidate_index.add(candidate_vectors)

    k = min(
        max(1, int(top_k)),
        len(candidate_indices),
    )

    scores, local_positions = candidate_index.search(
        query_vector,
        k,
    )

    results = []

    for rank, (score, local_position) in enumerate(
        zip(scores[0], local_positions[0]),
        start=1,
    ):
        if local_position < 0:
            continue

        # Map the candidate position back to the original chunk.
        original_index = candidate_indices[
            int(local_position)
        ]

        chunk = chunks[original_index]

        results.append(
            {
                "rank": rank,
                "chunk_index": int(original_index),
                "score": float(score),
                "text": get_chunk_text(chunk),
                "metadata": get_chunk_metadata(chunk),
            }
        )

    return filter_result, results


# ============================================================
# 6. Print search results
# ============================================================

def print_results(
    query: str,
    filter_result: dict,
    results: list[dict],
    total_chunks: int,
):
    """Print filter information and ranked retrieval results."""

    print("\n" + "=" * 85)
    print("Query:", query)
    print("=" * 85)

    print("Detected products:", filter_result["query_products"])
    print("Comparison query:", filter_result["is_comparison"])
    print("Filter applied:", filter_result["filtered"])
    print("Filter reason:", filter_result["reason"])

    print(
        f"Candidate chunks: "
        f"{len(filter_result['indices'])}/{total_chunks}"
    )

    if not results:
        print("\nNo results found.")
        return

    for result in results:
        metadata = result["metadata"]

        print("\n" + "-" * 85)
        print(
            f"Rank: {result['rank']} | "
            f"Chunk index: {result['chunk_index']} | "
            f"Score: {result['score']:.4f}"
        )

        print("Source:", metadata.get("source"))
        print("Product:", metadata.get("product"))
        print("Products:", metadata.get("products"))
        print("Scope:", metadata.get("scope"))
        print("Knowledge type:", metadata.get("knowledge_type"))
        print(
            "Topics:",
            metadata.get("topics", metadata.get("topic")),
        )

        print("\nContent:")
        print(result["text"])


# ============================================================
# 7. Interactive search loop
# ============================================================

def main():
    chunks, embeddings, _base_index = load_artifacts()

    model = load_embedding_model()

    print("\nSelect Code Retrieval is ready.")
    print("Pipeline: Metadata Filter -> Dense FAISS Search")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("\nEnter your question: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nExiting search.")
            break

        if query.lower() in {"exit", "quit"}:
            print("Exiting search.")
            break

        if not query:
            continue

        try:
            filter_result, results = dense_search_filtered(
                query=query,
                chunks=chunks,
                embeddings=embeddings,
                model=model,
                top_k=TOP_K,
            )

            print_results(
                query=query,
                filter_result=filter_result,
                results=results,
                total_chunks=len(chunks),
            )

        except Exception as exc:
            print(
                f"\nSearch failed: "
                f"{type(exc).__name__}: {exc}"
            )


if __name__ == "__main__":
    main()
