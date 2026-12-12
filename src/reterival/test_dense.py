
from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.reterival.build_embeddings import (
    load_chunks,
    get_index_texts,
    texts_fingerprint,
)


# =====================================================
# Configuration
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "processed"

CHUNKS_FILE = DATA_DIR / "chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
META_FILE = DATA_DIR / "embeddings_meta.json"
FAISS_FILE = DATA_DIR / "faiss.index"

MODEL_PATH = (
    r"D:\hf_cache\hub\models--BAAI--bge-m3"
    r"\snapshots\5617a9f61b028005a4858fdac845db406aefb181"
)

TOP_K = 5


# =====================================================
# Load and Validate Dense Components
# =====================================================

def load_dense_components():
    print("Loading chunks...", flush=True)
    chunks = load_chunks(CHUNKS_FILE)

    print("Loading embeddings...", flush=True)
    embeddings = np.load(
        EMBEDDINGS_FILE,
        mmap_mode="r",
    )

    print("Loading embeddings metadata...", flush=True)
    with open(META_FILE, "r", encoding="utf-8") as file:
        meta = json.load(file)

    # Validate number of chunks and vectors
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Count mismatch: chunks={len(chunks)}, "
            f"embeddings={embeddings.shape[0]}"
        )

    if meta.get("count") != len(chunks):
        raise ValueError(
            "Embeddings metadata count does not match chunks."
        )

    # Validate chunk text and ordering
    actual_fingerprint = texts_fingerprint(
        get_index_texts(chunks)
    )

    if actual_fingerprint != meta.get("fingerprint"):
        raise ValueError(
            "Chunk text/order differs from the embeddings source. "
            "Check the chunks file used to build embeddings."
        )

    # Load FAISS
    print("Loading FAISS index...", flush=True)
    index = faiss.read_index(str(FAISS_FILE))

    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS vectors={index.ntotal}, "
            f"chunks={len(chunks)}"
        )

    if index.d != embeddings.shape[1]:
        raise ValueError(
            f"Dimension mismatch: FAISS={index.d}, "
            f"embeddings={embeddings.shape[1]}"
        )

    # Load the same embedding model
    print("Loading embedding model...", flush=True)
    model = SentenceTransformer(
        MODEL_PATH,
        device="cpu",
        local_files_only=True,
    )

    print("\nDense components loaded and validated.", flush=True)

    return chunks, model, index


# =====================================================
# Extract Chunk Content and Metadata
# =====================================================

def extract_chunk_data(chunk):
    """
    Support both dictionary chunks and LangChain Documents.
    """

    if isinstance(chunk, dict):
        content = chunk.get("page_content", "")
        metadata = chunk.get("metadata", {})

    else:
        content = getattr(chunk, "page_content", "")
        metadata = getattr(chunk, "metadata", {})

    return content, metadata


# =====================================================
# Dense Retrieval
# =====================================================

def dense_search(
    query: str,
    chunks: list,
    model,
    index,
    top_k: int = TOP_K,
):
    # Encode query into a normalized vector
    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # Search nearest vectors
    scores, indices = index.search(
        query_vector,
        top_k,
    )

    results = []

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]),
        start=1,
    ):
        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        content, metadata = extract_chunk_data(chunk)

        results.append({
            "rank": rank,
            "chunk_index": int(idx),
            "score": float(score),
            "content": content,
            "metadata": metadata,
        })

    return results


# =====================================================
# Print Search Results
# =====================================================

def print_results(query: str, results: list):
    print("\n" + "=" * 70)
    print(f"Query: {query}")
    print(f"Retrieved results: {len(results)}")
    print("=" * 70)

    if not results:
        print("No results returned.")
        return

    for result in results:
        print("\n" + "-" * 70)

        print(
            f"Rank: {result['rank']} | "
            f"Chunk index: {result['chunk_index']} | "
            f"Score: {result['score']:.4f}"
        )

        print(f"\nMetadata:\n{result['metadata']}")

        content = result["content"]

        if content:
            print(f"\nContent:\n{content[:1500]}")
        else:
            print("\nWARNING: Chunk content is empty.")


# =====================================================
# Interactive Test
# =====================================================

def main():
    chunks, model, index = load_dense_components()

    print("\n" + "=" * 70)
    print("DENSE RETRIEVAL TEST")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 70)

    while True:
        try:
            query = input("\nEnter your question: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nTest stopped.")
            break

        if query.lower() in {"exit", "quit"}:
            print("Test stopped.")
            break

        if not query:
            continue

        try:
            results = dense_search(
                query=query,
                chunks=chunks,
                model=model,
                index=index,
                top_k=TOP_K,
            )

            print_results(query, results)

        except Exception as error:
            print(
                f"\nSearch failed: {type(error).__name__}: {error}"
            )


if __name__ == "__main__":
    main()

