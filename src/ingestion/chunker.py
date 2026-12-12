
"""
build_embeddings.py

Build embeddings from chunks.json and save:
- embeddings.npy
- embeddings_meta.json

Supports the current chunk format:
{
    "page_content": "...",
    "metadata": {...}
}

Also supports a top-level index_text field when available.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_CHUNKS = BASE_DIR / "Data" / "processed" / "chunks.json"
DEFAULT_EMBEDDINGS = BASE_DIR / "Data" / "processed" / "embeddings.npy"
DEFAULT_META = BASE_DIR / "Data" / "processed" / "embeddings_meta.json"

DEFAULT_MODEL = "BAAI/bge-m3"

Encoder = Callable[[List[str]], np.ndarray]


# ============================================================
# Load chunks
# ============================================================

def load_chunks(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Support either a list or {"chunks": [...]}.
    if isinstance(data, dict):
        data = data.get("chunks")

    if not isinstance(data, list) or not data:
        raise ValueError(
            "Chunks file must contain a non-empty JSON list."
        )

    for position, chunk in enumerate(data):
        if not isinstance(chunk, dict):
            raise ValueError(
                f"Chunk at position {position} must be a dictionary."
            )

    return data


# ============================================================
# Prepare embedding texts
# ============================================================

def get_index_texts(
    chunks: List[Dict[str, Any]],
) -> List[str]:
    """
    Prepare one embedding text per chunk.

    Priority:
    1. Use top-level index_text if available.
    2. Otherwise combine selected metadata with page_content.

    Does not modify the original chunks or their ordering.
    """
    texts = []

    for position, chunk in enumerate(chunks):
        # Support chunks that already have index_text.
        index_text = chunk.get("index_text")

        if isinstance(index_text, str) and index_text.strip():
            texts.append(index_text.strip())
            continue

        # Current chunker format.
        content = chunk.get("page_content", "")
        metadata = chunk.get("metadata", {})

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Chunk at position {position} has no valid page_content."
            )

        if not isinstance(metadata, dict):
            metadata = {}

        # Normalize product names.
        products = metadata.get("products", [])

        if isinstance(products, str):
            products = [products]
        elif not isinstance(products, list):
            products = []

        product_names = [
            str(product).strip()
            for product in products
            if str(product).strip()
        ]

        # Fall back to the singular product field.
        if not product_names:
            product = metadata.get("product")

            if isinstance(product, str) and product.strip():
                product_names = [product.strip()]

        section = str(
            metadata.get("section_path", "")
        ).strip()

        question = str(
            metadata.get("question", "")
        ).strip()

        parts = []

        if product_names:
            parts.append(
                "المنتج: " + "، ".join(product_names)
            )

        if section:
            parts.append("القسم: " + section)

        if question:
            parts.append("السؤال: " + question)

        parts.append(content.strip())

        texts.append("\n".join(parts))

    return texts


# ============================================================
# Fingerprint
# ============================================================

def texts_fingerprint(texts: List[str]) -> str:
    """
    Detect changes in embedding texts, their order, or their count.
    """
    digest = hashlib.sha256()

    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")

    return digest.hexdigest()


# ============================================================
# Vector normalization
# ============================================================

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    return (vectors / norms).astype(np.float32)


# ============================================================
# Sentence Transformer
# ============================================================

def make_sentence_transformer_encoder(
    model_name: str,
) -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer

    except ImportError as error:
        raise SystemExit(
            "sentence-transformers is not installed.\n"
            "Run: pip install sentence-transformers"
        ) from error

    model = SentenceTransformer(model_name)

    def encode(batch: List[str]) -> np.ndarray:
        return model.encode(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    return encode


# ============================================================
# Encode texts
# ============================================================

def encode_texts(
    texts: List[str],
    encoder: Encoder,
    batch_size: int = 16,
    progress: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    if not texts:
        raise ValueError("No texts available for embedding.")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    parts = []
    expected_dim = None

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        vectors = np.asarray(
            encoder(batch),
            dtype=np.float32,
        )

        if vectors.ndim != 2 or vectors.shape[0] != len(batch):
            raise ValueError(
                f"Encoder returned shape {vectors.shape} "
                f"for a batch of {len(batch)} texts."
            )

        if expected_dim is None:
            expected_dim = vectors.shape[1]
        elif vectors.shape[1] != expected_dim:
            raise ValueError(
                "Encoder returned inconsistent embedding dimensions."
            )

        parts.append(vectors)

        if progress:
            done = min(start + len(batch), len(texts))
            progress(done, len(texts))

    return l2_normalize(np.vstack(parts))


# ============================================================
# Build embeddings and metadata
# ============================================================

def build_embeddings(
    chunks_path: Path,
    embeddings_path: Path,
    meta_path: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 16,
    encoder: Optional[Encoder] = None,
) -> Dict[str, Any]:

    chunks_path = Path(chunks_path)
    embeddings_path = Path(embeddings_path)
    meta_path = Path(meta_path)

    print(f"Loading chunks: {chunks_path}")

    chunks = load_chunks(chunks_path)
    texts = get_index_texts(chunks)

    print(f"Chunks loaded: {len(chunks)}")
    print("Preparing embedding model...")

    encoder = encoder or make_sentence_transformer_encoder(
        model_name
    )

    embeddings = encode_texts(
        texts,
        encoder,
        batch_size=batch_size,
        progress=lambda done, total: print(
            f"Encoded {done}/{total}",
            end="\r",
        ),
    )

    print()

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    embeddings_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    meta_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(embeddings_path, embeddings)

    meta = {
        "model": model_name,
        "count": int(embeddings.shape[0]),
        "dim": int(embeddings.shape[1]),
        "text_field": "index_text",
        "embedding_text_strategy": (
            "top_level_index_text_or_metadata_plus_page_content"
        ),
        "chunks_file": str(chunks_path.resolve()),
        "fingerprint": texts_fingerprint(texts),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
    }

    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(
            meta,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nEMBEDDINGS COMPLETE")
    print(f"Shape       : {embeddings.shape}")
    print(f"Model       : {model_name}")
    print(f"Embeddings  : {embeddings_path}")
    print(f"Metadata    : {meta_path}")

    return meta


# ============================================================
# CLI
# ============================================================

def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build embeddings from RAG chunks."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EMBEDDINGS,
    )

    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args(argv)

    build_embeddings(
        chunks_path=args.chunks,
        embeddings_path=args.output,
        meta_path=args.meta,
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
