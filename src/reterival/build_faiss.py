
"""
build_faiss.py
الخطوة 4: embeddings.npy + chunks -> faiss.index

يرفض بناء الفهرس لو الـ embeddings غير متطابقة مع الـ chunks الحالية:
- اختلاف عدد الـ chunks والـ embeddings.
- اختلاف عدد أو أبعاد الـ embeddings في metadata.
- اختلاف النصوص أو ترتيبها بعد بناء الـ embeddings.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from src.reterival.build_embeddings import (
    DEFAULT_CHUNKS,
    DEFAULT_EMBEDDINGS,
    DEFAULT_META,
    get_index_texts,
    load_chunks,
    texts_fingerprint,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = BASE_DIR / "Data" / "processed" / "faiss.index"


class AlignmentError(ValueError):
    """Raised when chunks and embeddings are not aligned."""


def load_embeddings(path: Path) -> np.ndarray:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {path}\n"
            "Run build_embeddings.py first."
        )

    embeddings = np.load(path)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D embeddings, got shape {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    return np.ascontiguousarray(embeddings, dtype=np.float32)


def load_meta(path: Path) -> Dict[str, Any]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {path}\n"
            "Run build_embeddings.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def verify_alignment(
    chunks: List[Dict[str, Any]],
    embeddings: np.ndarray,
    meta: Dict[str, Any],
) -> None:
    """Verify that embeddings correspond to the current chunks and their order."""

    if len(chunks) != embeddings.shape[0]:
        raise AlignmentError(
            f"{len(chunks)} chunks but {embeddings.shape[0]} embeddings. "
            "Re-run build_embeddings.py."
        )

    if (
        meta.get("count") != embeddings.shape[0]
        or meta.get("dim") != embeddings.shape[1]
    ):
        raise AlignmentError(
            "embeddings_meta.json does not match embeddings.npy. "
            f"Metadata: {meta.get('count')}x{meta.get('dim')}; "
            f"embeddings: {embeddings.shape}. "
            "Re-run build_embeddings.py."
        )

    current_fingerprint = texts_fingerprint(get_index_texts(chunks))
    stored_fingerprint = meta.get("fingerprint")

    if not stored_fingerprint or current_fingerprint != stored_fingerprint:
        raise AlignmentError(
            "The chunks' texts or order differ from those used to build "
            "the embeddings. Re-run build_embeddings.py."
        )


def ensure_normalized(
    embeddings: np.ndarray,
    atol: float = 1e-3,
) -> np.ndarray:
    """Normalize vectors so inner product corresponds to cosine similarity."""

    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1)

    if np.allclose(norms, 1.0, atol=atol):
        return embeddings

    print(
        "Embeddings are not normalized; normalizing them for "
        "cosine-similarity search."
    )

    normalized = embeddings.copy()
    faiss.normalize_L2(normalized)

    return normalized


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Build an exact inner-product FAISS index."""

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D embeddings, got {embeddings.shape}"
        )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    return index


def build(
    chunks_path: Path,
    embeddings_path: Path,
    meta_path: Path,
    index_path: Path,
) -> faiss.Index:
    print(f"Loading chunks: {chunks_path}")
    chunks = load_chunks(chunks_path)
    print(f"Chunks loaded: {len(chunks)}")

    print(f"Loading embeddings: {embeddings_path}")
    embeddings = load_embeddings(embeddings_path)
    print(f"Embeddings shape: {embeddings.shape}")

    print("Verifying chunks/embeddings alignment...")
    meta = load_meta(meta_path)
    verify_alignment(chunks, embeddings, meta)

    embeddings = ensure_normalized(embeddings)
    index = build_index(embeddings)

    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))

    print("\nFAISS index built successfully.")
    print(f"Vectors : {index.ntotal}")
    print(f"Dim     : {index.d}")
    print(f"Saved   : {index_path.resolve()}")

    return index


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from RAG embeddings."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS,
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_EMBEDDINGS,
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INDEX,
    )

    args = parser.parse_args(argv)

    try:
        build(
            chunks_path=args.chunks,
            embeddings_path=args.embeddings,
            meta_path=args.meta,
            index_path=args.output,
        )
    except AlignmentError as error:
        raise SystemExit(f"ALIGNMENT ERROR: {error}")


if __name__ == "__main__":
    main()
