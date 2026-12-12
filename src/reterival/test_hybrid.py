from src.reterival.test_dense import load_dense_components, dense_search
from src.reterival.sparse_retriever import BM25Retriever
from src.reterival.rrf import (
    reciprocal_rank_fusion,
    display_hybrid_results,
)

QUERY = "هل Select ERP بيدعم مخازن كتير؟"
TOP_K = 5


def show_stage(title, results, score_field):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    for rank, item in enumerate(results, start=1):
        metadata = item.get("metadata", {})
        chunk_id = (
            metadata.get("chunk_id")
            or item.get("chunk_id")
            or metadata.get("chunk_uid")
            or item.get("chunk_uid")
            or "UNKNOWN"
        )
        content = (
            item.get("content")
            or item.get("page_content")
            or item.get("index_text")
            or ""
        )

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk_id}")
        print(f"{score_field}: {item.get(score_field, 'N/A')}")
        print(f"Content: {content[:400]}")


def main():
    print(f"\nQuery: {QUERY}")

    chunks, model, index = load_dense_components()

    # تحميل Sparse retriever
    sparse = BM25Retriever.from_file(
        "Data/processed/chunks.json"
    )

    # 1. Dense
    dense_results = dense_search(
        query=QUERY,
        chunks=chunks,
        model=model,
        index=index,
        top_k=TOP_K,
    )

    # 2. Sparse
    sparse_results = sparse.search(
        query=QUERY,
        top_k=TOP_K,
    )

    show_stage("1) DENSE RESULTS", dense_results, "score")
    show_stage("2) SPARSE RESULTS", sparse_results, "_bm25_score")

    # 3. Hybrid = RRF(Dense, Sparse)
    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=60,
    )[:TOP_K]

    display_hybrid_results(hybrid_results)


if __name__ == "__main__":
    main()
