import json

from langchain_core.documents import Document


def normalize_vector_results(results: list[tuple[Document, float]]) -> list[dict]:
    normalized = []
    for doc, score in results:
        normalized.append({"chunk_id": doc.metadata["chunk_id"], "score": float(score)})
    return normalized


def _build_document_from_hybrid_result(item: dict) -> tuple[Document, float]:
    metadata = json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
    metadata["retrieval_sources"] = item["sources"]
    metadata["retrieval_rank_positions"] = item["rank_positions"]
    metadata["retrieval_score"] = item["rrf_score"]
    doc = Document(page_content=item["content"], metadata=metadata)
    return doc, float(item["rrf_score"])


def retrieve(query: str, k: int = 5) -> list[tuple[Document, float]]:
    from app.config import get_settings
    from app.indexing.bm25_index import build_bm25_index
    from app.indexing.bm25_index import load_bm25_index
    from app.indexing.bm25_index import search_bm25
    from app.indexing.vector_store import get_vector_store
    from app.retrieval.hybrid_retriever import hybrid_search

    store = get_vector_store()
    candidate_k = max(k, 10)
    vector_raw = store.similarity_search_with_score(query, k=candidate_k)
    settings = get_settings()
    db_path = settings.index_dir / "chunks.db"
    bm25_index_path = settings.index_dir / "bm25_index.pkl"

    if not db_path.exists():
        return vector_raw[:k]

    vector_results = normalize_vector_results(vector_raw)
    bm25_results = []

    try:
        if not bm25_index_path.exists():
            build_bm25_index(db_path, bm25_index_path)
        if bm25_index_path.exists():
            bm25_index = load_bm25_index(bm25_index_path)
            bm25_results = search_bm25(bm25_index, query, k=candidate_k)
    except FileNotFoundError:
        bm25_results = []

    hybrid_results = hybrid_search(
        db_path=db_path,
        vector_results=vector_results,
        bm25_results=bm25_results,
        limit=k,
    )
    if not hybrid_results:
        return vector_raw[:k]
    return [_build_document_from_hybrid_result(item) for item in hybrid_results]


if __name__ == "__main__":
    results = retrieve("什么是 RunnableConfig", k=5)
    for doc, score in results:
        print(type(doc.metadata))
        print(f"score={score:.4f} | {doc.metadata['chunk_id']} | section={doc.metadata['section']}")
        print(f"  preview: {doc.page_content[:80]!r}")
        print()