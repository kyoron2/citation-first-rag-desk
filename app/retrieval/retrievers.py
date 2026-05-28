"""检索入口 — 统一向量搜索和混合搜索的调用接口。"""
import json
from typing import Any

from langchain_core.documents import Document


def normalize_vector_results(
    results: list[tuple[Document, float]],
) -> list[dict[str, Any]]:
    """将 LangChain 向量搜索结果标准化为统一格式。

    Args:
        results: LangChain similarity_search_with_score 的返回值，
                 每个元素是 (Document, float) 元组。

    Returns:
        标准化后的列表，每个元素为 {"chunk_id": str, "score": float}。
    """
    normalized = []
    for doc, score in results:
        normalized.append({
            "chunk_id": doc.metadata["chunk_id"],
            "score": float(score),
        })
    return normalized


def _build_document_from_hybrid_result(
    item: dict[str, Any],
) -> tuple[Document, float]:
    """将混合搜索结果转换为 LangChain Document 对象。

    Args:
        item: hybrid_search 返回的字典，包含 content、metadata_json、
              rrf_score、sources、rank_positions 等字段。

    Returns:
        (Document, rrf_score) 元组。
    """
    metadata = json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
    metadata["retrieval_sources"] = item["sources"]
    metadata["retrieval_rank_positions"] = item["rank_positions"]
    metadata["retrieval_score"] = item["rrf_score"]
    doc = Document(page_content=item["content"], metadata=metadata)
    return doc, float(item["rrf_score"])


def retrieve(query: str, k: int = 5) -> list[tuple[Document, float]]:
    """执行混合检索：向量搜索 + BM25 搜索 → RRF 融合 → 返回 top_k 结果。

    如果 chunk store 不存在或混合搜索无结果，降级为纯向量搜索。

    Args:
        query: 搜索问题。
        k: 返回的 chunk 数量。

    Returns:
        (Document, score) 元组列表，按相关性降序排列。
    """
    from app.config import get_settings
    from app.indexing.bm25_index import build_bm25_index
    from app.indexing.bm25_index import load_bm25_index
    from app.indexing.bm25_index import search_bm25
    from app.indexing.vector_store import get_vector_store
    from app.retrieval.hybrid_retriever import hybrid_search

    # 取多一些候选，给 RRF 融合留余量
    candidate_k = max(k, 10)

    # 第一路：向量搜索（语义相似度）
    store = get_vector_store()
    vector_raw = store.similarity_search_with_score(query, k=candidate_k)

    # 检查 chunk store 是否存在，不存在则降级为纯向量搜索
    settings = get_settings()
    db_path = settings.index_dir / "chunks.db"
    if not db_path.exists():
        return vector_raw[:k]

    # 标准化向量搜索结果
    vector_results = normalize_vector_results(vector_raw)

    # 第二路：BM25 全文搜索（关键词匹配）
    bm25_results: list[dict[str, Any]] = []
    bm25_index_path = settings.index_dir / "bm25_index.pkl"
    try:
        # BM25 索引不存在时自动构建
        if not bm25_index_path.exists():
            build_bm25_index(db_path, bm25_index_path)
        if bm25_index_path.exists():
            bm25_index = load_bm25_index(bm25_index_path)
            bm25_results = search_bm25(bm25_index, query, k=candidate_k)
    except FileNotFoundError:
        bm25_results = []

    # RRF 融合两路结果
    hybrid_results = hybrid_search(
        db_path=db_path,
        vector_results=vector_results,
        bm25_results=bm25_results,
        limit=k,
    )

    # 混合搜索无结果时，降级为纯向量搜索
    if not hybrid_results:
        return vector_raw[:k]

    # 将混合搜索结果转换为 LangChain Document 对象
    return [_build_document_from_hybrid_result(item) for item in hybrid_results]


def build_debug_snapshot(
    query: str,
    k: int = 5,
    *,
    store: Any | None = None,
    db_path: Any | None = None,
    bm25_index_path: Any | None = None,
    build_index_fn: Any | None = None,
    load_index_fn: Any | None = None,
    search_bm25_fn: Any | None = None,
    hybrid_search_fn: Any | None = None,
) -> dict[str, Any]:
    """构建调试面板所需的三路检索快照。"""
    from app.config import get_settings
    from app.indexing.bm25_index import build_bm25_index
    from app.indexing.bm25_index import load_bm25_index
    from app.indexing.bm25_index import search_bm25
    from app.indexing.vector_store import get_vector_store
    from app.retrieval.hybrid_retriever import hybrid_search

    settings = get_settings()
    store = store or get_vector_store()
    db_path = db_path or (settings.index_dir / "chunks.db")
    bm25_index_path = bm25_index_path or (settings.index_dir / "bm25_index.pkl")
    build_index_fn = build_index_fn or build_bm25_index
    load_index_fn = load_index_fn or load_bm25_index
    search_bm25_fn = search_bm25_fn or search_bm25
    hybrid_search_fn = hybrid_search_fn or hybrid_search

    candidate_k = max(k, 10)
    vector_raw = store.similarity_search_with_score(query, k=candidate_k)
    vector_top = vector_raw[:k]

    if not db_path.exists():
        return {"query": query, "vector": vector_top, "bm25": [], "hybrid": vector_top}

    vector_results = normalize_vector_results(vector_raw)
    bm25_results: list[dict[str, Any]] = []
    try:
        if not bm25_index_path.exists():
            build_index_fn(db_path, bm25_index_path)
        if bm25_index_path.exists():
            bm25_index = load_index_fn(bm25_index_path)
            bm25_results = search_bm25_fn(bm25_index, query, k=candidate_k)
    except FileNotFoundError:
        bm25_results = []

    hybrid_results = hybrid_search_fn(
        db_path=db_path,
        vector_results=vector_results,
        bm25_results=bm25_results,
        limit=k,
    )
    hybrid_docs = [_build_document_from_hybrid_result(item) for item in hybrid_results]
    if not hybrid_docs:
        hybrid_docs = vector_top

    return {
        "query": query,
        "vector": vector_top,
        "bm25": bm25_results[:k],
        "hybrid": hybrid_docs,
    }


if __name__ == "__main__":
    results = retrieve("什么是 RunnableConfig", k=5)
    for doc, score in results:
        print(type(doc.metadata))
        print(f"score={score:.4f} | {doc.metadata['chunk_id']} | section={doc.metadata['section']}")
        print(f"  preview: {doc.page_content[:80]!r}")
        print()
