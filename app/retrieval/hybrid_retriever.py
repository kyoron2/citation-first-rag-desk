"""Hybrid Search 融合层 — 将向量搜索和 BM25 搜索结果通过 RRF 算法合并为统一排名。

RRF (Reciprocal Rank Fusion) 核心思想：
  对于每个文档，得分 = 所有搜索来源的 1/(k + rank) 之和。
  k=60 是经验常数，控制排名靠后结果的得分衰减速度。
  排名越靠前（rank 越小），得分越高。
  如果一个文档同时出现在两路搜索中，分数会叠加，排在更前面。
"""
from pathlib import Path
from typing import Any


def reciprocal_rank_fusion(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """将两组搜索结果（向量搜索 + BM25 关键词搜索）融合为一个统一排名。

    Args:
        vector_results: 向量搜索结果，每个元素格式为 {"chunk_id": str, "score": float}。
        bm25_results: BM25 搜索结果，格式同上。
        rrf_k: RRF 公式中的平滑参数，值越大各排名间分数差异越小，默认 60。
        limit: 返回结果数量上限，None 表示返回全部。

    Returns:
        按融合得分降序排列的结果列表，每个元素包含：
        - chunk_id: 文档切片 ID
        - rrf_score: RRF 融合得分
        - sources: 召回来源列表，如 ["vector", "bm25"]
        - rank_positions: 在各来源中的排名，如 {"vector": 2, "bm25": 1}
    """
    # 融合结果字典，key 是 chunk_id，value 是该 chunk 的合并状态
    fused_chunks: dict[str, dict[str, Any]] = {}

    # 分别处理两组搜索结果
    search_sources = [
        ("vector", vector_results),
        ("bm25", bm25_results),
    ]

    for source_name, results in search_sources:
        _merge_one_source(fused_chunks, source_name, results, rrf_k)

    # 按融合得分降序排序；得分相同时按 chunk_id 字典序排列（保证稳定排序）
    sorted_chunks = sorted(
        fused_chunks.values(),
        key=lambda chunk: (-chunk["rrf_score"], chunk["chunk_id"]),
    )

    # 按 limit 截断返回
    if limit is not None:
        return sorted_chunks[:limit]
    else:
        return sorted_chunks


def _merge_one_source(
    fused_chunks: dict[str, dict[str, Any]],
    source_name: str,
    results: list[dict[str, Any]],
    rrf_k: int,
) -> None:
    """将一路搜索结果合并到融合字典中。

    对 results 中的每个 chunk，累加其 RRF 得分：1 / (k + rank)。
    rank 从 1 开始，越靠前排名越高，得分越大。

    Args:
        fused_chunks: 融合结果字典，会被原地修改。
        source_name: 搜索来源名称，如 "vector" 或 "bm25"。
        results: 搜索结果列表，每个元素格式为 {"chunk_id": str, "score": float}。
        rrf_k: RRF 公式中的平滑参数。
    """
    # 记录当前来源已处理过的 chunk_id，防止同一路内重复计算
    seen_ids: set[str] = set()

    for rank, item in enumerate(results, start=1):
        chunk_id = item["chunk_id"]

        # 同一路内同一个 chunk 只算第一次出现的排名
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)

        # 如果是第一次见到这个 chunk，创建初始记录
        if chunk_id not in fused_chunks:
            fused_chunks[chunk_id] = {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "sources": [],
                "rank_positions": {},
            }

        chunk_state = fused_chunks[chunk_id]

        # 累加 RRF 得分：排名越靠前，得分越高
        chunk_state["rrf_score"] += 1.0 / (rrf_k + rank)

        # 记录这个 chunk 来自哪些搜索来源
        if source_name not in chunk_state["sources"]:
            chunk_state["sources"].append(source_name)

        # 记录在当前来源中的排名
        chunk_state["rank_positions"][source_name] = rank


def hybrid_search(
    db_path: Path,
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    limit: int = 5,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """执行混合搜索：先 RRF 融合排名，再回 chunk store 获取完整内容。

    Args:
        db_path: SQLite chunk store 数据库路径。
        vector_results: 向量搜索结果。
        bm25_results: BM25 搜索结果。
        limit: 返回结果数量上限。
        rrf_k: RRF 公式中的平滑参数。

    Returns:
        融合后的结果列表，包含完整的 chunk 内容和 metadata。
    """
    from app.indexing.chunk_store import get_chunk

    # 第一步：RRF 融合两路搜索结果，得到排序后的 chunk_id 列表
    fused = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=rrf_k, limit=limit)

    # 第二步：回 chunk store 获取每个 chunk 的完整正文和 metadata
    hydrated = []
    for item in fused:
        chunk = get_chunk(db_path, item["chunk_id"])

        # chunk 可能已被删除，跳过
        if chunk is None:
            continue

        hydrated.append({
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "content": chunk["content"],
            "metadata_json": chunk["metadata_json"],
            "rrf_score": item["rrf_score"],
            "sources": item["sources"],
            "rank_positions": item["rank_positions"],
        })

    return hydrated
