def reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60, limit=None):
    fused = {}
    for source_name, results in (("vector", vector_results), ("bm25", bm25_results)):
        seen_chunk_ids = set()
        for rank, item in enumerate(results, start=1):
            chunk_id = item["chunk_id"]
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            state = fused.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "rrf_score": 0.0,
                    "sources": [],
                    "rank_positions": {},
                },
            )
            state["rrf_score"] += 1.0 / (rrf_k + rank)
            if source_name not in state["sources"]:
                state["sources"].append(source_name)
            state["rank_positions"][source_name] = rank
    ordered = sorted(fused.values(), key=lambda x: (-x["rrf_score"], x["chunk_id"]))
    return ordered[:limit] if limit is not None else ordered


def hybrid_search(db_path, vector_results, bm25_results, limit=5, rrf_k=60):
    from app.indexing.chunk_store import get_chunk

    fused = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=rrf_k, limit=limit)
    hydrated = []
    for item in fused:
        chunk = get_chunk(db_path, item["chunk_id"])
        if chunk is None:
            continue
        hydrated.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "content": chunk["content"],
                "metadata_json": chunk["metadata_json"],
                "rrf_score": item["rrf_score"],
                "sources": item["sources"],
                "rank_positions": item["rank_positions"],
            }
        )
    return hydrated
