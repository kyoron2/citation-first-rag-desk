# Hybrid Search RRF Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 vector retrieval 与 BM25 最小实现之上，补上 RRF 融合与 hybrid_search 骨架，并保持 `chunk_store` 作为正文事实源。

**Architecture:** 新增 `app/retrieval/hybrid_retriever.py` 作为融合层。它接受两路候选结果，先做 Reciprocal Rank Fusion，再回 `chunk_store` 取正文与 metadata，返回可消费结果；现有 `bm25_index.py` 与 `retrievers.py` 保持各自职责，不把融合逻辑塞回索引层。

**Tech Stack:** Python 3.11, SQLite, Chroma, LangChain `Document`, pytest

---

## File Structure

- Create: `app/retrieval/hybrid_retriever.py`
  - 放 `reciprocal_rank_fusion()` 与 `hybrid_search()`
- Create: `tests/test_hybrid_retriever.py`
  - 覆盖 RRF 排序、单路为空、limit、生效、回查 chunk store、丢失 chunk 跳过
- Modify: `app/retrieval/retrievers.py`
  - 增加把 vector 搜索结果标准化为 `{"chunk_id", "score"}` 的辅助函数；保留现有 `retrieve()`
- Optional Modify: `app/retrieval/__init__.py`
  - 若目录为空且需要导出新模块再补；否则不动

### Task 1: 标准化 vector 检索结果

**Files:**
- Modify: `app/retrieval/retrievers.py`
- Test: `tests/test_hybrid_retriever.py`

- [ ] **Step 1: 写失败测试，验证 vector 结果可标准化为 chunk_id + score**

```python
def test_normalize_vector_results_extracts_chunk_id_and_score():
    from langchain_core.documents import Document
    from app.retrieval.retrievers import normalize_vector_results

    raw = [
        (Document(page_content="A", metadata={"chunk_id": "doc1::0000"}), 0.12),
        (Document(page_content="B", metadata={"chunk_id": "doc2::0000"}), 0.34),
    ]

    assert normalize_vector_results(raw) == [
        {"chunk_id": "doc1::0000", "score": 0.12},
        {"chunk_id": "doc2::0000", "score": 0.34},
    ]
```

- [ ] **Step 2: 跑单测确认红灯**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py::test_normalize_vector_results_extracts_chunk_id_and_score -q`
Expected: FAIL，提示 `normalize_vector_results` 不存在

- [ ] **Step 3: 写最小实现**

```python
def normalize_vector_results(results):
    normalized = []
    for doc, score in results:
        normalized.append({"chunk_id": doc.metadata["chunk_id"], "score": float(score)})
    return normalized
```

- [ ] **Step 4: 跑单测确认绿灯**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py::test_normalize_vector_results_extracts_chunk_id_and_score -q`
Expected: PASS

### Task 2: 实现 RRF 纯函数

**Files:**
- Create: `app/retrieval/hybrid_retriever.py`
- Test: `tests/test_hybrid_retriever.py`

- [ ] **Step 1: 写失败测试，验证 overlap 结果会被提升**

```python
def test_rrf_boosts_overlap_chunks():
    from app.retrieval.hybrid_retriever import reciprocal_rank_fusion

    vector_results = [
        {"chunk_id": "a", "score": 0.1},
        {"chunk_id": "b", "score": 0.2},
    ]
    bm25_results = [
        {"chunk_id": "b", "score": 5.0},
        {"chunk_id": "c", "score": 4.0},
    ]

    results = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60)

    assert results[0]["chunk_id"] == "b"
    assert results[0]["sources"] == ["vector", "bm25"]
    assert results[0]["rank_positions"] == {"vector": 2, "bm25": 1}
```

- [ ] **Step 2: 跑单测确认红灯**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py::test_rrf_boosts_overlap_chunks -q`
Expected: FAIL，提示 `app.retrieval.hybrid_retriever` 不存在

- [ ] **Step 3: 写最小实现**

```python
def reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60, limit=None):
    fused = {}
    for source_name, results in (("vector", vector_results), ("bm25", bm25_results)):
        for rank, item in enumerate(results, start=1):
            chunk_id = item["chunk_id"]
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
```

- [ ] **Step 4: 补第二个失败测试，验证单路为空和 limit 行为**

```python
def test_rrf_handles_single_source_and_limit():
    from app.retrieval.hybrid_retriever import reciprocal_rank_fusion

    results = reciprocal_rank_fusion(
        vector_results=[
            {"chunk_id": "a", "score": 0.1},
            {"chunk_id": "b", "score": 0.2},
        ],
        bm25_results=[],
        limit=1,
    )

    assert [item["chunk_id"] for item in results] == ["a"]
    assert results[0]["sources"] == ["vector"]
    assert results[0]["rank_positions"] == {"vector": 1}
```

- [ ] **Step 5: 跑上述两个测试，保持绿灯**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py::test_rrf_boosts_overlap_chunks tests/test_hybrid_retriever.py::test_rrf_handles_single_source_and_limit -q`
Expected: PASS

### Task 3: 实现 hybrid_search 骨架

**Files:**
- Create: `app/retrieval/hybrid_retriever.py`
- Test: `tests/test_hybrid_retriever.py`

- [ ] **Step 1: 写失败测试，验证 hybrid_search 能回 chunk store 取正文**

```python
def test_hybrid_search_fetches_content_from_chunk_store(tmp_path):
    from app.indexing.chunk_store import init_schema, upsert_chunks
    from app.retrieval.hybrid_retriever import hybrid_search

    db_path = tmp_path / "chunks.db"
    init_schema(db_path)
    upsert_chunks(
        db_path,
        [{
            "chunk_id": "doc1::a::0000",
            "document_id": "doc1::a",
            "chunk_index": 0,
            "content": "chunk body",
            "metadata_json": "{}",
        }],
    )

    results = hybrid_search(
        db_path=db_path,
        vector_results=[{"chunk_id": "doc1::a::0000", "score": 0.1}],
        bm25_results=[],
        limit=5,
    )

    assert results[0]["chunk_id"] == "doc1::a::0000"
    assert results[0]["document_id"] == "doc1::a"
    assert results[0]["content"] == "chunk body"
    assert results[0]["sources"] == ["vector"]
```

- [ ] **Step 2: 跑单测确认红灯**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py::test_hybrid_search_fetches_content_from_chunk_store -q`
Expected: FAIL，提示 `hybrid_search` 不存在

- [ ] **Step 3: 写最小实现**

```python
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
```

- [ ] **Step 4: 补第二个失败测试，验证缺失 chunk_id 会被跳过**

```python
def test_hybrid_search_skips_missing_chunks(tmp_path):
    from app.indexing.chunk_store import init_schema
    from app.retrieval.hybrid_retriever import hybrid_search

    db_path = tmp_path / "chunks.db"
    init_schema(db_path)

    results = hybrid_search(
        db_path=db_path,
        vector_results=[{"chunk_id": "missing", "score": 0.1}],
        bm25_results=[],
        limit=5,
    )

    assert results == []
```

- [ ] **Step 5: 跑 `tests/test_hybrid_retriever.py` 全部通过**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py -q`
Expected: PASS

### Task 4: 回归现有索引测试

**Files:**
- Test: `tests/test_hybrid_retriever.py`
- Test: `tests/test_bm25_index.py`
- Test: `tests/test_chunk_store.py`
- Test: `tests/test_ingest.py`

- [ ] **Step 1: 跑回归测试，确认新增融合层没破坏现有实现**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m pytest tests/test_hybrid_retriever.py tests/test_bm25_index.py tests/test_chunk_store.py tests/test_ingest.py -q`
Expected: 全绿

- [ ] **Step 2: 检查代码可导入**

Run: `PYTHONDONTWRITEBYTECODE=1 /home/devbox/project/.venv/bin/python -m py_compile app/retrieval/hybrid_retriever.py app/retrieval/retrievers.py`
Expected: 无输出
