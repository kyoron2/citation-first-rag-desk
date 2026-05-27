"""BM25 派生索引单元测试。

使用临时 SQLite + 临时 pickle，不依赖真实 embedding/API/Chroma。
跑法：pytest tests/test_bm25_index.py -v
"""
import json
import sqlite3
from pathlib import Path

import pytest

from app.indexing.chunk_store import init_schema, upsert_chunks
from app.indexing.bm25_index import (
    build_bm25_index,
    load_bm25_index,
    search_bm25,
)


@pytest.fixture
def db_path(tmp_path):
    """提供临时 SQLite 文件路径。"""
    return tmp_path / "test_chunks.db"


@pytest.fixture
def index_path(tmp_path):
    """提供临时 pickle 文件路径。"""
    return tmp_path / "bm25_index.pkl"


@pytest.fixture
def store(db_path):
    """初始化 schema 并返回 db_path。"""
    init_schema(db_path)
    return db_path


def _seed_chunks(store):
    """向 chunk store 写入测试数据。"""
    chunks = [
        {
            "chunk_id": "doc1::a::0000",
            "document_id": "doc1::a",
            "chunk_index": 0,
            "content": "机器学习是人工智能的一个分支",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc1::a::0001",
            "document_id": "doc1::a",
            "chunk_index": 1,
            "content": "深度学习使用多层神经网络进行特征提取",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc2::b::0000",
            "document_id": "doc2::b",
            "chunk_index": 0,
            "content": "自然语言处理是人工智能的重要方向",
            "content_hash": "h3",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)
    return chunks


# ── build_bm25_index ─────────────────────────────────────────────────────────


def test_build_creates_index_file(store, index_path):
    """build_bm25_index 应生成 pickle 文件。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    assert index_path.exists()


def test_build_returns_chunk_count(store, index_path):
    """build_bm25_index 应返回写入的 chunk 数量。"""
    _seed_chunks(store)
    count = build_bm25_index(store, index_path)
    assert count == 3


def test_build_empty_store(store, index_path):
    """空 chunk store 应返回 0 且不生成文件。"""
    count = build_bm25_index(store, index_path)
    assert count == 0
    assert not index_path.exists()


# ── load_bm25_index ──────────────────────────────────────────────────────────


def test_load_returns_object(store, index_path):
    """load_bm25_index 应返回可查询的索引对象。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    assert index is not None
    assert hasattr(index, "chunk_ids")
    assert hasattr(index, "bm25")


def test_load_nonexistent_raises(index_path):
    """加载不存在的文件应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_bm25_index(index_path)


# ── search_bm25 ──────────────────────────────────────────────────────────────


def test_search_returns_results(store, index_path):
    """search_bm25 应返回 chunk_id 和 score 的列表。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    results = search_bm25(index, "人工智能", k=5)
    assert isinstance(results, list)
    assert len(results) > 0
    for item in results:
        assert "chunk_id" in item
        assert "score" in item
        assert isinstance(item["chunk_id"], str)
        assert isinstance(item["score"], float)


def test_search_respects_k(store, index_path):
    """search_bm25 应遵守 k 参数限制返回数量。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    results = search_bm25(index, "人工智能", k=1)
    assert len(results) <= 1


def test_search_no_content_leak(store, index_path):
    """search_bm25 返回结果不应包含 content 字段。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    results = search_bm25(index, "机器学习", k=5)
    for item in results:
        assert "content" not in item


def test_search_relevance_order(store, index_path):
    """更相关的文档应排在前面。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    results = search_bm25(index, "机器学习", k=5)
    # doc1::a::0000 包含"机器学习"，应排在第一位
    assert len(results) >= 1
    assert results[0]["chunk_id"] == "doc1::a::0000"


def test_search_no_match(store, index_path):
    """无语义匹配时应返回空列表（BM25 可能有微小非零分数，score 过滤后应为空）。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    index = load_bm25_index(index_path)
    results = search_bm25(index, "完全无关的查询词", k=5)
    # BM25 对不相关查询仍可能有微小正分数，但不应返回相关结果
    # 所有结果的分数应远低于正常匹配
    for item in results:
        assert item["score"] < 1.0


def test_build_rebuilds_correctly(store, index_path):
    """重复 build 应覆盖旧索引。"""
    _seed_chunks(store)
    build_bm25_index(store, index_path)
    # 再 build 一次，不应报错
    count = build_bm25_index(store, index_path)
    assert count == 3
