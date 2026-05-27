"""Canonical Chunk Store 单元测试。

使用临时 SQLite 文件，不依赖真实 embedding/API/Chroma。
跑法：pytest tests/test_chunk_store.py -v
"""
import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from app.indexing.chunk_store import (
    init_schema,
    upsert_chunks,
    get_chunk,
    list_active_chunks,
    soft_delete_document,
    get_stats,
)


@pytest.fixture
def db_path(tmp_path):
    """提供临时 SQLite 文件路径。"""
    return tmp_path / "test_chunks.db"


@pytest.fixture
def store(db_path):
    """初始化 schema 并返回连接。"""
    init_schema(db_path)
    return db_path


# ── init_schema ──────────────────────────────────────────────────────────────


def test_init_schema_creates_table(store):
    """init_schema 应创建 chunks 表。"""
    conn = sqlite3.connect(str(store))
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
    )
    assert cursor.fetchone() is not None
    conn.close()


def test_init_schema_creates_required_columns(store):
    """chunks 表应包含所有必需列。"""
    conn = sqlite3.connect(str(store))
    cursor = conn.execute("PRAGMA table_info(chunks)")
    columns = {row[1] for row in cursor.fetchall()}
    required = {
        "chunk_id",
        "document_id",
        "chunk_index",
        "content",
        "content_hash",
        "metadata_json",
        "created_at",
        "updated_at",
        "deleted_at",
    }
    assert required.issubset(columns), f"缺少列: {required - columns}"
    conn.close()


def test_init_schema_idempotent(store):
    """重复调用 init_schema 不应报错。"""
    init_schema(store)  # 第二次调用
    conn = sqlite3.connect(str(store))
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
    )
    assert cursor.fetchone() is not None
    conn.close()


# ── upsert_chunks ────────────────────────────────────────────────────────────


def test_upsert_chunks_inserts(store):
    """upsert_chunks 应插入新 chunk。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "第一段内容",
            "content_hash": "hash1",
            "metadata_json": json.dumps({"section": "## 介绍"}),
        },
        {
            "chunk_id": "doc1.md::aaaa::0001",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 1,
            "content": "第二段内容",
            "content_hash": "hash2",
            "metadata_json": json.dumps({"section": "## 详情"}),
        },
    ]
    count = upsert_chunks(store, chunks)
    assert count == 2

    conn = sqlite3.connect(str(store))
    cursor = conn.execute("SELECT COUNT(*) FROM chunks WHERE deleted_at IS NULL")
    assert cursor.fetchone()[0] == 2
    conn.close()


def test_upsert_chunks_updates_on_conflict(store):
    """重复 chunk_id 应更新而非插入新行。"""
    chunk_v1 = {
        "chunk_id": "doc1.md::aaaa::0000",
        "document_id": "doc1.md::aaaa",
        "chunk_index": 0,
        "content": "旧内容",
        "content_hash": "old_hash",
        "metadata_json": "{}",
    }
    upsert_chunks(store, [chunk_v1])

    chunk_v2 = {
        "chunk_id": "doc1.md::aaaa::0000",
        "document_id": "doc1.md::aaaa",
        "chunk_index": 0,
        "content": "新内容",
        "content_hash": "new_hash",
        "metadata_json": "{}",
    }
    upsert_chunks(store, [chunk_v2])

    conn = sqlite3.connect(str(store))
    cursor = conn.execute(
        "SELECT content, content_hash FROM chunks WHERE chunk_id = ?",
        ("doc1.md::aaaa::0000",),
    )
    row = cursor.fetchone()
    assert row[0] == "新内容"
    assert row[1] == "new_hash"
    conn.close()


def test_upsert_chunks_empty_list(store):
    """空列表应返回 0。"""
    assert upsert_chunks(store, []) == 0


# ── get_chunk ────────────────────────────────────────────────────────────────


def test_get_chunk_returns_chunk(store):
    """get_chunk 应返回指定 chunk 的完整数据。"""
    chunk = {
        "chunk_id": "doc1.md::aaaa::0000",
        "document_id": "doc1.md::aaaa",
        "chunk_index": 0,
        "content": "测试内容",
        "content_hash": "hash123",
        "metadata_json": json.dumps({"section": "## 测试"}),
    }
    upsert_chunks(store, [chunk])

    result = get_chunk(store, "doc1.md::aaaa::0000")
    assert result is not None
    assert result["chunk_id"] == "doc1.md::aaaa::0000"
    assert result["document_id"] == "doc1.md::aaaa"
    assert result["content"] == "测试内容"
    assert result["content_hash"] == "hash123"
    assert json.loads(result["metadata_json"]) == {"section": "## 测试"}


def test_get_chunk_returns_none_for_missing(store):
    """不存在的 chunk_id 应返回 None。"""
    result = get_chunk(store, "nonexistent::0000")
    assert result is None


def test_get_chunk_excludes_soft_deleted(store):
    """已软删除的 chunk 不应被 get_chunk 返回。"""
    chunk = {
        "chunk_id": "doc1.md::aaaa::0000",
        "document_id": "doc1.md::aaaa",
        "chunk_index": 0,
        "content": "内容",
        "content_hash": "hash",
        "metadata_json": "{}",
    }
    upsert_chunks(store, [chunk])
    soft_delete_document(store, "doc1.md::aaaa")

    result = get_chunk(store, "doc1.md::aaaa::0000")
    assert result is None


# ── list_active_chunks ───────────────────────────────────────────────────────


def test_list_active_chunks_returns_all(store):
    """list_active_chunks 应返回所有未删除的 chunk。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "内容1",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc1.md::aaaa::0001",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 1,
            "content": "内容2",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)

    result = list_active_chunks(store)
    assert len(result) == 2
    assert all(r["deleted_at"] is None for r in result)


def test_list_active_chunks_excludes_deleted(store):
    """已软删除的 chunk 不应出现在结果中。"""
    chunks_doc1 = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "doc1内容",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
    ]
    chunks_doc2 = [
        {
            "chunk_id": "doc2.md::bbbb::0000",
            "document_id": "doc2.md::bbbb",
            "chunk_index": 0,
            "content": "doc2内容",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks_doc1)
    upsert_chunks(store, chunks_doc2)
    soft_delete_document(store, "doc1.md::aaaa")

    result = list_active_chunks(store)
    assert len(result) == 1
    assert result[0]["document_id"] == "doc2.md::bbbb"


def test_list_active_chunks_filter_by_document_id(store):
    """list_active_chunks 支持按 document_id 过滤。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "doc1",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc2.md::bbbb::0000",
            "document_id": "doc2.md::bbbb",
            "chunk_index": 0,
            "content": "doc2",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)

    result = list_active_chunks(store, document_id="doc1.md::aaaa")
    assert len(result) == 1
    assert result[0]["document_id"] == "doc1.md::aaaa"


# ── soft_delete_document ─────────────────────────────────────────────────────


def test_soft_delete_document_marks_deleted(store):
    """soft_delete_document 应设置 deleted_at，不物理删除。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "内容",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)

    count = soft_delete_document(store, "doc1.md::aaaa")
    assert count == 1

    conn = sqlite3.connect(str(store))
    cursor = conn.execute(
        "SELECT deleted_at FROM chunks WHERE chunk_id = ?",
        ("doc1.md::aaaa::0000",),
    )
    row = cursor.fetchone()
    assert row[0] is not None
    conn.close()


def test_soft_delete_document_returns_zero_for_unknown(store):
    """对不存在的 document_id 调用应返回 0。"""
    count = soft_delete_document(store, "nonexistent::xxxx")
    assert count == 0


def test_soft_delete_document_only_affects_target(store):
    """soft_delete_document 只影响目标文档的 chunk。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "doc1",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc2.md::bbbb::0000",
            "document_id": "doc2.md::bbbb",
            "chunk_index": 0,
            "content": "doc2",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)
    soft_delete_document(store, "doc1.md::aaaa")

    conn = sqlite3.connect(str(store))
    cursor = conn.execute(
        "SELECT deleted_at FROM chunks WHERE document_id = ?",
        ("doc2.md::bbbb",),
    )
    row = cursor.fetchone()
    assert row[0] is None
    conn.close()


# ── get_stats ────────────────────────────────────────────────────────────────


def test_get_stats_returns_correct_counts(store):
    """get_stats 应返回正确的统计信息。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "内容1",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc1.md::aaaa::0001",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 1,
            "content": "内容2",
            "content_hash": "h2",
            "metadata_json": "{}",
        },
        {
            "chunk_id": "doc2.md::bbbb::0000",
            "document_id": "doc2.md::bbbb",
            "chunk_index": 0,
            "content": "内容3",
            "content_hash": "h3",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)

    stats = get_stats(store)
    assert stats["total_chunks"] == 3
    assert stats["active_chunks"] == 3
    assert stats["deleted_chunks"] == 0
    assert stats["document_count"] == 2


def test_get_stats_counts_deleted(store):
    """get_stats 应分别统计 active 和 deleted chunk 数。"""
    chunks = [
        {
            "chunk_id": "doc1.md::aaaa::0000",
            "document_id": "doc1.md::aaaa",
            "chunk_index": 0,
            "content": "内容",
            "content_hash": "h1",
            "metadata_json": "{}",
        },
    ]
    upsert_chunks(store, chunks)
    soft_delete_document(store, "doc1.md::aaaa")

    stats = get_stats(store)
    assert stats["total_chunks"] == 1
    assert stats["active_chunks"] == 0
    assert stats["deleted_chunks"] == 1
    assert stats["document_count"] == 0


def test_get_stats_empty_db(store):
    """空数据库应返回全零统计。"""
    stats = get_stats(store)
    assert stats["total_chunks"] == 0
    assert stats["active_chunks"] == 0
    assert stats["deleted_chunks"] == 0
    assert stats["document_count"] == 0
