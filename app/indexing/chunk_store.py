"""Canonical Chunk Store — SQLite 实现。

提供文档切片的持久化存储，作为 Chroma 向量库的上游数据源。
默认数据库路径来自 settings.index_dir / 'chunks.db'，API 支持传入 db_path 方便测试。
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def _connect(db_path: Path) -> sqlite3.Connection:
    """创建 SQLite 连接，启用 WAL 模式。"""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_parent(db_path: Path) -> None:
    """确保 db_path 的父目录存在。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)


def _ensure_legacy_columns(conn: sqlite3.Connection) -> None:
    """兼容旧版 chunks 表结构，补齐新代码依赖的列。"""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    changed = False

    if "metadata_json" not in columns:
        conn.execute("ALTER TABLE chunks ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}' ")
        changed = True

        legacy_fields = [name for name in ("source_path", "section", "loader_type") if name in columns]
        if legacy_fields:
            rows = conn.execute(
                "SELECT chunk_id, document_id, " + ", ".join(legacy_fields) + " FROM chunks"
            ).fetchall()
            for row in rows:
                metadata = {"chunk_id": row[0], "document_id": row[1]}
                for index, field_name in enumerate(legacy_fields, start=2):
                    value = row[index]
                    if value:
                        metadata[field_name] = value
                conn.execute(
                    "UPDATE chunks SET metadata_json = ? WHERE chunk_id = ?",
                    (json.dumps(metadata, ensure_ascii=False), row[0]),
                )

    if "deleted_at" not in columns:
        conn.execute("ALTER TABLE chunks ADD COLUMN deleted_at TEXT")
        changed = True

    if changed:
        conn.commit()


def init_schema(db_path: Optional[Path] = None) -> None:
    """初始化 chunks 表结构。如果已存在则跳过。

    Args:
        db_path: SQLite 数据库文件路径。为 None 时使用 settings.index_dir / 'chunks.db'。
    """
    if db_path is None:
        from app.config import get_settings
        settings = get_settings()
        db_path = settings.index_dir / "chunks.db"

    _ensure_parent(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id      TEXT PRIMARY KEY,
                document_id   TEXT NOT NULL,
                chunk_index   INTEGER NOT NULL,
                content       TEXT NOT NULL,
                content_hash  TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL,
                deleted_at    TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks(document_id)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_deleted_at
            ON chunks(deleted_at)
        """)
        _ensure_legacy_columns(conn)
        conn.commit()
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def upsert_chunks(
    db_path: Path,
    chunks: list[dict],
) -> int:
    """插入或更新 chunk 列表。返回写入数量。

    每个 chunk 字典需包含:
        chunk_id, document_id, chunk_index, content, content_hash(可选), metadata_json(可选)

    Args:
        db_path: SQLite 数据库文件路径。
        chunks: chunk 字典列表。
    """
    if not chunks:
        return 0

    now = _now_iso()
    conn = _connect(db_path)
    try:
        _ensure_legacy_columns(conn)
        for chunk in chunks:
            content = chunk["content"]
            c_hash = chunk.get("content_hash") or _content_hash(content)
            meta_json = chunk.get("metadata_json") or "{}"

            conn.execute("""
                INSERT INTO chunks
                    (chunk_id, document_id, chunk_index, content, content_hash,
                     metadata_json, created_at, updated_at, deleted_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    content       = excluded.content,
                    content_hash  = excluded.content_hash,
                    metadata_json = excluded.metadata_json,
                    updated_at    = excluded.updated_at,
                    deleted_at    = NULL
            """, (
                chunk["chunk_id"],
                chunk["document_id"],
                chunk["chunk_index"],
                content,
                c_hash,
                meta_json,
                now,
                now,
            ))
        conn.commit()
        return len(chunks)
    finally:
        conn.close()


def get_chunk(
    db_path: Path,
    chunk_id: str,
) -> Optional[dict]:
    """获取单个 chunk（排除已软删除的）。不存在返回 None。"""
    conn = _connect(db_path)
    try:
        _ensure_legacy_columns(conn)
        cursor = conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ? AND deleted_at IS NULL",
            (chunk_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def list_active_chunks(
    db_path: Path,
    document_id: Optional[str] = None,
) -> list[dict]:
    """列出所有未删除的 chunk。可按 document_id 过滤。"""
    conn = _connect(db_path)
    try:
        _ensure_legacy_columns(conn)
        if document_id:
            cursor = conn.execute(
                "SELECT * FROM chunks WHERE deleted_at IS NULL AND document_id = ? ORDER BY chunk_id",
                (document_id,),
            )
        else:
            cursor = conn.execute(
                "SELECT * FROM chunks WHERE deleted_at IS NULL ORDER BY chunk_id"
            )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def soft_delete_document(
    db_path: Path,
    document_id: str,
) -> int:
    """软删除指定文档的所有 chunk。返回受影响行数。"""
    now = _now_iso()
    conn = _connect(db_path)
    try:
        _ensure_legacy_columns(conn)
        cursor = conn.execute(
            "UPDATE chunks SET deleted_at = ? WHERE document_id = ? AND deleted_at IS NULL",
            (now, document_id),
        )
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def get_stats(db_path: Path) -> dict:
    """返回 chunk store 的统计信息。"""
    conn = _connect(db_path)
    try:
        _ensure_legacy_columns(conn)
        total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        active = conn.execute("SELECT COUNT(*) FROM chunks WHERE deleted_at IS NULL").fetchone()[0]
        deleted = total - active
        doc_count = conn.execute(
            "SELECT COUNT(DISTINCT document_id) FROM chunks WHERE deleted_at IS NULL"
        ).fetchone()[0]
        return {
            "total_chunks": total,
            "active_chunks": active,
            "deleted_chunks": deleted,
            "document_count": doc_count,
        }
    finally:
        conn.close()
