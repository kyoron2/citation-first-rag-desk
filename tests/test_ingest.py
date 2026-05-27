"""ingest 模块集成测试：验证 split 后 chunks 写入 SQLite chunk store。

全部 monkeypatch，不调用真实 Chroma/embedding/API。
跑法：pytest tests/test_ingest.py -v
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.indexing import chunk_store


class FakeStore:
    """模拟 Chroma store，跟踪 delete 状态。"""

    def __init__(self):
        self._ids: list[str] = []

    def get(self):
        return {"ids": list(self._ids)}

    def delete(self, ids=None):
        if ids:
            self._ids = [i for i in self._ids if i not in ids]


@pytest.fixture(autouse=True)
def _patch_externals(monkeypatch, tmp_path):
    """替换所有外部依赖，让 ingest 只操作本地 SQLite。"""
    import app.indexing.ingest as ingest_mod

    docs_a = [
        Document(
            page_content="文档A内容",
            metadata={"document_id": "docA::aa", "chunk_id": "docA::aa::0000"},
        ),
    ]
    docs_b = [
        Document(
            page_content="文档B第一段",
            metadata={"document_id": "docB::bb", "chunk_id": "docB::bb::0000"},
        ),
        Document(
            page_content="文档B第二段",
            metadata={"document_id": "docB::bb", "chunk_id": "docB::bb::0001"},
        ),
    ]

    class FakeSettings:
        index_dir = tmp_path / "index"
        data_dir = tmp_path / "data"

    call_count = {"load": 0}

    def fake_load(path):
        call_count["load"] += 1
        if call_count["load"] == 1:
            return docs_a, []
        return docs_b, []

    def fake_split(docs):
        return docs

    def fake_add_chunks(store, chunks):
        for c in chunks:
            store._ids.append(c.metadata["chunk_id"])
        return len(chunks)

    monkeypatch.setattr(ingest_mod, "load_documents", fake_load)
    monkeypatch.setattr(ingest_mod, "split_documents", fake_split)
    monkeypatch.setattr(ingest_mod, "get_vector_store", lambda: FakeStore())
    monkeypatch.setattr(ingest_mod, "add_chunks", fake_add_chunks)
    monkeypatch.setattr(ingest_mod, "get_stats", lambda store=None: {"chunk_count": 0})
    monkeypatch.setattr("app.config.get_settings", lambda: FakeSettings())


def test_ingest_file_writes_to_chunk_store(tmp_path):
    """ingest_file 应在 split 后将 chunks 写入 SQLite chunk store。"""
    from app.indexing.ingest import ingest_file

    ingest_file(Path("fake.md"))

    db_path = tmp_path / "index" / "chunks.db"
    assert db_path.exists(), "chunks.db 未创建"

    active = chunk_store.list_active_chunks(db_path)
    assert len(active) == 1
    assert active[0]["document_id"] == "docA::aa"
    assert active[0]["chunk_id"] == "docA::aa::0000"
    assert active[0]["content"] == "文档A内容"


def test_run_ingest_writes_to_chunk_store(tmp_path):
    """run_ingest 应在 split 后将 chunks 写入 SQLite chunk store。"""
    from app.indexing.ingest import run_ingest

    run_ingest(Path("fake_dir"))

    db_path = tmp_path / "index" / "chunks.db"
    assert db_path.exists(), "chunks.db 未创建"

    active = chunk_store.list_active_chunks(db_path)
    assert len(active) == 1
    doc_ids = {c["document_id"] for c in active}
    assert doc_ids == {"docA::aa"}


def test_run_ingest_soft_deletes_old_chunks(tmp_path):
    """run_ingest 重新 ingest 时，旧 document 应被软删除，只保留最新。"""
    from app.indexing.ingest import run_ingest

    # 第一次: load -> docs_a (docA)
    run_ingest(Path("fake_dir"))
    # 第二次: load -> docs_b (docB)
    run_ingest(Path("fake_dir"))

    db_path = tmp_path / "index" / "chunks.db"
    stats = chunk_store.get_stats(db_path)
    assert stats["total_chunks"] == 3  # 1 + 2
    assert stats["active_chunks"] == 2  # docB 活跃
    assert stats["deleted_chunks"] == 1  # docA 被软删除
