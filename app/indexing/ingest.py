from app.documents.loaders import load_documents
from app.documents.splitters import split_documents
from app.indexing.bm25_index import build_bm25_index
from app.indexing.vector_store import get_vector_store
from app.indexing.vector_store import add_chunks
from app.indexing.vector_store import get_stats
from app.indexing import chunk_store
from pathlib import Path
import json


def _write_to_chunk_store(chunks, replace_existing: bool = False) -> None:
    """将 split 后的 chunks 写入 SQLite canonical chunk store。"""
    from app.config import get_settings

    settings = get_settings()
    db_path = settings.index_dir / "chunks.db"
    chunk_store.init_schema(db_path)
    if replace_existing:
        document_ids = {c["document_id"] for c in chunk_store.list_active_chunks(db_path)}
        for document_id in document_ids:
            chunk_store.soft_delete_document(db_path, document_id)
    chunk_dicts = [
        {
            "chunk_id": c.metadata["chunk_id"],
            "document_id": c.metadata["document_id"],
            "chunk_index": int(c.metadata["chunk_id"].split("::")[-1]),
            "content": c.page_content,
            "metadata_json": json.dumps(c.metadata, ensure_ascii=False),
        }
        for c in chunks
    ]
    chunk_store.upsert_chunks(db_path, chunk_dicts)
    build_bm25_index(db_path, settings.index_dir / "bm25_index.pkl")


def ingest_file(file_path: Path) -> dict:
    """单文件入库：加载 → 切分 → 写入向量库（增量，不删已有数据）。"""
    docs, skipped = load_documents(file_path)
    if not docs:
        return {"loaded": 0, "chunks_added": 0, "error": skipped[0][1] if skipped else "load failed"}
    chunks = split_documents(docs)
    _write_to_chunk_store(chunks)
    store = get_vector_store()
    chunks_added = add_chunks(store, chunks)
    stats = get_stats(store)
    return {"loaded": len(docs), "chunks_added": chunks_added, "stats": stats}


def run_ingest(data_dir: Path, collection_name: str = "rag-desk") -> dict:
    """完整 ingest 流水线，返回统计信息字典。"""
    docs, skip_files = load_documents(data_dir)
    chunks = split_documents(docs)
    _write_to_chunk_store(chunks, replace_existing=True)
    store = get_vector_store()
    existing = store.get()
    if existing["ids"]:
        store.delete(ids=existing["ids"])
    chunks_added = add_chunks(store, chunks)
    stats = get_stats(store=store)
    return {
        "loaded": len(docs),
        "chunks_added": chunks_added,
        "skipped": len(skip_files),
        "skipped_files": skip_files,
        "stats": stats
    }
if __name__ == "__main__":
    from app.config import get_settings
    s = get_settings()
    result = run_ingest(s.data_dir / "raw")
    print(result)