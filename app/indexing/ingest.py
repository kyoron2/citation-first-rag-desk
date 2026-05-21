from app.documents.loaders import load_documents
from app.documents.splitters import split_documents
from app.indexing.vector_store import get_vector_store
from app.indexing.vector_store import add_chunks
from app.indexing.vector_store import get_stats
from pathlib import Path


def ingest_file(file_path: Path) -> dict:
    """单文件入库：加载 → 切分 → 写入向量库（增量，不删已有数据）。"""
    docs, skipped = load_documents(file_path)
    if not docs:
        return {"loaded": 0, "chunks_added": 0, "error": skipped[0][1] if skipped else "load failed"}
    chunks = split_documents(docs)
    store = get_vector_store()
    chunks_added = add_chunks(store, chunks)
    stats = get_stats(store)
    return {"loaded": len(docs), "chunks_added": chunks_added, "stats": stats}


def run_ingest(data_dir: Path, collection_name: str = "rag-desk") -> dict:
    """完整 ingest 流水线，返回统计信息字典。"""
    docs,skip_files = load_documents(data_dir)
    chunks = split_documents(docs)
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