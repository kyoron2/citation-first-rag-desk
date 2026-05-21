from langchain_chroma import Chroma
from langchain_core.documents import Document
from app.config import get_settings
from app.indexing.embeddings import get_embeddings

def get_vector_store(collection_name: str = "rag-desk") -> Chroma:
    """打开或创建一个持久化 Chroma collection。"""
    settings = get_settings()
    embeddings = get_embeddings()
    store = Chroma(
        persist_directory=str(settings.index_dir),
        collection_name=collection_name,
        embedding_function=embeddings
    )
    return store
    
def add_chunks(store: Chroma, chunks: list[Document]) -> int:
    """把 chunks 写入 store,用 chunk_id 作为 Chroma 的 id。
    
    关键约束: 必须用 metadata["chunk_id"] 作为 id,
    这样重新 ingest 同一文档时可以更新而不是重复插入。
    """
    ids = [c.metadata["chunk_id"] for c in chunks]
    store.add_documents(chunks,ids=ids)
    return len(chunks)

def list_documents(store: Chroma) -> dict[str, list[str]]:
    """返回 {document_id: [chunk_id, ...]}，按 document_id 分组。"""
    all_data = store.get()
    docs: dict[str, list[str]] = {}
    for cid, meta in zip(all_data["ids"], all_data["metadatas"]):
        did = meta.get("document_id", "unknown")
        docs.setdefault(did, []).append(cid)
    return docs


def delete_document(store: Chroma, document_id: str) -> int:
    """删除指定 document_id 的所有 chunks，返回删除数量。"""
    all_data = store.get()
    ids_to_delete = [
        cid for cid, meta in zip(all_data["ids"], all_data["metadatas"])
        if meta.get("document_id") == document_id
    ]
    if ids_to_delete:
        store.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def get_stats(store: Chroma) -> dict:
    """返回 collection 的统计信息。"""
    settings = get_settings()
    
    chunk_count = store._collection.count()
    
    all_data = store.get()
    document_ids = {meta["document_id"] for meta in all_data["metadatas"]}
    document_count = len(document_ids)
    
    return {
        "collection_name": store._collection.name,
        "chunk_count": chunk_count,
        "document_count": document_count,
        "persist_dir": str(settings.index_dir),
    }
    
if __name__ == "__main__":
    # 创建 store
    store = get_vector_store()
    
    # 查看初始状态
    stats = get_stats(store)
    print(f"初始状态: {stats}")
    
    # 添加测试数据
    from langchain_core.documents import Document
    test_chunks = [
        Document(
            page_content="测试内容1",
            metadata={"chunk_id": "test-001", "document_id": "doc-1"}
        ),
        Document(
            page_content="测试内容2",
            metadata={"chunk_id": "test-002", "document_id": "doc-1"}
        ),
    ]
    
    count = add_chunks(store, test_chunks)
    print(f"添加了 {count} 个 chunks")
    
    # 查看更新后状态
    stats = get_stats(store)
    print(f"更新后: {stats}")
    store.delete(ids=["test-001", "test-002"])