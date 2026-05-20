from langchain_core.documents import Document
def retrieve(query: str, k: int = 5) -> list[tuple[Document, float]]:
    from app.indexing.vector_store import get_vector_store
    store = get_vector_store()
    return store.similarity_search_with_score(query, k=k)
if __name__ == "__main__":
    results = retrieve("什么是 RunnableConfig", k=5)
    for doc, score in results:
        print(type(doc.metadata))
        print(f"score={score:.4f} | {doc.metadata['chunk_id']} | section={doc.metadata['section']}")
        print(f"  preview: {doc.page_content[:80]!r}")
        print()