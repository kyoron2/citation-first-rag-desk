from app.retrieval.retrievers import retrieve
from langchain_core.documents import Document


def print_retrieval_results(query: str, results: list[tuple[Document, float]]) -> None:
    print(f"query:{query}")
    for idx, (doc, score) in enumerate(results):
        print(f"{idx + 1}. score={score:.4f}")
        print(f"   id: {doc.metadata['chunk_id']}")
        print(f"   section: {doc.metadata.get('section', '')}")
        if doc.metadata.get("retrieval_sources"):
            print(f"   sources: {doc.metadata['retrieval_sources']}")
        if doc.metadata.get("retrieval_rank_positions"):
            print(f"   ranks: {doc.metadata['retrieval_rank_positions']}")
        print(f"   preview: {doc.page_content[:200]}")


if __name__ == "__main__":
    from app.retrieval.retrievers import retrieve
    q = "什么是 RunnableConfig"
    results = retrieve(q)
    print_retrieval_results(q, results)