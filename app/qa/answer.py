from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from app.config import get_settings
from app.retrieval.retrievers import retrieve
from app.qa.prompts import QA_PROMPT
from app.qa.prompts import format_chunks


def answer(query: str, k: int = 5, history: list[BaseMessage] | None = None) -> dict:
    """返回 {"answer": str, "chunks": list[Document], "query": str}"""
    docs = []
    for doc, score in retrieve(query, k=k):
        docs.append(doc)
    context = format_chunks(docs)

    config = get_settings()
    model = ChatOpenAI(
        model=config.chat_model,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
    )
    result = model.invoke(
        input=QA_PROMPT.format_messages(
            question=query,
            context=context,
            history=history[-6:] if history else [],
        )
    )
    return {"answer": result.content, "chunks": docs, "query": query}

if __name__ == "__main__":
    result = answer("巧克力布朗尼怎么做？")
    print(result["answer"])
    print()
    print("引用：")
    for i, c in enumerate(result["chunks"], 1):
        print(f"  [{i}] {c.metadata['chunk_id']}")