from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """你是一个基于参考资料的问答助手。

规则：
1. 只能使用下方提供的参考资料回答问题
2. 回答中每个事实陈述后，用 [1]、[2] 标注来源编号，对应参考资料的编号
3. 用自己的话总结，不要直接复述原文
4. 如果参考资料中没有相关内容，回答："知识库里没找到这个内容"，不要编造
5. 注意对话历史，如果用户的问题是追问或补充，结合上下文理解

参考资料编号从 [1] 开始，与你的引用标注一一对应。
"""
QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history", optional=True),
    ("human", "参考资料：\n{context}\n\n问题：{question}"),
])

def format_chunks(chunks: list[Document]) -> str:
    """把 chunks 拼成给 LLM 的参考资料文本。"""
    parts = []
    for i, doc in enumerate(chunks, 1):
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        section = doc.metadata.get("section", "")
        parts.append(f"[{i}] (id={chunk_id}, section={section})\n{doc.page_content}")
    return "\n\n".join(parts)
if __name__ == "__main__":
    from app.retrieval.retrievers import retrieve
    results = retrieve("什么是 RunnableConfig", k=3)
    chunks = [doc for doc, _ in results]
    print(format_chunks(chunks))