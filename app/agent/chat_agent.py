import sqlite3
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from app.retrieval.retrievers import retrieve
from app.qa.prompts import format_chunks
from app.config import get_settings
from langchain.agents.middleware import SummarizationMiddleware
@tool
def rag_search(query: str) -> str:
    """检索本地知识库，返回相关的参考资料。
    
    Args:
        query: 用户的问题或搜索关键词
        
    Returns:
        格式化的参考资料文本，包含编号、chunk_id、section 和内容。
        如果找到相关资料，返回完整内容；如果没找到，返回空字符串。
    """
    docs = []
    results = retrieve(query=query)
    for doc, score in results:
        docs.append(doc)
    chunks = format_chunks(docs)
    return chunks if chunks else "未找到相关内容"

def create_chat_agent():
    config = get_settings()
    model = ChatOpenAI(
        model=config.chat_model,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
    )
    
    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    agent = create_agent(
        model=model,
        tools=[rag_search],
        system_prompt="""你是一个基于参考资料的问答助手。
        
        规则：
        1. 你可以调用 rag_search 工具检索本地知识库
        2. 如果工具返回了相关资料，用这些资料回答，每个事实陈述后用 [1]、[2] 标注来源编号
        3. 用自己的话总结，不要直接复述原文
        4. 如果工具返回的结果与问题完全不相关，直接说明实际情况，不要强行关联
        5. 如果工具没有返回任何结果，回答："知识库里没找到这个内容"，不要编造
        
        参考资料编号从 [1] 开始，与你的引用标注一一对应。""",
        checkpointer=checkpointer,
        middleware=[
            SummarizationMiddleware(
                model=model,
                trigger=("tokens", 4000),
                keep=("messages", 6),
            )
        ],
    )
    
    return agent




if __name__ == "__main__":
    agent = create_chat_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "今天吃什么"}]},
        config={"configurable": {"thread_id": "chat-001"}}
    )
    print(result["messages"][-1].content)