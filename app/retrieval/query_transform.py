from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import get_settings
SYSTEM_PROMPT = """你是一个问题改写助手。

任务：把用户的搜索问题改写成更规范的中文问句，便于在向量库里检索。

改写规则：
- 把口语表述（"怎么搞"、"是啥"）换成正式动词（"如何使用"、"是什么"）
- 把太短的问题（如 "tags"）扩成完整问句（"什么是 tags？"）
- 保留中文，保留专有名词原文（如 RunnableConfig、Messages）
- 不要编造没出现过的术语；如果问题已经清晰，原样返回
- 输出只包含改写后的问题，不要解释、不要前缀

示例：
输入："RunnableConfig 怎么搞"
输出："如何使用 RunnableConfig？"

输入："tags 是啥"
输出："tags 是什么？"

输入："什么是 RunnableConfig"
输出："什么是 RunnableConfig"
"""

def rewrite_query(query: str) -> str:
    """用 LLM 把模糊/带指代的问题改写成自包含的具体问题。"""
    config = get_settings()
    model = ChatOpenAI(
        model = config.chat_model,
        api_key = config.openai_api_key,
        base_url = config.openai_base_url,
    )
    response = model.invoke(
        input=[
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=query)
        ]
    )
    return response.content

if __name__ == "__main__":
    test_queries = [
        "什么是 RunnableConfig",                   
        "上一节那个东西怎么用",                    
        "configurable 和它的关系",                 
    ]
    for q in test_queries:
        rewritten = rewrite_query(q)
        marker = "→" if rewritten != q else "="
        print(f"{q!r}")
        print(f"  {marker} {rewritten!r}")
        print()