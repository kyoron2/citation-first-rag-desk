"""对比 {"input": "..."} 和 {"messages": [...]} 在多轮 + checkpoint 场景下的行为差异。

测试方法：
  第一轮告诉 agent "我叫小李"
  第二轮问 agent "我叫什么"

如果 agent 能回答"小李"，说明 context 正确；如果说不知道，说明有问题。
"""

from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
import os


def create_test_agent():
    model = ChatOpenAI(
        model=os.getenv("CHAT_MODEL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    checkpointer = InMemorySaver()
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="你是一个助手，请如实回答问题。",
        checkpointer=checkpointer,
    )
    return agent


def test_input_style():
    print("=" * 50)
    print("测试 input 风格")
    print("=" * 50)
    agent = create_test_agent()

    print("第一轮：告诉 agent 我叫小李")
    r1 = agent.invoke(
        {"input": "我叫小李，请记住我的名字。"},
        config={"configurable": {"thread_id": "input-test"}},
    )
    print(f"  回复: {r1['messages'][-1].content}")
    print(f"  messages 数量: {len(r1['messages'])}")

    print("\n第二轮：问 agent 我叫什么")
    r2 = agent.invoke(
        {"input": "我叫什么名字？"},
        config={"configurable": {"thread_id": "input-test"}},
    )
    print(f"  回复: {r2['messages'][-1].content}")
    print(f"  messages 数量: {len(r2['messages'])}")
    print(f"  结论: {'✓ 记住了' if '小李' in r2['messages'][-1].content else '✗ 没记住'}")


def test_messages_style():
    print("\n" + "=" * 50)
    print("测试 messages 风格")
    print("=" * 50)
    agent = create_test_agent()

    print("第一轮：告诉 agent 我叫小李")
    r1 = agent.invoke(
        {"messages": [{"role": "user", "content": "我叫小李，请记住我的名字。"}]},
        config={"configurable": {"thread_id": "messages-test"}},
    )
    print(f"  回复: {r1['messages'][-1].content}")
    print(f"  messages 数量: {len(r1['messages'])}")

    print("\n第二轮：问 agent 我叫什么")
    r2 = agent.invoke(
        {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
        config={"configurable": {"thread_id": "messages-test"}},
    )
    print(f"  回复: {r2['messages'][-1].content}")
    print(f"  messages 数量: {len(r2['messages'])}")
    print(f"  结论: {'✓ 记住了' if '小李' in r2['messages'][-1].content else '✗ 没记住'}")


if __name__ == "__main__":
    test_input_style()
    test_messages_style()
