from pathlib import Path
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings
s = get_settings()
model = ChatOpenAI(
    model=s.chat_model,
    api_key=s.openai_api_key,
    base_url=s.openai_base_url,
)
v = model.invoke("测试")
print(v)