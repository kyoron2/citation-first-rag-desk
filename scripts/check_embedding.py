from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings
s = get_settings()
emb = OpenAIEmbeddings(
    model=s.embedding_model,
    api_key=s.embedding_api_key,
    base_url=s.embedding_base_url,
)
v = emb.embed_query("测试")
print(f"dim={len(v)}, head={v[:5]}")