from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings


def get_embeddings() -> Embeddings:
    s = get_settings()
    emb = OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.embedding_api_key,
        base_url=s.embedding_base_url,
        )
    return emb


if __name__ == "__main__":
    emb = get_embeddings()
    v = emb.embed_query("测试")
    print(f"dim={len(v)}, head={v[:5]}")    
