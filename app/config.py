from pathlib import Path
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    openai_api_key: str
    openai_base_url: str
    chat_model: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    data_dir: Path
    index_dir: Path
    # LangSmith
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None
    langsmith_tracing: bool = False


def get_settings() -> Settings:
    """从环境变量加载项目配置。
    
    读取 .env 中的 API Key、Base URL、模型名、数据目录等配置。
    如果缺少必需环境变量会抛出 RuntimeError。
    Embedding 配置支持回退到 OPENAI_* 环境变量。
    """
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise RuntimeError("Missing env: OPENAI_API_KEY")
    
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    if not openai_base_url:
        raise RuntimeError("Missing env: OPENAI_BASE_URL")
    
    chat_model = os.getenv("CHAT_MODEL")
    if not chat_model:
        raise RuntimeError("Missing env: CHAT_MODEL")

    embedding_model = os.getenv("EMBEDDING_MODEL")
    if not embedding_model:
        raise RuntimeError("Missing env: EMBEDDING_MODEL")

    # 回退逻辑：如果没设置 EMBEDDING_API_KEY，就用 OPENAI_API_KEY
    embedding_api_key = os.getenv("EMBEDDING_API_KEY") or openai_api_key
    embedding_base_url = os.getenv("EMBEDDING_BASE_URL") or openai_base_url

    data_dir = Path(os.getenv("RAG_DATA_DIR", "./data"))
    index_dir = Path(os.getenv("RAG_INDEX_DIR", "./data/index"))

    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
    langsmith_project = os.getenv("LANGSMITH_PROJECT", "citation-first-rag-desk")
    langsmith_tracing = os.getenv("LANGSMITH_TRACING", "false").lower() in ("true", "1", "yes")

    return Settings(
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        chat_model=chat_model,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
        data_dir=data_dir,
        index_dir=index_dir,
        langsmith_api_key=langsmith_api_key,
        langsmith_project=langsmith_project,
        langsmith_tracing=langsmith_tracing,
    )


if __name__ == "__main__":
    settings = get_settings()
    print("Settings:")
    print(f"  openai_api_key: {bool(settings.openai_api_key)}")
    print(f"  openai_base_url: {settings.openai_base_url}")
    print(f"  chat_model: {settings.chat_model}")
    print(f"  embedding_api_key: {bool(settings.embedding_api_key)}")
    print(f"  embedding_base_url: {settings.embedding_base_url}")
    print(f"  embedding_model: {settings.embedding_model}")
    print(f"  data_dir: {settings.data_dir}")
    print(f"  index_dir: {settings.index_dir}")