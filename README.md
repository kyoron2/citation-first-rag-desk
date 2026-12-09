# Citation-first RAG Knowledge Desk

一个以**引用溯源（Citation-first）**为核心设计的本地 RAG 知识库工作台，基于 LangChain、LangGraph、ChromaDB 与 Streamlit 构建，支持中英文混合检索（BM25 + 向量）、查询改写、检索诊断面板、多轮对话持久化与 CLI / Web 双端交互。

## 核心特性

- **多格式文档摄入与切分**：支持本地文档加载、元数据提取与结构化分块（`app/documents/`），并持久化 Chunk 存储（`chunk_store`）。
- **混合检索（Hybrid Retrieval）**：结合 **ChromaDB 向量检索** 与 **Jieba + Rank-BM25 关键词检索**，支持可选 LLM 查询改写（`--rewrite`）提升召回率。
- **引用溯源问答（Citation-first QA）**：每次回答附带精确的 `chunk_id` 与章节定位，便于人工核验来源、降低幻觉。
- **检索调试与诊断面板**：支持在 CLI（`--debug`）与 Streamlit 侧边栏查看召回得分、来源通道（Vector / BM25）与片段预览。
- **双模式交互 & 会话持久化**：
  - **Web UI（Streamlit）**：支持文档上传/删除、多会话切换与 JSON 持久化、普通 RAG 问答与 Agent 对话模式。
  - **CLI（Typer）**：提供 `ingest`、`search`、`ask`、`chat`、`stats`、`memory` 等完整命令，Agent 对话基于 `langgraph-checkpoint-sqlite` 持久化。

## 系统架构

```mermaid
flowchart LR
    Doc["本地文档 (PDF / MD / TXT)"] --> Ingest["文档加载与切分<br/>app/documents"]
    Ingest --> Chroma["ChromaDB 向量索引"]
    Ingest --> BM25["Jieba + BM25 索引"]
    Query["用户问题"] --> Rewrite["查询改写 (可选)<br/>query_transform"]
    Rewrite --> Hybrid["混合检索<br/>hybrid_retriever"]
    Chroma --> Hybrid
    BM25 --> Hybrid
    Hybrid --> QA["引用溯源问答 / Agent<br/>app/qa & app/agent"]
    QA --> UI["Streamlit Web UI / Typer CLI"]
```

## 目录结构

```text
citation-first-rag-desk/
├── app/
│   ├── agent/          # LangGraph 多轮对话 Agent 与 SQLite checkpoint
│   ├── documents/      # 文档加载器、元数据提取与文本切分
│   ├── indexing/       # Chunk 存储、Embedding、Chroma 向量库与 BM25 索引
│   ├── qa/             # 引用优先问答链路与 Prompt 模板
│   ├── retrieval/      # 混合检索、查询改写与检索诊断输出
│   ├── ui/             # Streamlit 调试视图与会话状态辅助工具
│   ├── cli.py          # Typer CLI 入口 (rag-desk)
│   └── config.py       # 环境变量与路径配置
├── scripts/            # 模型连通性与 Embedding 检查脚本
├── tests/              # 单元测试（分块、摄入、ChunkStore、BM25）
├── streamlit_app.py    # Streamlit Web 工作台入口
├── pyproject.toml      # 依赖与脚本配置（uv / pip）
└── .env.example        # 环境变量模板
```

## 快速开始

### 1. 环境准备

需要 Python `>= 3.11`，推荐使用 [uv](https://docs.astral.sh/uv/) 或标准 `venv`：

```bash
# 克隆仓库
git clone https://github.com/kyoron2/citation-first-rag-desk.git
cd citation-first-rag-desk

# 使用 uv 安装依赖（推荐）
uv sync --extra dev

# 或使用 pip
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 OpenAI 兼容对话模型与 Embedding 模型配置：

```env
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-4o-mini

EMBEDDING_API_KEY=your-embedding-key
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

### 3. 启动 Streamlit Web 工作台

```bash
streamlit run streamlit_app.py
```

启动后可在页面中直接上传/管理知识库文档、切换多轮会话，并展开检索调试面板查看混合检索召回细节。

### 4. 使用 CLI 命令

安装后可直接使用 `rag-desk` 或 `python -m app.cli`：

```bash
# 文档摄入（--no-dry-run 写入索引）
rag-desk ingest ./data/raw --no-dry-run

# 查看索引状态
rag-desk stats

# 混合检索（支持 --rewrite 查询改写 与 --debug 诊断输出）
rag-desk search "你的问题" --k 5 --rewrite --debug

# 单轮带引用问答
rag-desk ask "你的问题" --debug

# 多轮 Agent 对话（支持指定 --thread-id 续聊）
rag-desk chat

# 查看指定会话的对话历史与摘要压缩状态
rag-desk memory <thread_id>
```

## 运行测试

```bash
pytest
```

## License

MIT
