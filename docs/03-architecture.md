# 03 — Architecture

## 高层流程图

```mermaid
flowchart TD
    A[Raw Documents] --> B[Document Loaders]
    B --> C[Text Splitter]
    C --> D[Metadata Enrichment]
    D --> E[Embeddings]
    E --> F[Vector Store]

    Q[User Question] --> QT[Query Transform]
    QT --> R[Retriever]
    F --> R

    R --> DIAG[Retrieval Diagnostics]
    R --> AC[Answer Chain]
    AC --> CIT[Citation Formatter]
    CIT --> OUT[Answer with Sources]

    MEM[Session Memory] --> QT
    MEM --> AC

    OUT --> EVAL[Evaluation Runner]
    DIAG --> EVAL
```

## 两条独立 pipeline

### Ingest Pipeline（写入侧，离线）

```
raw files → loader → splitter → metadata → embedding → vector store
```

特点：一次性、批量、幂等（同一 `document_id` 重复 ingest 应覆盖而非追加）。

### Query Pipeline（读取侧，在线）

```
user query
  → (memory rewrite if follow-up)
  → query transform
  → retriever → top-k chunks + scores
  → answer chain (prompt + LLM + structured output)
  → citation formatter
  → final response
```

特点：低延迟、可观测（`--debug`）、可拒答。

## 模块职责（每个一句话）

| 模块 | 路径 | 职责 |
|---|---|---|
| CLI | `app/cli.py` | 命令入口，参数解析，调度各 pipeline |
| Config | `app/config.py` | 加载 `.env`，提供模型 / 路径 / 阈值的统一配置对象 |
| Models | `app/models.py` | 统一构造 `ChatOpenAI` 和 `OpenAIEmbeddings`，从 `.env` 读 |
| Loaders | `app/documents/loaders.py` | `.md` / `.txt` / `.pdf` → `Document` |
| Splitters | `app/documents/splitters.py` | `Document` → chunked `Document` 列表 |
| Metadata | `app/documents/metadata.py` | 注入 `document_id`、`chunk_id`、`section` |
| Embeddings | `app/indexing/embeddings.py` | 封装 embedding model 构造 |
| Vector Store | `app/indexing/vector_store.py` | Chroma 的初始化、写入、加载 |
| Ingest | `app/indexing/ingest.py` | 串起 loader → splitter → embedding → vector store |
| Retrievers | `app/retrieval/retrievers.py` | 从 vector store 拿 top-k chunks |
| Query Transform | `app/retrieval/query_transform.py` | 改写问题（含会话上下文消解） |
| Diagnostics | `app/retrieval/diagnostics.py` | 打印 `--debug` 信息，统计命中 |
| Answer Chain | `app/chains/answer_chain.py` | LCEL 组合 prompt + LLM + structured output |
| Citation Chain | `app/chains/citation_chain.py` | 把 retrieved chunks 渲染成 citations 字段 |
| Fallback Chain | `app/chains/fallback_chain.py` | 触发 `insufficient_evidence` 路径 |
| Tools | `app/agent/tools.py` | `search_docs`、`answer_with_sources` |
| RAG Agent | `app/agent/rag_agent.py` | `create_agent` 包装 + middleware |
| Memory | `app/memory/session_memory.py` | 最近 N 轮对话存取 |
| Eval Runner | `app/evaluation/eval_runner.py` | 跑 `questions.yaml`，输出统计 |
| Failure Taxonomy | `app/evaluation/failure_taxonomy.py` | 把错误归类到固定 category |

## 数据契约（关键类型）

### Document chunk

```python
Document(
    page_content="...",
    metadata={
        "source_path": "data/raw/notes.md",
        "document_id": "notes.md::a1b2c3",
        "chunk_id": "notes.md::a1b2c3::0007",
        "section": "## Retriever",
        "loader_type": "markdown",
    },
)
```

### Ask response（见 `02-requirements.md` Acceptance Schema）

### Eval result

```python
{
  "total": 20,
  "citation_present": 18,
  "expected_source_hit": 15,
  "refusal_when_insufficient": 2,
  "failures": {"retriever_miss": 3, "citation_missing": 2}
}
```

## 跨模块约束

- 任何模块**不得直接读 `os.environ`**，统一过 `app/config.py`。
- 任何模块**不得硬编码模型名**，统一过 `app/models.py`，模型名来自 `.env`。
- `chains/` 不感知 retriever 的实现细节，只接收 `List[Document]`。
- `agent/` 不感知 chain 的内部 LCEL，只通过 tools 调用。
- `evaluation/` 只调用 CLI 暴露的 ask 接口，不绕开 pipeline 走捷径。
