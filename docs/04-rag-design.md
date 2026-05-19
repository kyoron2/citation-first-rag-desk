# 04 — RAG Design

本文档定义 RAG 的核心策略选择和理由。每个决策都对应一个**可调参数**和**未来扩展点**。

## 1. Document 模型

```python
Document(
    page_content="...",
    metadata={
        "source_path": "data/raw/notes.md",
        "document_id": "<filename>::<content_hash_prefix>",
        "chunk_id": "<document_id>::<index:04d>",
        "section": "<最近一级 markdown 标题，可空>",
        "loader_type": "markdown" | "txt" | "pdf",
    },
)
```

**为什么 `document_id` 用 `filename + content_hash_prefix`**：
- 同名文件内容改变后 `document_id` 会变，便于在 ingest 时识别"是否需要重建"。
- 不同路径但内容相同的文件会归到不同 `document_id`，不强行去重（用户可能故意复制）。

## 2. Loader 策略

| 类型 | 库 | 备注 |
|---|---|---|
| `.md` | `TextLoader` + 自定义 section 解析 | 用 `## / ###` 标题切 section，写入 metadata |
| `.txt` | `TextLoader` | section 留空 |
| `.pdf` | `PyPDFLoader` | 每页一个原始 Document，section 写入 `page=N` |

**不做**：OCR、扫描件、HTML 抓取、网页爬取。这些是 Out of Scope。

## 3. Chunking 策略

### MVP

```yaml
splitter: RecursiveCharacterTextSplitter
chunk_size: <待定，M2 调>
chunk_overlap: <待定，M2 调>
separators: ["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""]
```

### 为什么不预设具体数字
预设 “chunk_size=800” 或 “=1000” 都是凭经验拍的，会偏误你的真实语料。这里只定原则，具体数字在 **M2 骨架实现后、用你自己的文档调出来**，调出的值写回本文档，并记录调节过程。

### 调参原则
- **chunk 不能太小**：单 chunk 丢失上下文，检索命中但答案不连贯。
- **chunk 不能太大**：检索不聚焦，top-k 拿到一堆无关内容，且 prompt 浪费 token。
- **overlap 缓解切断**：定义、列表、代码块经常被切到边界。
- **separators 优先按结构切**：先按标题，再按段落，最后才按句子，避免破坏语义单元。

### M2 调参验收标准
从你自己的资料里挑 **3–5 个代表性问题**，手工指出每个问题的正确出处。调整 chunk_size / overlap 直到：
- top_k=5 能命中那些出处
- 命中的 chunk 包含完整定义（不是只有标题或只有半句话）

### 未来扩展点（Out of Scope but 留接口）
- Markdown-aware splitter（按 heading tree 切）
- Code-aware splitter（按函数 / 类切）
- Semantic chunking（按 embedding 相似度切）

## 4. Embedding 策略

- 模型名来自 `.env` 的 `EMBEDDING_MODEL`，不在代码中硬编码。
- `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` 与 chat model 解耦（项目 `AGENTS.md` 约定）。
- Ingest 时使用批量 embedding（LangChain 默认行为），不预设具体 batch_size；如果 M3 发现 ingest 明显偏慢或报错再调。

**不做**：本地 embedding（如 bge-m3）作为 MVP；保留扩展点但不实现。

## 5. Vector Store 策略

### MVP
- **Chroma** with persistent local directory (`data/index/`).
- 选择理由：零配置、本地持久化、与 LangChain 集成成熟、足够 MVP 规模（< 10 万 chunks）。

### 未来扩展点
- FAISS（更快但需自己管理持久化）
- Qdrant / pgvector（更接近生产但超出毕业边界）

详见 `adr/0003-use-chroma-for-mvp.md`（待写）。

## 6. Retriever 策略

### M4 必做
- **Similarity retriever**：`as_retriever(search_type="similarity", search_kwargs={"k": top_k})`，拿回后额外做一层 `score_threshold` 过滤。
- **MMR retriever**：`as_retriever(search_type="mmr")`，与 similarity 在评估集上做对比。
- top_k 初值为 5，在 M4 调参阶段根据实际评估调整。

### Query Transformation（M4）
- 简单 query rewrite：用 LLM 把口语化问题改成检索友好形式。
- Follow-up 消解：把“它”、“这个”用最近 N 轮上下文替换。
- **不做**：multi-query、HyDE、step-back prompting（留扩展点）。

### M4.5 可选加分项（只在评估集上证明价值后才保留）
- **Hybrid retrieval**：BM25（`rank_bm25`） + dense，联合打分。
- **Reranker**：cross-encoder 对 top-k 重排，使用 `sentence-transformers/cross-encoder/ms-marco-MiniLM-L-6-v2` 之类轻量模型。
- **交付物**：similarity / MMR / hybrid+rerank 三者在评估集上的 `expected_source_hit` 对比表，写进 `docs/05-evaluation-plan.md`。

## 7. Answer Policy（最关键的契约）

### 硬规则

1. **只能基于 retrieved context 回答**，不能用模型常识。
2. **必须输出 citations**，每条 citation 至少包含 `source_path` 和 `chunk_id`。
3. **证据不足时返回 `insufficient_evidence`**，不允许"听起来对"的兜底回答。
4. **不能把模型常识伪装成文档事实**（即使常识恰好正确）。

### Prompt 设计要点
- 在 system prompt 中明确说："You may only answer using the provided context. If the context does not contain the answer, you MUST return insufficient_evidence."
- 用 structured output（Pydantic schema）强制 `status`、`citations`、`confidence` 字段。
- `citations` 字段引用的 `chunk_id` 必须在传入的 context 中存在（M5 加校验）。

### 证据不足的判定

按优先级：
1. retriever 返回 0 个 chunk → insufficient_evidence
2. top-1 score < threshold → insufficient_evidence
3. LLM 在 structured output 中自报 `status = insufficient_evidence` → 保留该结果

## 8. 失败可归因

详见 `docs/06-failure-cases.md`（M0 后续补，M8 必须）。
所有失败必须落到固定 taxonomy 中的一个：

```
loader_failure
bad_chunking
embedding_mismatch
retriever_miss
context_insufficient
answer_not_grounded
citation_missing
query_ambiguous
memory_pollution
tool_error
```

## 9. 评估约定

详见 `docs/05-evaluation-plan.md`（M0 后续补，M8 必须）。
评估指标：

```
citation_present        # 答案是否带 citations
expected_source_hit     # citations 是否包含 expected_sources 至少一项
answer_present          # 非 insufficient_evidence 情况下是否有 answer
refusal_when_insufficient  # 该拒答时是否拒答了
failure_category_present   # 失败时是否给出了 failure_category
```

**刻意不做**：BLEU / ROUGE / LLM-as-judge。这些是 Stage 8 的能力。
