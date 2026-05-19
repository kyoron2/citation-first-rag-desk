# 01 — Scope

## In Scope（毕业范围内必须做）

### 文档与索引
- Markdown / TXT loader
- 普通 PDF loader（非 OCR，不处理扫描件）
- Document metadata（source_path、document_id、chunk_id、section、loader_type）
- Text splitter（RecursiveCharacterTextSplitter 起步）
- Embedding 模型集成
- 本地 Vector store（MVP 用 Chroma）

### 检索与回答
- Similarity retriever，top_k 可配
- score_threshold 可配
- **MMR retriever**（M4 必做，对比 similarity 看效果）
- 简单 query transformation（query rewrite）
- RAG answer chain
- Citation formatter（结构化输出 answer + citations + confidence + failure_reason）
- Evidence-insufficient fallback
- `--debug` 输出 query / transformed query / top-k chunks / scores

### 进阶检索（M4.5，单独里程碑，可选加分项）
- Hybrid retrieval (BM25 + dense)
- Reranker (cross-encoder)
- 三种 retriever 在评估集上的对比报告

### Agent 与 middleware（轻量）
- `search_docs` 工具
- `answer_with_sources` 工具
- Agent 判断是否需要检索
- Model call limit middleware
- Tool 错误清晰返回

### 上下文与记忆
- 短期会话记忆（最近 N 轮）
- Follow-up query rewrite（"它"、"这个"消解）
- 用户偏好（answer_language、detail_level）
- 简单 PII 清洗

### 评估
- 20 个固定问题的 evaluation set
- `expected_sources` 标注
- pass/fail + failure_category 输出
- Failure taxonomy 文档

### 作品交付
- README + 架构图
- demo transcript
- failure-cases.md
- ADR
- tests

## Out of Scope（毕业范围外，明确不做）

### 产品化
- Web UI
- 登录 / 权限 / 多租户
- 真实部署（Docker / k8s / 云）
- 异步并发优化
- 缓存治理

### Stage 7+ 能力
- Guardrails 系统
- MCP 集成
- Shell 工具
- 流式 UI / 实时交互
- LangSmith 实验平台
- LLM-as-judge 自动评估
- 复杂多 agent 协作
- 语音输入输出

### 高级 RAG（确实不做）
- 多模态检索（图片 / 表格 OCR 进知识库）
- 图谱 RAG（GraphRAG / 知识图谱）
- OCR / 扫描件解析
- 多语言混合检索的语种路由

## 边界冲突处理原则

当某个需求同时落在 In Scope 和 Out of Scope 的灰色地带时，按以下优先级判断：

1. **是否服务 citation-first 契约**？是 → 倾向纳入；否 → 移出。
2. **是否在 Stage 1–6 的能力范围内**？否 → 移出。
3. **是否能在 7–14 天内交付且不影响其他 M**？否 → 移出。
