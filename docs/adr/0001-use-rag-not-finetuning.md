# ADR-0001 — Use RAG, not fine-tuning

- Status: Accepted
- Date: 2026-05-18

## Context

毕业项目要解决的问题是：基于用户**自己的本地资料**问答，并要求**可溯源**、**可拒答**、**失败可归因**。
候选方案有三类：

1. 直接用通用 LLM 回答（不引入用户资料）
2. 在用户资料上做 fine-tuning / continued pretraining
3. RAG：把用户资料切分 + 向量化 + 检索 + 让 LLM 基于检索结果回答

## Decision

采用 **RAG**。

## Rationale

| 维度 | 通用 LLM | Fine-tuning | RAG |
|---|---|---|---|
| 数据私有 | ✗（无个人资料） | ✓ | ✓ |
| 可溯源 | ✗ | ✗（模型权重黑盒） | ✓（chunk_id 直接定位原文） |
| 资料更新 | N/A | 重新训练 | 重建索引（分钟级） |
| 拒答能力 | 难（模型倾向编造） | 难 | 自然（检索为空即拒答） |
| 成本 | 低 | 高（训练 + 算力） | 低（仅 embedding + 推理） |
| Stage 1–6 覆盖 | 弱 | 不在 Map 范围 | 完整覆盖 Stage 6 |
| 失败归因 | 黑盒 | 黑盒 | 可拆到 loader / chunk / retriever / grounding |

关键判断：本项目的**核心契约是 citation-first**。fine-tuning 把知识压进权重，物理上无法给出"这一句话来自哪个 chunk"，与契约冲突。RAG 在结构上就保留了 chunk 引用路径。

## Consequences

### 正面
- 每条答案天然可追溯到 `source_path + chunk_id`。
- 资料更新只需 re-ingest，不需要再训练。
- 失败分类可以精确落到 loader / chunking / retriever / grounding / citation。
- 完整覆盖 Stage 6 的 loader → splitter → embedding → vector store → retriever → answer chain → 评估全链路。

### 负面
- 答案质量强依赖 chunking 和 retriever 策略；chunk_size、top_k、threshold 需要调。
- 长跨段推理（需要跨多个 chunk 综合）受限；MVP 不解决。
- 不能"教会"模型新的能力或风格；仅能让模型基于检索内容作答。

### 不做（明确边界）
- 不做 fine-tuning，即使是 LoRA / QLoRA。
- 不做 prompt 中塞全部文档的"长上下文 = RAG 替代"路线；当资料量增长后该方案不可扩展。
