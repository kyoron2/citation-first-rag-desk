# 00 — Project Brief

## 一句话定位

构建一个**本地、可溯源**的 RAG 知识库工作台：用户导入自己的 Markdown / TXT / PDF 资料，系统建立向量索引，提问时返回**带引用、带检索证据、带失败诊断**的答案。

## 真实问题

普通 AI 问答的三个痛点：

1. 它可能凭模型记忆回答，**不基于你的资料**。
2. 它经常**不给出处**。
3. 答错时你**不知道是检索错了、切分错了，还是模型编了**。

本项目要解决的具体场景：

> 我有一批学习资料 / 技术文档 / 课程笔记。
> 我想基于这些资料问答。
> 我要求答案必须可溯源。
> 如果资料不够，系统不能硬编。

## 为什么不是普通 chatbot

普通 chatbot 的回答与"资料来源"是脱钩的，无法验证、无法归因。
本项目的核心契约是 **citation-first**：

- 每一条答案必须带 `source_path + chunk_id`
- 检索证据不足时返回 `insufficient_evidence`，不允许编造
- 检索过程必须可 `--debug` 打印
- 失败必须落到固定的 failure taxonomy 里

## 毕业边界

只覆盖 LangChain Map 的 **Stage 1–6**：

```
Stage 1: v1 架构底座
Stage 2: 模型 I/O 契约
Stage 3: LCEL 与可组合运行单元
Stage 4: Agent 执行模型与 middleware
Stage 5: Context Engineering 与 Memory
Stage 6: Retrieval 与 RAG 系统设计
```

**不覆盖** Stage 7–10：Guardrails / MCP / LangSmith 评估平台 / 缓存并发治理 / 多 agent / 部署 / 语音 / 产品化。

原因：当前学习进度到 Stage 6；Stage 7+ 属于生产化治理，与"毕业证明 Stage 1–6 能力"无关，纳入只会冲淡毕业边界。

## 凭什么说做完它就证明了 Stage 1–6

| Map 阶段 | 项目中如何体现 |
|---|---|
| Stage 1 | 统一 Chat Model 初始化、Messages、RunnableConfig、配置管理 |
| Stage 2 | Prompt、结构化输出 schema、引用 schema、tool schema |
| Stage 3 | query_transform → retriever → answer_chain → fallback 的 LCEL 组合 |
| Stage 4 | search_docs / answer_with_sources 工具 + 模型调用限制 + 工具错误处理 |
| Stage 5 | 短期会话上下文 + 用户偏好 + PII 清洗 + context failure 诊断 |
| Stage 6 | loader → splitter → metadata → embedding → vector store → retriever → answer chain → 引用 → 评估 → 故障归因 |
