# 02 — 需求规格

每一条需求都用"**当 X 时，系统应该 Y**"的句式写，方便后续验收。

## 功能需求（Functional Requirements）

### FR-01 文档加载
**当**用户运行 `ingest <path>` **时**，**系统应该**递归加载该路径下所有支持的文档（`.md`、`.txt`、`.pdf`）。

- **验收**：`python -m app.cli ingest ./data/raw --dry-run` 输出 `Loaded documents: N`、`Skipped files: M`。

### FR-02 切分与 metadata
**当**文档被加载之后，**系统应该**把它们切成 chunks，并在每个 chunk 上保留 `source_path`、`document_id`、`chunk_id`、`section`、`loader_type`。

- **验收**：加 `--show-chunks` 时打印 chunk 总数、平均长度、overlap。

### FR-03 向量化与持久化
**当** chunks 被生成之后，**系统应该**对它们做 embedding 并写入本地 vector store。

- **验收**：`python -m app.cli stats` 显示 vector store 类型、documents 数、chunks 数、embedding model 名。

### FR-04 检索
**当**用户提出问题时，**系统应该**从 vector store 取回 top-k 个相关 chunks，k 可配置（默认 5）。

### FR-05 接地回答（grounded answer）
**当**检索到的 chunks 满足 score 阈值时，**系统应该**只基于这些 chunks 的内容生成答案。

- **反例（绝对不允许）**：检索到 0 个 chunk 时，仍然输出一段自然语言答案。

### FR-06 引用
**当**系统生成了答案时，**系统应该**同时输出 `citations` 列表，每条至少包含 `source_path` 和 `chunk_id`。

### FR-07 拒答
**当**检索证据不足时（top-1 score 低于阈值，或 top-k 为空），**系统应该**返回：

```json
{"status": "insufficient_evidence", "answer": null, "citations": []}
```

而不是硬编一个答案。

### FR-08 检索可调试
**当**用户加上 `--debug` 参数时，**系统应该**打印：原始问题、改写后的问题、top-k chunks（含 `source_path`、`chunk_id`、score、前 200 字内容）。

### FR-09 评估
**当**用户运行 `eval <questions.yaml>` 时，**系统应该**跑完固定题集并输出统计：总题数、有引用的题数、命中 expected_sources 的题数、该拒答时正确拒答的题数、各失败类别的题数。

### FR-10 多轮跟随
**当**用户在 `chat` 模式下追问时，**系统应该**用最近 N 轮会话上下文改写当前问题，再去检索。

- **N 的具体值待定**（建议 3，进 M7 时确认）。
- **验收场景**：
  - Q1：什么是 retriever？
  - Q2：它和 vector store 有什么区别？
  - 第二问中的"它"必须被消解为 retriever，并且回答仍然基于检索结果。

## 非功能需求（Non-functional Requirements）

### NFR-01 本地化运行
系统**只通过 CLI** 运行在单台机器上，不需要起任何服务端。

### NFR-02 数据私有
所有原始文档和向量索引**只保存在本地磁盘**，不上传到第三方存储。

### NFR-03 可观测
每个 `search` / `ask` 命令都**支持 `--debug`** 输出检索过程信息。

### NFR-04 拒答安全
系统**绝不允许**同时出现 `citations == []` 且 `status == "ok"` 的输出。

### NFR-05 边界自律
实现**只覆盖 Stage 1–6 能力**，不引入 Stage 7+ 特性（Guardrails、MCP、LangSmith 评估平台、缓存治理、多 agent、部署）。

### NFR-06 可复现
README 应该让一个新用户在拿到 `.env` 和示例文档后，**10 分钟内**跑完 `ingest` → `ask` → `eval`。

## 输出契约（最终回答的 JSON Schema）

每次 `ask` 的最终输出必须满足：

```json
{
  "status": "ok" | "insufficient_evidence",
  "answer": "string | null",
  "citations": [
    {"source_path": "string", "chunk_id": "string", "score": 0.0}
  ],
  "confidence": "low" | "medium" | "high",
  "failure_reason": "string | null"
}
```

### 关于 `confidence` 和 `failure_reason` 字段

这两个字段是为了让答案"可解释"：

- `confidence`：模型对这次回答的信心。`low` 通常意味着 chunks 相关度不高、或答案是综合推测。**实际用法**：CLI 在 `low` 时给一个明显的提示符（⚠️），用户知道要警惕。
- `failure_reason`：当 `status == "insufficient_evidence"` 时，给出失败的具体原因（如 "top-k 全部低于阈值"、"问题超出文档范围"），方便评估时归因。

**这两个字段是否保留，到 M5（answer chain）时再确认**。如果实际写下来发现 LLM 自评的 `confidence` 不可信，就删掉只保留 `failure_reason`；如果都不好用，就都删。这里先放进 schema 留位置。
