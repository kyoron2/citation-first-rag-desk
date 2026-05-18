# 02 — Requirements

需求使用 **EARS（Easy Approach to Requirements Syntax）** 句式，目的是让每条需求都可验证。

## Functional Requirements

### FR-01 文档加载
WHEN the user runs `ingest <path>`, THE SYSTEM SHALL load all supported documents (`.md`, `.txt`, `.pdf`) from the path recursively.

**验收**：`python -m app.cli ingest ./data/raw --dry-run` 打印 `Loaded documents: N`, `Skipped files: M`。

### FR-02 切分与 metadata
WHEN documents are loaded, THE SYSTEM SHALL split them into chunks and preserve `source_path`, `document_id`, `chunk_id`, `section`, `loader_type` on each chunk.

**验收**：`--show-chunks` 时打印 chunk 数量、平均长度、overlap。

### FR-03 向量化
WHEN chunks are created, THE SYSTEM SHALL embed them and persist them in the local vector store.

**验收**：`python -m app.cli stats` 显示 vector store 类型、documents 数、chunks 数、embedding model。

### FR-04 检索
WHEN the user asks a question, THE SYSTEM SHALL retrieve top-k relevant chunks from the vector store, where k is configurable (default 5).

### FR-05 接地回答
WHEN relevant chunks exist above `score_threshold`, THE SYSTEM SHALL generate an answer using **only** the retrieved context.

**反例（必须不发生）**：检索到 0 个 chunk 时仍输出自然语言答案。

### FR-06 引用
WHEN an answer is generated, THE SYSTEM SHALL include a `citations` list, each item containing at least `source_path` and `chunk_id`.

### FR-07 拒答
WHEN retrieval confidence is low (top score < threshold OR top-k empty), THE SYSTEM SHALL return `{"status": "insufficient_evidence", "answer": null, "citations": []}`.

### FR-08 检索调试
WHEN the user passes `--debug`, THE SYSTEM SHALL print: original query, transformed query, top-k chunks with `source_path`, `chunk_id`, `score`, and first 200 chars.

### FR-09 评估
WHEN the user runs `eval <questions.yaml>`, THE SYSTEM SHALL run the fixed evaluation set and output: total, citation_present count, expected_source_hit count, refusal_when_insufficient count, and per-failure-category counts.

### FR-10 上下文跟随
WHEN the user asks a follow-up question in `chat` mode, THE SYSTEM SHALL use short-term session context (last N turns) to rewrite the query before retrieval.

**验收场景**：
- Q1: "什么是 retriever？"
- Q2: "它和 vector store 有什么区别？"
- 第二问中的"它"必须被解析为 retriever，且回答仍基于检索结果。

## Non-functional Requirements

### NFR-01 本地化
THE SYSTEM SHALL run entirely from CLI on a single machine; no server required.

### NFR-02 数据私有
THE SYSTEM SHALL keep all raw documents and indexes on local disk; no upload to third-party storage.

### NFR-03 可观测
THE SYSTEM SHALL expose retrieval diagnostics via `--debug` for every search/ask command.

### NFR-04 拒答安全
THE SYSTEM SHALL never produce an answer with `citations == []` and `status == "ok"` simultaneously.

### NFR-05 边界自律
THE IMPLEMENTATION SHALL stay within Stage 1–6 capabilities; no Stage 7+ feature shall be introduced.

### NFR-06 可复现
THE README SHALL allow a new user to run `ingest`, `ask`, and `eval` end-to-end within 10 minutes given a `.env` and sample documents.

## Acceptance Schema（结构化输出契约）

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
