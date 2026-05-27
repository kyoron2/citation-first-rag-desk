# 05c BM25 最小派生索引实现记录

日期：2026-05-26
分支：impl-05b-canonical-store

## 改动文件

| 文件 | 操作 | 说明 |
|------|------|------|
| `app/indexing/bm25_index.py` | 新增 | BM25 派生索引核心模块，包含 `build_bm25_index`、`load_bm25_index`、`search_bm25` 三个 API |
| `tests/test_bm25_index.py` | 新增 | BM25 索引的单元测试，覆盖构建、加载、检索、边界情况 |
| `pyproject.toml` | 修改 | 新增 `jieba>=0.42` 和 `rank_bm25>=0.2.2` 依赖 |

## 各文件详细说明

### `app/indexing/bm25_index.py`

- `BM25Index` 类：封装 `chunk_ids`、`tokenized_corpus`、`bm25` 三个字段，体现"派生索引"设计——索引不含原文，查询只返回 `chunk_id` + `score`
- `_tokenize(text)`：使用 jieba 分词
- `build_bm25_index(db_path, index_path)`：从 `chunk_store.list_active_chunks(db_path)` 读取 active chunks，用 `chunk_id` + `content` 构建 BM25 索引，pickle 持久化；空 chunk store 返回 0 且不生成文件
- `load_bm25_index(index_path)`：从 pickle 加载索引，文件不存在抛 `FileNotFoundError`
- `search_bm25(index, query, k=5)`：返回 `[{"chunk_id": str, "score": float}]`，不返回 content

### `tests/test_bm25_index.py`

TDD 方式编写，11 个测试用例：
- `test_build_creates_index_file` — 构建后文件存在
- `test_build_returns_chunk_count` — 返回 chunk 数量
- `test_build_empty_store` — 空 store 返回 0 不生成文件
- `test_load_returns_object` — 加载后对象包含 chunk_ids 和 bm25
- `test_load_nonexistent_raises` — 不存在文件抛异常
- `test_search_returns_results` — 结果格式正确
- `test_search_respects_k` — k 参数生效
- `test_search_no_content_leak` — 结果不含 content
- `test_search_relevance_order` — 相关性排序正确
- `test_search_no_match` — 无关查询分数极低
- `test_build_rebuilds_correctly` — 重复构建不报错

## 测试命令与结果

```bash
/home/devbox/project/.venv/bin/python -m pytest tests/test_bm25_index.py tests/test_chunk_store.py tests/test_ingest.py -q
```

结果：**32 passed**（11 BM25 + 19 chunk_store + 2 ingest）

## 未完成 / 风险点

1. **jieba 初始化日志**：首次 import jieba 会输出 building dict 日志到 stderr，生产环境需考虑静默处理
2. **pickle 安全性**：`pickle.load` 对不受信任的文件有反序列化风险，当前场景（自生成文件）可接受
3. **增量更新**：当前实现为全量重建，不支持增量添加/删除 chunk；chunk store 变更后需重新 build
4. **大语料性能**：jieba 分词 + BM25 构建在 chunk 数量极大时可能较慢，未做 benchmark
5. **中文分词质量**：jieba 默认词典对专业术语可能分词不准，后续可考虑自定义词典
