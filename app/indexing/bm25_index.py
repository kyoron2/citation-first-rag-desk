"""BM25 派生索引 — 从 canonical chunk store 派生的全文检索索引。

索引以 pickle 持久化，存储 chunk_ids、tokenized_corpus、bm25 对象。
查询只返回 chunk_id + score，原文需回 canonical chunk store 获取。
"""
import pickle
from pathlib import Path
from typing import Optional

import jieba
from rank_bm25 import BM25Okapi

from app.indexing.chunk_store import list_active_chunks


class BM25Index:
    """BM25 索引的封装对象，包含 chunk_ids 和 BM25 实例。"""

    def __init__(self, chunk_ids: list[str], tokenized_corpus: list[list[str]], bm25: BM25Okapi):
        self.chunk_ids = chunk_ids
        self.tokenized_corpus = tokenized_corpus
        self.bm25 = bm25


def _tokenize(text: str) -> list[str]:
    """使用 jieba 分词，返回 token 列表。"""
    return list(jieba.cut(text))


def build_bm25_index(db_path: Path, index_path: Path) -> int:
    """从 chunk store 构建 BM25 索引并持久化到 pickle 文件。

    Args:
        db_path: SQLite 数据库路径。
        index_path: pickle 索引文件输出路径。

    Returns:
        写入索引的 chunk 数量。空 chunk store 时不生成文件，返回 0。
    """
    chunks = list_active_chunks(db_path)
    if not chunks:
        if index_path.exists():
            index_path.unlink()
        return 0

    chunk_ids = [c["chunk_id"] for c in chunks]
    tokenized_corpus = [_tokenize(c["content"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    index = BM25Index(chunk_ids, tokenized_corpus, bm25)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "wb") as f:
        pickle.dump(index, f)

    return len(chunks)


def load_bm25_index(index_path: Path) -> BM25Index:
    """从 pickle 文件加载 BM25 索引。

    Args:
        index_path: pickle 索引文件路径。

    Returns:
        BM25Index 对象。

    Raises:
        FileNotFoundError: 文件不存在时抛出。
    """
    if not index_path.exists():
        raise FileNotFoundError(f"BM25 index file not found: {index_path}")
    with open(index_path, "rb") as f:
        return pickle.load(f)


def search_bm25(index: BM25Index, query: str, k: int = 5) -> list[dict]:
    """在 BM25 索引中检索，返回 chunk_id + score 列表。

    Args:
        index: BM25Index 对象。
        query: 查询文本。
        k: 返回结果数量上限。

    Returns:
        按相关性降序排列的 [{"chunk_id": str, "score": float}, ...] 列表。
    """
    tokenized_query = _tokenize(query)
    scores = index.bm25.get_scores(tokenized_query)

    # 按分数降序排列，取前 k 个非零结果
    scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in scored[:k]:
        if score <= 0:
            break
        results.append({"chunk_id": index.chunk_ids[idx], "score": float(score)})

    return results
