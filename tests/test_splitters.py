"""M2 单元测试：验证 split_documents 的核心契约。

跑法：pytest tests/test_splitters.py -v
"""
from langchain_core.documents import Document

from app.documents.splitters import split_documents


def make_doc(content: str, document_id: str, loader_type: str = "markdown") -> Document:
    return Document(
        page_content=content,
        metadata={
            "source_path": f"data/raw/{document_id.split('::')[0]}",
            "document_id": document_id,
            "chunk_id": None,
            "section": None,
            "loader_type": loader_type,
        },
    )


def test_chunks_are_produced():
    doc = make_doc("a" * 5000, "long.md::aaaaaaaa")
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 1, "5000 字符应该被切成多个 chunk"


def test_chunk_id_resets_per_document():
    doc1 = make_doc("x" * 2000, "f1.md::11111111")
    doc2 = make_doc("y" * 2000, "f2.md::22222222")
    chunks = split_documents([doc1, doc2], chunk_size=400, chunk_overlap=0)

    f1_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["document_id"] == "f1.md::11111111"]
    f2_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["document_id"] == "f2.md::22222222"]

    assert f1_ids[0].endswith("::0000"), f"f1 第一个 chunk_id 应以 ::0000 结尾，实际：{f1_ids[0]}"
    assert f2_ids[0].endswith("::0000"), f"f2 第一个 chunk_id 应以 ::0000 结尾，实际：{f2_ids[0]}"


def test_chunk_id_index_is_monotonic_and_zero_padded():
    doc = make_doc("z" * 5000, "long.md::aaaaaaaa")
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)

    ids = [c.metadata["chunk_id"] for c in chunks]
    indices = [int(cid.split("::")[-1]) for cid in ids]
    assert indices == list(range(len(chunks))), "chunk index 必须从 0 开始单调递增"
    assert all(len(cid.split("::")[-1]) == 4 for cid in ids), "chunk index 必须补零到 4 位"


def test_markdown_section_extracted():
    content = (
        "## 一、定位与边界\n"
        "这一节讲项目的定位\n\n"
        "正文很多很多" * 50
    )
    doc = make_doc(content, "n01.md::aaaaaaaa")
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)

    first_chunk = chunks[0]
    assert first_chunk.metadata["section"] is not None, "包含标题的 chunk 应该有 section"
    assert "一、定位与边界" in first_chunk.metadata["section"]
    assert first_chunk.metadata["section"].startswith("## "), "section 应保留标题层级符号"


def test_markdown_chunk_without_heading_has_none_section():
    content = "这是一段没有任何 markdown 标题的正文。" * 200
    doc = make_doc(content, "noheading.md::aaaaaaaa")
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)

    sections = [c.metadata["section"] for c in chunks]
    assert all(s is None for s in sections), f"应全部为 None，实际：{sections}"


def test_txt_loader_type_keeps_section_none():
    content = "## 这看起来像 markdown 标题\n但其实这是 txt 文件\n" * 100
    doc = make_doc(content, "fake.txt::aaaaaaaa", loader_type="txt")
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)

    for c in chunks:
        assert c.metadata["section"] is None, "txt 类型 chunk 不应该有 section"


def test_metadata_preserved_from_input():
    doc = make_doc("a" * 2000, "preserve.md::aaaaaaaa")
    doc.metadata["custom"] = "should-be-kept"
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)

    for c in chunks:
        assert c.metadata["source_path"] == "data/raw/preserve.md"
        assert c.metadata["document_id"] == "preserve.md::aaaaaaaa"
        assert c.metadata["loader_type"] == "markdown"
        assert c.metadata.get("custom") == "should-be-kept", "额外 metadata 必须保留"