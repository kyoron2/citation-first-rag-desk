import hashlib
from pathlib import Path
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def make_document_id(file_path: Path, content: str) -> str:
    """生成文档唯一 ID（文件名 + 内容哈希）。
    
    格式：文件名::SHA256前8位，用于追溯引用来源。
    相同内容产生相同 ID，内容变化则 ID 变化。
    """
    document_name = file_path.name  
    hash_code = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return f"{document_name}::{hash_code}"


def make_chunk_id(document_id: str, index: int) -> str:
    """生成 chunk 唯一 ID（文档 ID + 序号）。
    
    格式：document_id::0000，序号 4 位补零，用于定位具体 chunk。
    """
    return f"{document_id}::{index:04d}"


def attach_base_metadata(doc: Document, file_path: Path, document_id: str, loader_type: str) -> Document:
    """为 Document 注入基础 metadata（source_path、document_id、loader_type 等）。
    
    保留原有 metadata，新增 M1 必需字段。
    会原地修改 doc.metadata 并返回 doc。
    """
    doc.metadata.update({
        "source_path": str(file_path),
        "document_id": document_id,
        "chunk_id": None,
        "section": None,
        "loader_type": loader_type,
    })
    return doc


if __name__ == "__main__":
    p = Path("data/raw/sample.txt")
    doc_id = make_document_id(p, "hello world")
    print(f"document_id: {doc_id}")
    print(f"chunk_id 0:  {make_chunk_id(doc_id, 0)}")
    print(f"chunk_id 7:  {make_chunk_id(doc_id, 7)}")

    # 同内容应该得到同 ID
    assert make_document_id(p, "hello world") == doc_id
    # 不同内容应该得到不同 ID
    assert make_document_id(p, "hello WORLD") != doc_id

    doc = Document(page_content="hello", metadata={"source": "test.txt"})
    attach_base_metadata(doc, p, doc_id, "txt")
    assert doc.metadata["source_path"] == "data/raw/sample.txt"
    assert doc.metadata["document_id"] == doc_id
    assert doc.metadata["loader_type"] == "txt"
    assert doc.metadata["source"] == "test.txt"   # 保留原 metadata
    print("attach_base_metadata OK")