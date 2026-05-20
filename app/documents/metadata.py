import hashlib
from pathlib import Path
from langchain_core.documents import Document
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
def make_document_id(file_path: Path, content: str) -> str:
    document_name = file_path.name  
    hash_code = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return f"{document_name}::{hash_code}"

def make_chunk_id(document_id: str, index: int) -> str:
    return f"{document_id}::{index:04d}"

def attach_base_metadata(doc, file_path: Path, document_id: str, loader_type: str) -> Document:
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
    from langchain_core.documents import Document

    doc = Document(page_content="hello", metadata={"source": "test.txt"})
    attach_base_metadata(doc, p, doc_id, "txt")
    assert doc.metadata["source_path"] == "data/raw/sample.txt"
    assert doc.metadata["document_id"] == doc_id
    assert doc.metadata["loader_type"] == "txt"
    assert doc.metadata["source"] == "test.txt"   # 保留原 metadata
    print("attach_base_metadata OK")