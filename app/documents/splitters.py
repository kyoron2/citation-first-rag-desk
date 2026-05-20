from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.documents.metadata import make_chunk_id
from langchain_core.documents import Document
from collections import defaultdict
import re
DEFAULT_CHUNK_SIZE = 800     
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""]
 
def split_documents(
    docs: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[Document]:
    """切分文档，注入 chunk_id 和 section（如能识别），保留 M1 所有 metadata。"""
    spiltter  = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        keep_separator=True,
    )
    counters: dict[str, int] = defaultdict(int)
    chunks = spiltter.split_documents(docs)
    for chunk in chunks:
        doc_id = chunk.metadata["document_id"]
        idx = counters[doc_id]
        chunk.metadata["chunk_id"] = make_chunk_id(doc_id, idx)
        counters[doc_id] += 1
        if chunk.metadata.get("loader_type") == "markdown":
            match = re.search(r"^\s*(#{2,3}\s+.*)$", chunk.page_content, flags=re.MULTILINE)
            if match:
                chunk.metadata["section"] = match.group(1).strip()
            else:
                chunk.metadata["section"] = None
        else:
            chunk.metadata["section"] = None
    return chunks
if __name__ == "__main__":
    from pathlib import Path
    from app.config import get_settings
    from app.documents.loaders import load_documents
    settings = get_settings()
    p = Path("data/raw/")
    docs, skipped = load_documents(p)
    chunks = split_documents(docs,chunk_size=800,chunk_overlap=120)
    print(f"Total chunks: {len(chunks)}")
    lengths = [len(c.page_content) for c in chunks]
    print(f"Length: avg={sum(lengths)/len(lengths):.0f}, min={min(lengths)}, max={max(lengths)}")

    # 各文档的第一个 chunk（验证 chunk_id 重置）
    seen_docs = set()
    for c in chunks:
        doc_id = c.metadata["document_id"]
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            print(f"  {c.metadata['chunk_id']} | section={c.metadata['section']}")


