from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from app.documents.metadata import make_document_id, attach_base_metadata, SUPPORTED_EXTENSIONS


def load_documents(path: Path) -> tuple[list[Document], list[tuple[Path, str]]]:
    """加载文档：支持传入文件或目录。

    - 传入文件：只加载该文件
    - 传入目录：递归加载目录下所有支持的文档（.md/.txt/.pdf）

    为每个文档生成 document_id 并注入基础 metadata。
    跳过隐藏文件、非文件对象、不支持格式和加载失败的文件。
    返回：(成功加载的 Document 列表, 跳过的文件列表 [(Path, 原因)])
    """
    loaded_docs = []
    skip_files = []

    if path.is_file():
        file_paths = [path]
    elif path.is_dir():
        file_paths = list(path.rglob("*"))
    else:
        return [], [(path, "path does not exist")]

    for file_path in file_paths:
        if not file_path.is_file():
            skip_files.append((file_path, "not a file"))
            continue
        
        if file_path.name.startswith("."):
            skip_files.append((file_path, "hidden file"))
            continue
        
        try:
            if file_path.suffix == ".md":
                docs = TextLoader(str(file_path), autodetect_encoding=True).load()
                if not docs:
                    skip_files.append((file_path, "empty document"))
                    continue
                content = docs[0].page_content
                document_id = make_document_id(file_path, content)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "markdown")
                loaded_docs.extend(docs)
            
            elif file_path.suffix == ".pdf":
                docs = PyPDFLoader(str(file_path)).load()
                if not docs:
                    skip_files.append((file_path, "empty document"))
                    continue
                full_text = "\n".join(d.page_content for d in docs)
                if not full_text.strip():
                    skip_files.append((file_path, "empty content"))
                    continue
                document_id = make_document_id(file_path, full_text)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "pdf")
                loaded_docs.extend(docs)
            
            elif file_path.suffix == ".txt":
                docs = TextLoader(str(file_path), autodetect_encoding=True).load()
                if not docs:
                    skip_files.append((file_path, "empty document"))
                    continue
                content = docs[0].page_content
                document_id = make_document_id(file_path, content)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "txt")
                loaded_docs.extend(docs)
            
            else:
                skip_files.append((file_path, "unsupported file"))
        
        except Exception as e:
            skip_files.append((file_path, f"load error: {e}"))
    
    return loaded_docs, skip_files


if __name__ == "__main__":
    from app.config import get_settings
    
    settings = get_settings()
    docs, skipped = load_documents(settings.data_dir / "raw")
    
    print(f"Loaded documents: {len(docs)}")
    for d in docs[:10]:
        print(f"  - {d.metadata['source_path']} | {d.metadata['document_id']} | {d.metadata['loader_type']}")
    
    print(f"\nSkipped: {len(skipped)}")
    for path, reason in skipped:
        print(f"  - {path}: {reason}")