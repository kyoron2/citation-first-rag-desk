from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from app.documents.metadata import make_document_id, attach_base_metadata, SUPPORTED_EXTENSIONS
 
def load_documents(data_dir: Path) -> tuple[list[Document], list[tuple[Path, str]]]:
    """
    返回 (loaded_docs, skipped_files)
    skipped_files 是 [(path, reason), ...]
    """
    allow_files = []
    skip_files = []
    
    for file_path in data_dir.rglob("*"):
        if not file_path.is_file():
            skip_files.append((file_path, "not a file"))
            continue
        
        if file_path.name.startswith("."):
            skip_files.append((file_path, "hidden file"))
            continue
        
        try:
            if file_path.suffix == ".md":
                docs = TextLoader(str(file_path), autodetect_encoding=True).load()
                content = docs[0].page_content
                document_id = make_document_id(file_path, content)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "markdown")
                allow_files.extend(docs)
            
            elif file_path.suffix == ".pdf":
                docs = PyPDFLoader(str(file_path)).load()
                full_text = "\n".join(d.page_content for d in docs)
                document_id = make_document_id(file_path, full_text)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "pdf")
                allow_files.extend(docs)
            
            elif file_path.suffix == ".txt":
                docs = TextLoader(str(file_path), autodetect_encoding=True).load()
                content = docs[0].page_content
                document_id = make_document_id(file_path, content)
                for d in docs:
                    attach_base_metadata(d, file_path, document_id, "txt")
                allow_files.extend(docs)
            
            else:
                skip_files.append((file_path, "unsupported file"))
        
        except Exception as e:
            skip_files.append((file_path, f"load error: {e}"))
    
    return allow_files, skip_files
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