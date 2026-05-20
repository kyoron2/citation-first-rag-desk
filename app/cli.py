from pathlib import Path
from collections import Counter
import typer
from app.documents.loaders import load_documents
from app.documents.splitters import split_documents
app = typer.Typer(help="Citation-first RAG Knowledge Desk CLI")


@app.callback()
def main() -> None:
    """Citation-first RAG Knowledge Desk CLI 入口。
    
    提供本地文档加载、切分、索引、检索等命令。
    """
    pass

@app.command()
def search(
    query: str = typer.Argument(..., help="搜索问题"),
    k: int = typer.Option(5, "--k", help="返回的 chunk 数"),
    debug: bool = typer.Option(False, "--debug", help="显示 distance / section / preview"),
    rewrite: bool = typer.Option(False, "--rewrite", help="先用 LLM 改写问题再检索"),
) -> None:
    """语义检索 top_k 相关 chunks。"""
    from app.retrieval.retrievers import retrieve
    from app.retrieval.diagnostics import print_retrieval_results

    actual_query = query
    if rewrite:
        from app.retrieval.query_transform import rewrite_query
        actual_query = rewrite_query(query)
        if actual_query != query:
            typer.echo(f"Rewrite: {query!r} → {actual_query!r}\n")
        query = actual_query
    results = retrieve(actual_query, k=k)

    if debug:
        print_retrieval_results(query, results)
    else:
        # 简洁模式：只列 chunk_id + section
        for i, (doc, _) in enumerate(results, 1):
            typer.echo(f"[{i}] {doc.metadata['chunk_id']}")
            typer.echo(f"    {doc.metadata['section']}")
@app.command()
def stats() -> None:
    """显示向量库当前状态。"""
    from app.indexing.vector_store import get_vector_store, get_stats
    store = get_vector_store()
    s = get_stats(store)
    for k, v in s.items():
        typer.echo(f"  {k}: {v}")

@app.command()
def ask(query: str, k: int = typer.Option(5, "--k", help="返回的 chunk 数"), debug: bool = typer.Option(False, "--debug", help="显示 distance / section / preview")) -> None:
    from app.qa.answer import answer
    result = answer(query=query, k=k)
    typer.echo(result["answer"])
    typer.echo("")
    typer.echo("引用：")
    for i, doc in enumerate(result["chunks"], 1):
        typer.echo(f"  [{i}] {doc.metadata['chunk_id']}  {doc.metadata.get('section', '')}")
    if debug:
        typer.echo("")
        typer.echo("--- chunks preview ---")
        for i, doc in enumerate(result["chunks"], 1):
            typer.echo(f"[{i}] {doc.page_content[:80]!r}")


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="数据目录，如 ./data/raw"),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="只加载不写入向量库（M1 仅支持 dry-run）"),
    show_chunks: bool = typer.Option(False, help="...")
) -> None:
    """加载本地文档并切成 chunks（M2 阶段：只加载不写库）。
    
    递归扫描目录，加载 .md/.txt/.pdf 文件，生成 document_id。
    可选展示切分后的 chunks 统计（数量、长度、section）。
    M3 后支持 --no-dry-run 写入向量库。
    """
    if not path.exists() or not path.is_dir():
        typer.echo(f"Error: {path} is not a directory", err=True)
        raise typer.Exit(code=1)
    docs, skip_files = load_documents(path)
    typer.echo(f"Loaded documents: {len(docs)}")
    counts = Counter(d.metadata["loader_type"] for d in docs)
    for loader_type, n in counts.items():
        typer.echo(f"  {loader_type}: {n}")
    typer.echo(f"Skipped files: {len(skip_files)}")
    for p, reason in skip_files:
        typer.echo(f"  - {p}: {reason}")

    if show_chunks:
        chunks = split_documents(docs) 
        typer.echo(f"Total chunks: {len(chunks)}")
        lengths = [len(c.page_content) for c in chunks]
        typer.echo(f"Length: avg={sum(lengths)/len(lengths):.0f}, min={min(lengths)}, max={max(lengths)}")
        seen_docs = set()
        for c in chunks:
            doc_id = c.metadata["document_id"]
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                typer.echo(f"  {c.metadata['chunk_id']} | section={c.metadata['section']}")
    if not dry_run:
        from app.indexing.ingest import run_ingest
        typer.echo("\nWriting to vector store...")
        result = run_ingest(path)
        typer.echo(f"Chunks added: {result['chunks_added']}")
        typer.echo(f"Stats: {result['stats']}")
if __name__ == "__main__":
    app()