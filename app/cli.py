from pathlib import Path
from collections import Counter
import typer
from app.documents.loaders import load_documents
app = typer.Typer(help="Citation-first RAG Knowledge Desk CLI")
 
@app.callback()
def main():
    """Citation-first RAG Knowledge Desk CLI"""
    pass
@app.command()
def ingest(
    path: Path = typer.Argument(..., help="数据目录，如 ./data/raw"),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="只加载不写入向量库（M1 仅支持 dry-run）"),
):
    """加载本地文档（M1：只加载，不切分、不写库）"""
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
    if not dry_run :
        print("[M3] writing to vector store is not implemented yet")

if __name__ == "__main__":
    app()