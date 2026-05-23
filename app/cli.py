import re
import uuid
from pathlib import Path
from collections import Counter
import typer
from langchain_core.messages import ToolMessage, HumanMessage, SystemMessage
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
def chat(thread_id: str = typer.Option(None, help="会话 ID，相同 ID 会共享对话历史；不传则每次自动生成新会话"),debug:bool = typer.Option(False,help="debug模式")) -> None:
    from app.agent.chat_agent import create_chat_agent
    agent = create_chat_agent()
    if thread_id is None:
        thread_id = str(uuid.uuid4())
        typer.echo(f"[会话 ID: {thread_id}]\n")
    while True:
        user_input = typer.prompt("你")
        if user_input.lower() in ["exit", "quit"]:
            break
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": thread_id}}
        )
        typer.echo(f"助手: {result['messages'][-1].content}")
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        if tool_messages:
            typer.echo("\n引用：")
            seen = []
            for tm in tool_messages:
                for chunk_id in re.findall(r"id=([^,)]+)", tm.content):
                    if chunk_id not in seen:
                        seen.append(chunk_id)
            for i, chunk_id in enumerate(seen, 1):
                typer.echo(f"  [{i}] {chunk_id}")
        typer.echo("")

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
            typer.echo(f"    {doc.metadata.get('section', '')}")
@app.command()
def stats() -> None:
    """显示向量库当前状态。"""
    from app.indexing.vector_store import get_vector_store, get_stats
    store = get_vector_store()
    s = get_stats(store)
    for k, v in s.items():
        typer.echo(f"  {k}: {v}")

@app.command()
def memory(thread_id: str = typer.Argument(..., help="会话 ID")) -> None:
    """查看指定 thread 的对话历史和压缩状态。"""
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    
    # 1. 打开 checkpoint 数据库
    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    
    # 2. 读取这个 thread 的 state
    state = checkpointer.get({"configurable": {"thread_id": thread_id}})
    if state is None:
        typer.echo(f"Thread {thread_id} 不存在")
        return
    
    # 3. 拿到 messages 列表
    # state 是 checkpoint dict，messages 在 channel_values 里
    messages = state.get("channel_values", {}).get("messages", [])
    if not messages:
        typer.echo(f"Thread {thread_id} 无消息")
        return
    
    # 4. 统计轮数
    total_turns = len([m for m in messages if isinstance(m, HumanMessage)])
    
    # 5. 找摘要（如果有压缩过）
    summary = next((m.content for m in messages if isinstance(m, SystemMessage)), None)
    
    # 6. 打印
    typer.echo(f"Thread: {thread_id}")
    typer.echo(f"对话轮数: {total_turns}")
    typer.echo(f"总消息数: {len(messages)}")
    if summary:
        typer.echo(f"\n压缩摘要: {summary[:150]}...")
    else:
        typer.echo("\n尚未触发压缩")
    
    typer.echo(f"\n最近 4 条消息:")
    for msg in messages[-4:]:
        content = msg.content[:60] if msg.content else "(无内容)"
        typer.echo(f"  {msg.__class__.__name__}: {content}...")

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
@app.command()
def eval(
    dataset: Path = typer.Argument(..., help="JSONL 数据集路径，如 evals/dataset.jsonl"),
    k: int = typer.Option(5, "--k", help="检索 top-k"),
    output_dir: Path = typer.Option(Path("evals"), "--output-dir", help="报告保存目录"),
) -> None:
    """运行 RAG 评估：检索命中率、引用精度、拒答召回。"""
    from app.evaluation.runner import run_eval
    from app.evaluation.report import print_report, save_report

    if not dataset.exists():
        typer.echo(f"Error: {dataset} not found", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Running eval on {dataset} ...")
    results = run_eval(dataset, k=k)
    print_report(results)
    report_path = save_report(results, output_dir=output_dir)
    typer.echo(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    app()