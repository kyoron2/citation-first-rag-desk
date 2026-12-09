"""Citation-first RAG 知识库 — Streamlit 聊天界面"""
import json
import os
import sys
import uuid
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.messages import trim_messages
from app.retrieval.retrievers import build_debug_snapshot
from app.qa.answer import answer
from app.indexing.vector_store import get_vector_store, get_stats, list_documents, delete_document
from app.indexing.ingest import ingest_file
from app.ui.debug_helpers import delete_conversation_state
from app.ui.debug_helpers import ensure_non_empty_conversations
from app.ui.debug_helpers import format_debug_rows

st.set_page_config(page_title="Citation-first RAG 知识库", page_icon="📚", layout="centered")
st.title("知识库")

# ── 对话持久化 ───────────────────────────────────────────────
CONV_FILE = PROJECT_DIR / "data" / "conversations.json"


def load_conversations() -> dict:
    if CONV_FILE.exists():
        return json.loads(CONV_FILE.read_text("utf-8"))
    return {}


def save_conversations(convos: dict):
    CONV_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONV_FILE.write_text(json.dumps(convos, ensure_ascii=False, indent=2), "utf-8")


if "conversations" not in st.session_state:
    st.session_state.conversations = load_conversations()
if "current_conv_id" not in st.session_state:
    conversations, current_id = ensure_non_empty_conversations(
        st.session_state.conversations,
        None,
    )
    st.session_state.conversations = conversations
    st.session_state.current_conv_id = current_id
    save_conversations(st.session_state.conversations)


def get_current_messages():
    return st.session_state.conversations[st.session_state.current_conv_id]["messages"]


def new_conversation():
    cid = str(uuid.uuid4())[:8]
    st.session_state.conversations[cid] = {"title": "新对话", "messages": []}
    st.session_state.current_conv_id = cid
    save_conversations(st.session_state.conversations)


def switch_conversation(cid):
    st.session_state.current_conv_id = cid


def delete_conversation(cid):
    conversations, current_id = delete_conversation_state(
        st.session_state.conversations,
        cid,
        st.session_state.current_conv_id,
    )
    st.session_state.conversations = conversations
    st.session_state.current_conv_id = current_id
    save_conversations(st.session_state.conversations)


# ── Agent 对话状态（侧边栏需要） ───────────────────────────
if "agent_conversations" not in st.session_state:
    st.session_state.agent_conversations = {}
if "agent_current_conv_id" not in st.session_state:
    conversations, current_id = ensure_non_empty_conversations(
        st.session_state.agent_conversations,
        None,
    )
    st.session_state.agent_conversations = conversations
    st.session_state.agent_current_conv_id = current_id

# ── 侧边栏 ──────────────────────────────────────────────────
with st.sidebar:
    # ── 对话管理 ──
    st.header("对话")
    if st.button("+ 新对话", use_container_width=True):
        new_conversation()

    for cid, conv in list(st.session_state.conversations.items()):
        is_current = cid == st.session_state.current_conv_id
        title = conv["title"]
        label = f"{'▸ ' if is_current else ''}{title}"

        c1, c2 = st.columns([6, 1])
        c1.button(label, key=f"sw_{cid}", use_container_width=True,
                  on_click=switch_conversation, args=(cid,))
        c2.button("×", key=f"dl_{cid}", on_click=delete_conversation, args=(cid,))

    st.divider()

    # ── Agent 对话管理 ──
    st.header("Agent 对话")

    def agent_new_conversation():
        cid = str(uuid.uuid4())[:8]
        st.session_state.agent_conversations[cid] = {"title": "新对话", "messages": []}
        st.session_state.agent_current_conv_id = cid

    def agent_switch_conversation(cid):
        st.session_state.agent_current_conv_id = cid

    def agent_delete_conversation(cid):
        conversations, current_id = delete_conversation_state(
            st.session_state.agent_conversations,
            cid,
            st.session_state.agent_current_conv_id,
        )
        st.session_state.agent_conversations = conversations
        st.session_state.agent_current_conv_id = current_id

    if st.button("+ 新 Agent 对话", use_container_width=True, key="agent_new_btn"):
        agent_new_conversation()

    for cid, conv in list(st.session_state.agent_conversations.items()):
        is_current = cid == st.session_state.agent_current_conv_id
        title = conv["title"]
        label = f"{'▸ ' if is_current else ''}{title}"

        c1, c2 = st.columns([6, 1])
        c1.button(label, key=f"asw_{cid}", use_container_width=True,
                  on_click=agent_switch_conversation, args=(cid,))
        c2.button("×", key=f"adl_{cid}", on_click=agent_delete_conversation, args=(cid,))

    st.divider()

    # ── 知识库状态 ──
    st.header("知识库状态")
    store = None
    try:
        store = get_vector_store()
        stats = get_stats(store)
        for k, v in stats.items():
            st.metric(k, v)
    except Exception as e:
        st.warning(f"无法加载向量库: {e}")

    st.divider()

    # ── 上传文档 ──
    st.header("上传文档")
    if "upload_result" in st.session_state:
        msg, msg_type = st.session_state.pop("upload_result")
        getattr(st, msg_type)(msg)

    uploaded_files = st.file_uploader(
        "支持 .md / .txt / .pdf",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("入库", type="primary"):
        staging_dir = PROJECT_DIR / "data" / "uploads"
        staging_dir.mkdir(parents=True, exist_ok=True)

        status_box = st.empty()
        status_box.info(f"正在处理 {len(uploaded_files)} 个文件...")

        results = []
        for f in uploaded_files:
            save_path = staging_dir / f.name
            save_path.write_bytes(f.getbuffer())
            try:
                r = ingest_file(save_path)
                results.append((f.name, r))
            except Exception as e:
                results.append((f.name, {"error": str(e)}))

        ok = [(n, d) for n, d in results if d.get("chunks_added", 0) > 0]
        fail = [(n, d) for n, d in results if d.get("error") or d.get("loaded", 0) == 0]

        parts = []
        if ok:
            total_chunks = sum(d["chunks_added"] for _, d in ok)
            parts.append(f"入库完成：{len(ok)} 个文件，共 {total_chunks} 个 chunks")
        if fail:
            names = ", ".join(n for n, _ in fail)
            parts.append(f"失败：{names}")
        if parts:
            msg_type = "success" if ok else "error"
            st.session_state["upload_result"] = ("\n".join(parts), msg_type)

        st.rerun()

def _format_bm25_rows(items: list[dict]) -> list[dict]:
    rows = []
    for rank, item in enumerate(items, start=1):
        rows.append({
            "rank": rank,
            "score": float(item.get("score", 0.0)),
            "chunk_id": item.get("chunk_id", ""),
        })
    return rows


def _render_debug_result_list(rows: list[dict], empty_text: str) -> None:
    if not rows:
        st.info(empty_text)
        return

    for row in rows:
        score_text = f"{row['score']:.4f}"
        label = f"#{row['rank']} · {score_text} · {row['chunk_id']}"
        with st.expander(label, expanded=row["rank"] == 1):
            meta_cols = st.columns([1, 1, 3])
            meta_cols[0].metric("排名", row["rank"])
            meta_cols[1].metric("分数", f"{row['score']:.4f}")
            meta_cols[2].markdown(f"**chunk_id**\n`{row['chunk_id']}`")
            if row.get("section"):
                st.caption(f"section: {row['section']}")
            if row.get("sources"):
                st.caption(f"sources: {row['sources']}")
            if row.get("ranks") and row["ranks"] != "{}":
                st.caption(f"rank positions: {row['ranks']}")
            if row.get("preview"):
                st.code(row["preview"], language=None)


# ── 主区域 Tab ───────────────────────────────────────────────
tab_chat, tab_agent, tab_docs, tab_debug = st.tabs(["对话", "Agent", "文档管理", "检索调试"])

# ── Tab 1: 对话 ─────────────────────────────────────────────
with tab_chat:
    messages = get_current_messages()

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"引用来源 ({len(msg['citations'])} 个 chunk)"):
                    for i, c in enumerate(msg["citations"], 1):
                        st.markdown(f"**[{i}]** `{c['chunk_id']}` — {c['section']}")
                        st.code(c["preview"], language=None)

    if query := st.chat_input("输入你的问题..."):
        messages.append({"role": "user", "content": query})

        # 自动标题：第一条消息时更新
        conv = st.session_state.conversations[st.session_state.current_conv_id]
        if conv["title"] == "新对话":
            conv["title"] = query[:15]

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("检索中..."):
                try:
                    lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"]) for m in messages[:-1]]
                    lc_history = trim_messages(lc_history, max_tokens=3000, token_counter=len, strategy="last")
                    result = answer(query=query, k=5, history=lc_history)
                    answer_text = result["answer"]
                    chunks = result["chunks"]
                except Exception as e:
                    answer_text = f"出错了: {e}"
                    chunks = []

            st.markdown(answer_text)

            citations = []
            if chunks:
                with st.expander(f"引用来源 ({len(chunks)} 个 chunk)"):
                    for i, doc in enumerate(chunks, 1):
                        chunk_id = doc.metadata.get("chunk_id", "unknown")
                        section = doc.metadata.get("section", "")
                        st.markdown(f"**[{i}]** `{chunk_id}` — {section}")
                        st.code(doc.page_content, language=None)
                        citations.append({"chunk_id": chunk_id, "section": section, "preview": doc.page_content})

        messages.append({
            "role": "assistant",
            "content": answer_text,
            "citations": citations,
        })

        save_conversations(st.session_state.conversations)

# ── Tab 2: Agent ──────────────────────────────────────────
with tab_agent:
    from app.agent.chat_agent import create_chat_agent

    # Agent 实例（缓存，避免 rerun 重复创建）
    if "chat_agent" not in st.session_state:
        st.session_state.chat_agent = create_chat_agent()
    agent = st.session_state.chat_agent

    agent_convos = st.session_state.agent_conversations
    agent_cid = st.session_state.agent_current_conv_id
    agent_msgs = agent_convos[agent_cid]["messages"]

    # 渲染历史消息
    for msg in agent_msgs:
        render_role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(render_role):
            if msg["type"] == "user":
                st.markdown(msg["content"])
            elif msg["type"] == "tool_call":
                st.caption(f"调用工具: `{msg['tool_name']}`")
            elif msg["type"] == "tool_result":
                with st.expander("检索结果"):
                    st.code(msg["content"], language=None)
            elif msg["type"] == "answer":
                st.markdown(msg["content"])

    # 用户输入
    if query := st.chat_input("问 Agent 任何问题...", key="agent_input"):
        # 存用户消息
        agent_msgs.append({"role": "user", "type": "user", "content": query})

        # 自动标题
        if agent_convos[agent_cid]["title"] == "新对话":
            agent_convos[agent_cid]["title"] = query[:15]

        # 调用 agent（用对话 ID 作为 thread_id）
        with st.spinner("Agent 思考中..."):
            try:
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": query}]},
                    config={"configurable": {"thread_id": f"st-agent-{agent_cid}"}},
                )
                all_messages = result["messages"]
            except Exception as e:
                all_messages = [{"role": "assistant", "content": f"出错了: {e}"}]

        # 存储 agent 返回的所有消息（只保留最后一条有内容的 AIMessage 作为回答）
        for m in all_messages:
            cls_name = m.__class__.__name__
            if cls_name == "AIMessage":
                if hasattr(m, "tool_calls") and m.tool_calls:
                    for tc in m.tool_calls:
                        agent_msgs.append({
                            "role": "assistant", "type": "tool_call",
                            "content": "", "tool_name": tc["name"],
                        })
            elif cls_name == "ToolMessage":
                agent_msgs.append({
                    "role": "tool", "type": "tool_result",
                    "content": m.content,
                })

        # 只取最后一条有 content 的 AIMessage 作为最终回答
        for m in reversed(all_messages):
            if m.__class__.__name__ == "AIMessage" and m.content:
                agent_msgs.append({
                    "role": "assistant", "type": "answer",
                    "content": m.content,
                })
                break

        st.rerun()

# ── Tab 3: 文档管理 ────────────────────────────────────────
with tab_docs:
    if store is None:
        st.warning("向量库未加载")
    else:
        doc_map = list_documents(store)
        if not doc_map:
            st.info("暂无文档，请在侧边栏上传。")
        else:
            for did, chunk_ids in doc_map.items():
                short_name = did.split("::")[0]
                with st.expander(f"{short_name}  —  {len(chunk_ids)} chunks"):
                    data = store.get(ids=chunk_ids)
                    for cid, content, meta in zip(data["ids"], data["documents"], data["metadatas"]):
                        section = meta.get("section", "")
                        st.markdown(f"**{cid}** {('— ' + section) if section else ''}")
                        st.code(content, language=None)
                    if st.button("删除此文档", key=f"del_{did}"):
                        n = delete_document(store, did)
                        st.success(f"已删除 {short_name}，移除 {n} 个 chunks")
                        st.rerun()


# ── Tab 4: 检索调试 ────────────────────────────────────────
with tab_debug:
    st.subheader("Hybrid Search 调试台")
    st.caption("输入一个查询，同时查看向量检索、BM25 和混合检索的结果差异。")

    with st.form("retrieval_debug_form"):
        debug_query = st.text_input("查询词", value=st.session_state.get("debug_query", "RunnableConfig"))
        debug_k = st.slider("Top K", min_value=1, max_value=10, value=5)
        run_debug = st.form_submit_button("开始调试", type="primary")

    if run_debug:
        st.session_state.debug_query = debug_query
        with st.spinner("正在拉取检索结果..."):
            try:
                st.session_state.debug_snapshot = build_debug_snapshot(debug_query, k=debug_k)
            except Exception as exc:
                st.session_state.debug_snapshot_error = str(exc)
                st.session_state.debug_snapshot = None
            else:
                st.session_state.debug_snapshot_error = None

    if st.session_state.get("debug_snapshot_error"):
        st.error(st.session_state["debug_snapshot_error"])

    snapshot = st.session_state.get("debug_snapshot")
    if snapshot:
        st.write(f"当前查询：`{snapshot['query']}`")

        summary_cols = st.columns(3)
        summary_cols[0].metric("向量命中", len(snapshot["vector"]))
        summary_cols[1].metric("BM25 命中", len(snapshot["bm25"]))
        summary_cols[2].metric("混合结果", len(snapshot["hybrid"]))

        st.divider()

        subtab_vector, subtab_bm25, subtab_hybrid = st.tabs(["向量检索", "BM25", "混合检索"])

        with subtab_vector:
            st.caption("语义相似度召回结果。适合看 embedding 检索到底抓到了哪些 chunk。")
            _render_debug_result_list(
                format_debug_rows(snapshot["vector"]),
                "没有向量检索结果。",
            )

        with subtab_bm25:
            st.caption("关键词匹配结果。适合排查术语、类名、API 名称是否被命中。")
            _render_debug_result_list(
                _format_bm25_rows(snapshot["bm25"]),
                "没有 BM25 结果，可能索引尚未建立或没有关键词命中。",
            )

        with subtab_hybrid:
            st.caption("RRF 融合后的最终结果。这里最适合看 sources 和 rank positions。")
            _render_debug_result_list(
                format_debug_rows(snapshot["hybrid"]),
                "没有混合检索结果。",
            )
