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
from app.qa.answer import answer
from app.indexing.vector_store import get_vector_store, get_stats, list_documents, delete_document
from app.indexing.ingest import ingest_file

st.set_page_config(page_title="RAGsss 知识库", page_icon="📚", layout="centered")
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
    if st.session_state.conversations:
        st.session_state.current_conv_id = next(iter(st.session_state.conversations))
    else:
        cid = str(uuid.uuid4())[:8]
        st.session_state.conversations[cid] = {"title": "新对话", "messages": []}
        st.session_state.current_conv_id = cid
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
    if len(st.session_state.conversations) <= 1:
        return
    del st.session_state.conversations[cid]
    if st.session_state.current_conv_id == cid:
        st.session_state.current_conv_id = next(iter(st.session_state.conversations))
    save_conversations(st.session_state.conversations)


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

# ── 主区域 Tab ───────────────────────────────────────────────
tab_chat, tab_docs = st.tabs(["对话", "文档管理"])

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

# ── Tab 2: 文档管理 ────────────────────────────────────────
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
