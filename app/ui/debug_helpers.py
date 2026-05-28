import json
import uuid
from typing import Any


def _blank_conversation() -> tuple[str, dict[str, Any]]:
    cid = str(uuid.uuid4())[:8]
    return cid, {"title": "新对话", "messages": []}


def ensure_non_empty_conversations(
    conversations: dict[str, dict[str, Any]],
    current_id: str | None,
) -> tuple[dict[str, dict[str, Any]], str]:
    if conversations:
        if current_id in conversations:
            return conversations, current_id  # type: ignore[arg-type]
        return conversations, next(iter(conversations))

    cid, convo = _blank_conversation()
    return {cid: convo}, cid


def delete_conversation_state(
    conversations: dict[str, dict[str, Any]],
    target_id: str,
    current_id: str | None,
) -> tuple[dict[str, dict[str, Any]], str]:
    updated = dict(conversations)
    updated.pop(target_id, None)
    if current_id == target_id:
        current_id = next(iter(updated), None)
    return ensure_non_empty_conversations(updated, current_id)


def format_debug_rows(results: list[tuple[Any, float]]) -> list[dict[str, Any]]:
    rows = []
    for rank, (doc, score) in enumerate(results, start=1):
        rows.append({
            "rank": rank,
            "score": float(score),
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "section": doc.metadata.get("section", ""),
            "sources": ", ".join(doc.metadata.get("retrieval_sources", [])),
            "ranks": json.dumps(doc.metadata.get("retrieval_rank_positions", {}), ensure_ascii=False),
            "preview": doc.page_content[:300],
        })
    return rows
