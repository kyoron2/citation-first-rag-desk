# Citation-first RAG Knowledge Desk

LangChain Map **Stage 1–6** graduation project.

> Status: **M0 — project contract drafting**. No business code yet.
> See `docs/00-project-brief.md` ~ `docs/04-rag-design.md` for scope, requirements, architecture and RAG design.

## Boundary

In scope: Stage 1 (v1 architecture) → Stage 6 (Retrieval / RAG).
Out of scope: Stage 7+ (Guardrails / MCP / LangSmith eval / deployment / multi-agent / voice).

## Quickstart (placeholder, not yet runnable)

```bash
cp .env.example .env
# fill in OPENAI_* and EMBEDDING_* values

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Commands below are designed targets, not yet implemented.
# python -m app.cli ingest ./data/raw
# python -m app.cli ask "your question"
# python -m app.cli eval ./eval/questions.yaml
```

## Milestones

See `毕业项目.md` (kept in the parent learning repo) for the full milestone plan.
Current milestone: **M0 — project contract documents**.
