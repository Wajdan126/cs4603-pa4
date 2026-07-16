from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import RAG_EXTRACT_PROMPT
from agent.state import AnalystState


def _message_content(message: Any) -> str:
    if hasattr(message, "content"):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def _current_step(state: AnalystState) -> str:
    plan = state.get("plan", [])
    index = state.get("current_step_index", 0)
    if index >= len(plan):
        return ""
    return plan[index]


def _retrieve(retriever, query: str):
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    if hasattr(retriever, "get_relevant_documents"):
        return retriever.get_relevant_documents(query)
    return retriever(query)


def format_docs(docs) -> str:
    formatted = []

    for i, doc in enumerate(docs, start=1):
        metadata = getattr(doc, "metadata", {}) or {}
        content = metadata.get("chunk_to_retrieve") or getattr(
            doc, "page_content", str(doc)
        )

        source = metadata.get("source", "unknown source")
        page = metadata.get("page")
        chunk_id = metadata.get("chunk_id")

        citation_parts = [f"source: {source}"]
        if page is not None:
            citation_parts.append(f"p. {page}")
        if chunk_id is not None:
            citation_parts.append(f"chunk: {chunk_id}")

        citation = ", ".join(citation_parts)
        formatted.append(f"[{i}] {content}\n[{citation}]")

    return "\n\n".join(formatted)

def make_rag_agent(retriever, llm):
    def rag_agent(state: AnalystState) -> dict:
        step = _current_step(state)

        docs = _retrieve(retriever, step)
        if not docs:
            result = f"{step}: not found in documents"
        else:
            context = format_docs(docs)
            response = llm.invoke(
                [
                    SystemMessage(content=RAG_EXTRACT_PROMPT),
                    HumanMessage(content=f"Step: {step}\n\nContext:\n{context}"),
                ]
            )
            result = _message_content(response).strip()

        return {
            "step_results": state.get("step_results", []) + [result],
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    return rag_agent