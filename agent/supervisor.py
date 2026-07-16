from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import SUPERVISOR_PROMPT
from agent.state import AnalystState

RAG = "rag_agent"
MCP = "mcp_tools"
SYNTH = "synthesizer"


def _message_content(message: Any) -> str:
    if hasattr(message, "content"):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def _fallback_route(step: str) -> str:
    text = step.lower()
    calculation_terms = [
        "calculate",
        "compute",
        "growth",
        "cagr",
        "compound",
        "percent",
        "percentage",
        "%",
        "increase",
        "decrease",
        "difference",
        "compare",
        "larger",
        "smaller",
        "convert",
        "ratio",
        "project",
        "after",
    ]
    if any(term in text for term in calculation_terms):
        return MCP
    return RAG


def make_supervisor(llm):
    def supervisor(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        current_step_index = state.get("current_step_index", 0)

        if current_step_index >= len(plan):
            return {"next_agent": SYNTH}

        current_step = plan[current_step_index]

        try:
            response = llm.invoke(
                [
                    SystemMessage(content=SUPERVISOR_PROMPT),
                    HumanMessage(content=current_step),
                ]
            )
            route = _message_content(response).strip().lower()
            if route == RAG:
                return {"next_agent": RAG}
            if route == MCP:
                return {"next_agent": MCP}
        except Exception:
            pass

        return {"next_agent": _fallback_route(current_step)}

    return supervisor


def route_from_supervisor(state: AnalystState) -> str:
    return state.get("next_agent", SYNTH)