from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.prompts import SYNTHESIZER_PROMPT
from agent.state import AnalystState


def _message_content(message: Any) -> str:
    if hasattr(message, "content"):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def _original_question(state: AnalystState) -> str:
    messages = state.get("messages", [])
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            return _message_content(message)
        if isinstance(message, dict) and message.get("role") == "user":
            return _message_content(message)
    return _message_content(messages[-1]) if messages else ""


def make_synthesizer(llm):
    def synthesizer(state: AnalystState) -> dict:
        question = _original_question(state)
        step_results = state.get("step_results", [])

        if step_results:
            results_text = "\n".join(
                f"{i}. {result}" for i, result in enumerate(step_results, start=1)
            )
        else:
            results_text = "No step results were produced."

        response = llm.invoke(
            [
                SystemMessage(content=SYNTHESIZER_PROMPT),
                HumanMessage(
                    content=f"Question: {question}\n\nStep results:\n{results_text}"
                ),
            ]
        )

        final_answer = _message_content(response).strip()

        return {
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
        }

    return synthesizer