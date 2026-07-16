from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import PLANNER_PROMPT
from agent.state import AnalystState


def _message_content(message: Any) -> str:
    if hasattr(message, "content"):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def _last_user_message(state: AnalystState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return ""
    return _message_content(messages[-1])


def _parse_plan(raw: str, fallback: str) -> list[str]:
    text = raw.strip()

    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [fallback]

    if not isinstance(parsed, list):
        return [fallback]

    steps = [str(step).strip() for step in parsed if str(step).strip()]
    if not steps:
        return [fallback]

    return steps[:5]


def make_planner(llm):
    def planner(state: AnalystState) -> dict:
        question = _last_user_message(state)

        response = llm.invoke(
            [
                SystemMessage(content=PLANNER_PROMPT),
                HumanMessage(content=question),
            ]
        )

        plan = _parse_plan(_message_content(response), question)

        return {
            "plan": plan,
            "current_step_index": 0,
            "step_results": [],
            "next_agent": "",
            "final_answer": "",
        }

    return planner