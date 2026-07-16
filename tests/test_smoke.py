from __future__ import annotations

import os
import sys
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_graph_module_imports():
    """Minimal collection guard: the graph module must import cleanly."""
    from agent.graph import build_graph  # noqa: F401


class FakeLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages: list[Any]):
        system_text = str(messages[0].content)
        human_text = str(messages[-1].content)

        if "planner" in system_text.lower() or "decompose" in system_text.lower():
            return AIMessage(
                content=(
                    '["Retrieve Meridian net revenue in 2023", '
                    '"Calculate a 10% increase on the retrieved revenue"]'
                )
            )

        if "supervisor" in system_text.lower() or "route" in system_text.lower():
            if "calculate" in human_text.lower() or "increase" in human_text.lower():
                return AIMessage(content="mcp_tools")
            return AIMessage(content="rag_agent")

        if "context" in human_text.lower() and "step:" in human_text.lower():
            return AIMessage(
                content=(
                    "Meridian's net revenue in 2023 was ¥16,910 billion "
                    "(source: annual_report.pdf, chunk: fake_chunk_1)."
                )
            )

        if "current step" in human_text.lower() and "prior step results" in human_text.lower():
            return AIMessage(
                content="Calculate a 10% increase on 16910: 16910 * 1.10 = 18601"
            )

        return AIMessage(
            content=(
                "Meridian's net revenue in 2023 was ¥16,910 billion [1]. "
                "After a 10% increase, it would be ¥18,601 billion."
            )
        )


class FakeRetriever:
    def invoke(self, query: str):
        return [
            Document(
                page_content="Meridian net revenue in 2023 was ¥16,910 billion.",
                metadata={
                    "chunk_id": "fake_chunk_1",
                    "chunk_to_retrieve": "Meridian net revenue in 2023 was ¥16,910 billion.",
                    "source": "annual_report.pdf",
                    "page": 1,
                },
            )
        ]


class FakeTool:
    name = "calculator"
    description = "Fake calculator tool"

    def invoke(self, args):
        return "18601"


def test_graph_compiles_and_runs_offline():
    from agent.graph import build_graph

    graph = build_graph(
        llm=FakeLLM(),
        retriever=FakeRetriever(),
        tools=[FakeTool()],
    )

    result = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "What was Meridian's net revenue in 2023, "
                        "and what would it be after a 10% increase?"
                    ),
                }
            ]
        }
    )

    assert len(result["plan"]) == 2
    assert len(result["step_results"]) == 2
    assert "¥16,910 billion" in result["step_results"][0]
    assert "18601" in result["step_results"][1]
    assert result["final_answer"]
    assert "¥18,601 billion" in result["messages"][-1].content