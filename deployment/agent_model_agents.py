from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
import mlflow.langchain
from mlflow.entities import SpanType
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentChunk, ChatAgentMessage, ChatAgentResponse

from agent.graph import build_graph, load_mcp_tools
from config import get_chat_llm
from rag.store import get_retriever

mlflow.langchain.autolog()

REQUIRED_ENV_VARS = [
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_MODEL",
    "VECTOR_SEARCH_ENDPOINT",
    "VECTOR_SEARCH_INDEX",
    "EMBEDDINGS_ENDPOINT",
]

missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
if missing:
    raise OSError(
        "Missing required environment variables for deployed model: "
        + ", ".join(missing)
    )


def find_mcp_server() -> str:
    here = Path(__file__).resolve()
    roots = [
        here.parent,
        here.parent / "code",
        here.parents[1],
        here.parents[1] / "code",
        Path.cwd(),
        Path.cwd() / "code",
    ]

    for root in roots:
        candidate = root / "tools" / "mcp_server.py"
        if candidate.exists():
            return str(candidate)

    raise OSError(
        "MCP server not found. Checked: "
        + ", ".join(str(root / "tools" / "mcp_server.py") for root in roots)
    )


def message_content(message: Any) -> str:
    if hasattr(message, "content"):
        return str(message.content)

    if isinstance(message, dict):
        return str(message.get("content", ""))

    return str(message)


llm = get_chat_llm()
retriever = get_retriever()
tools = load_mcp_tools(find_mcp_server())
graph = build_graph(llm=llm, retriever=retriever, tools=tools)


class DocumentAnalystAgent(ChatAgent):
    @mlflow.trace(name="document_analyst_agent", span_type=SpanType.AGENT)
    def predict(
        self,
        messages: list[ChatAgentMessage],
        context=None,
        custom_inputs=None,
    ) -> ChatAgentResponse:
        graph_messages = [
            {"role": message.role, "content": message.content or ""}
            for message in messages
        ]
        result = graph.invoke({"messages": graph_messages})

        final_answer = result.get("final_answer")
        if not final_answer:
            result_messages = result.get("messages") or []
            final_answer = (
                message_content(result_messages[-1]) if result_messages else str(result)
            )

        return ChatAgentResponse(
            messages=[
                ChatAgentMessage(
                    role="assistant",
                    content=str(final_answer),
                    id=str(uuid4()),
                )
            ]
        )

    @mlflow.trace(name="document_analyst_agent_stream", span_type=SpanType.AGENT)
    def predict_stream(
        self,
        messages: list[ChatAgentMessage],
        context=None,
        custom_inputs=None,
    ) -> Generator[ChatAgentChunk, None, None]:
        response = self.predict(messages, context, custom_inputs)

        for message in response.messages:
            yield ChatAgentChunk(
                delta=message,
                finish_reason="stop",
            )


agent = DocumentAnalystAgent()

mlflow.models.set_model(agent)
