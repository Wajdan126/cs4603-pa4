from __future__ import annotations

import os
from pathlib import Path

import mlflow

from agent.graph import build_graph, load_mcp_tools
from config import get_chat_llm
from rag.store import get_retriever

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


llm = get_chat_llm()
retriever = get_retriever()
tools = load_mcp_tools(find_mcp_server())

graph = build_graph(llm=llm, retriever=retriever, tools=tools)

mlflow.models.set_model(graph)