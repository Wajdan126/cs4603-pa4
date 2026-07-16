from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.planner import make_planner
from agent.prompts import MCP_STEP_PROMPT
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH, make_supervisor, route_from_supervisor
from agent.synthesizer import make_synthesizer


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, Any] = {}

    def runner():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()

    if "error" in result:
        raise result["error"]

    return result.get("value")


def _patch_mcp_stdio_for_windows_notebooks():
    import langchain_mcp_adapters.sessions as mcp_sessions
    import mcp.client.stdio as mcp_stdio

    if getattr(mcp_sessions, "_pa4_windows_stdio_patch", False):
        return

    @asynccontextmanager
    async def stdio_client_with_real_stderr(server):
        with open(os.devnull, "w", encoding="utf-8") as errlog:
            async with mcp_stdio.stdio_client(server, errlog=errlog) as streams:
                yield streams

    mcp_sessions.stdio_client = stdio_client_with_real_stderr
    mcp_sessions._pa4_windows_stdio_patch = True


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


def _prior_results(state: AnalystState) -> str:
    results = state.get("step_results", [])
    if not results:
        return "No prior step results."
    return "\n".join(f"{i}. {result}" for i, result in enumerate(results, start=1))


def _normalize_args(args: Any) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _tool_calls(message: Any) -> list:
    calls = getattr(message, "tool_calls", None)
    if calls:
        return calls

    additional_kwargs = getattr(message, "additional_kwargs", {}) or {}
    calls = additional_kwargs.get("tool_calls", [])
    return calls or []


def _tool_name_and_args(call: Any) -> tuple[str, dict]:
    if isinstance(call, dict):
        if "name" in call:
            return str(call.get("name", "")), _normalize_args(call.get("args", {}))

        function = call.get("function", {}) or {}
        return str(function.get("name", "")), _normalize_args(
            function.get("arguments", {})
        )

    return str(getattr(call, "name", "")), _normalize_args(getattr(call, "args", {}))


def _find_tool(tools, name: str):
    for tool in tools:
        if getattr(tool, "name", "") == name:
            return tool
    raise ValueError(f"No MCP tool named {name}")


def _stringify_tool_result(value: Any) -> str:
    if hasattr(value, "content"):
        return _stringify_tool_result(value.content)

    if isinstance(value, tuple):
        return _stringify_tool_result(value[0])

    if isinstance(value, list):
        parts = []
        for item in value:
            parts.append(_stringify_tool_result(item))
        return "\n".join(part for part in parts if part)

    if isinstance(value, dict):
        if "text" in value:
            return str(value["text"])
        if "content" in value:
            return _stringify_tool_result(value["content"])
        return json.dumps(value, ensure_ascii=True)

    return str(value)


def _run_tool(tool, args: dict):
    if hasattr(tool, "ainvoke"):
        return _run_async(tool.ainvoke(args))
    if hasattr(tool, "invoke"):
        return tool.invoke(args)
    return tool(**args)


def load_mcp_tools(server_path: str | None = None):
    _patch_mcp_stdio_for_windows_notebooks()

    from langchain_mcp_adapters.client import MultiServerMCPClient

    if server_path is None:
        server_path = str(Path(__file__).resolve().parents[1] / "tools" / "mcp_server.py")

    client = MultiServerMCPClient(
        {
            "analyst": {
                "command": sys.executable,
                "args": [server_path],
                "transport": "stdio",
            }
        }
    )

    return _run_async(client.get_tools())


def make_mcp_node(tools, llm):
    bound_llm = llm.bind_tools(tools) if tools and hasattr(llm, "bind_tools") else llm

    def mcp_tools(state: AnalystState) -> dict:
        step = _current_step(state)

        response = bound_llm.invoke(
            [
                SystemMessage(content=MCP_STEP_PROMPT),
                HumanMessage(
                    content=(
                        f"Current step:\n{step}\n\n"
                        f"Prior step results:\n{_prior_results(state)}"
                    )
                ),
            ]
        )

        calls = _tool_calls(response)

        if calls:
            name, args = _tool_name_and_args(calls[0])
            tool = _find_tool(tools, name)
            tool_result = _run_tool(tool, args)
            result = f"{step}: {_stringify_tool_result(tool_result)}"
        else:
            result = _message_content(response).strip()
            if not result:
                result = f"{step}: calculation tool did not return a result"

        return {
            "step_results": state.get("step_results", []) + [result],
            "current_step_index": state.get("current_step_index", 0) + 1,
        }

    return mcp_tools


def build_graph(llm=None, retriever=None, tools=None):
    if llm is None:
        from config import get_chat_llm

        llm = get_chat_llm()

    if retriever is None:
        from rag.store import get_retriever

        retriever = get_retriever()

    if tools is None:
        tools = load_mcp_tools()

    builder = StateGraph(AnalystState)

    builder.add_node("planner", make_planner(llm))
    builder.add_node("supervisor", make_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(MCP, make_mcp_node(tools, llm))
    builder.add_node(SYNTH, make_synthesizer(llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            RAG: RAG,
            MCP: MCP,
            SYNTH: SYNTH,
        },
    )
    builder.add_edge(RAG, "supervisor")
    builder.add_edge(MCP, "supervisor")
    builder.add_edge(SYNTH, END)

    return builder.compile()
