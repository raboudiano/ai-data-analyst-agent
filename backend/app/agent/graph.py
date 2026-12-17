"""The LangGraph agent (same structure as course lab 16).

    START -> agent -> (tools_condition) -> tools -> agent ... -> END

The "agent" node is one model call. If the model asks for tools, the "tools"
node runs them and the result goes back to the agent, until the model answers.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.tools import build_tools
from app.config import settings
from app.ingestion.service import get_upload

SYSTEM_PROMPT = """You are an AI data analyst.
Rules:
1. For ANY number about the table, call describe_dataset first (to learn the
   exact column names) and then query_dataset. Never guess or compute a figure
   yourself.
2. If a tool returns "ERROR: ...", read the message, fix your arguments and try again.
3. For questions about documents (PDF reports, definitions, explanations) call
   search_documents and cite the passages as [S1], [S2]...
4. If the chart tool is used, say what the chart shows in one sentence.
5. If no tool can answer, say so honestly. Do not invent data.
6. Answer in the same language as the question, clearly and briefly."""


def build_graph(file_id: str | None, file_type: str | None, llm: Any):
    tools = build_tools(file_id, file_type)
    model = llm.bind_tools(tools)

    def agent(state: MessagesState):
        response = model.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile()


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


def run_agent(
    question: str,
    file_id: str | None = None,
    llm: Any = None,
) -> dict[str, Any]:
    """Run the agent once and return answer + the steps it took + optional chart."""
    file_type = None
    context_note = ""
    if file_id:
        record = get_upload(file_id)
        if record is None:
            raise FileNotFoundError("Upload not found.")
        file_type = record["file_type"]
        context_note = f"[The user selected the file '{record['filename']}' ({file_type}).]\n"

    if llm is None:
        from app.llm import get_chat_model

        llm = get_chat_model()

    graph = build_graph(file_id, file_type, llm)
    result = graph.invoke(
        {"messages": [HumanMessage(context_note + question)]},
        config={"recursion_limit": settings.agent_recursion_limit},
    )

    steps: list[dict[str, Any]] = []
    chart = None
    pending: dict[str, dict[str, Any]] = {}
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                step = {"tool": call["name"], "args": call["args"], "result_preview": ""}
                pending[call["id"]] = step
                steps.append(step)
        elif isinstance(message, ToolMessage):
            content = _text(message.content)
            step = pending.get(message.tool_call_id)
            if step is not None:
                step["result_preview"] = content[:600]
            if message.name == "make_chart" and not content.startswith("ERROR"):
                try:
                    chart = json.loads(content)
                except json.JSONDecodeError:
                    pass

    final = result["messages"][-1]
    return {"answer": _text(final.content), "steps": steps, "chart": chart}
