"""LangChain tools for the agent (same idea as course lab 16).

The docstring of each tool is what the model reads to decide when to use it.
`file_id` is NOT a tool argument: it is fixed when the tools are built, so the
model can only ever touch the file the user selected.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel

from app.agent import analysis
from app.agent.analysis import AnalysisError


class Filter(BaseModel):
    column: str
    op: Literal["==", "!=", ">", ">=", "<", "<=", "contains", "in"]
    value: Any


class Aggregation(BaseModel):
    column: str
    func: Literal["count", "sum", "mean", "median", "min", "max", "nunique"]


def build_tools(file_id: str | None, file_type: str | None = None) -> list:
    """Create the tools for one selected file.

    - tabular file  -> dataset tools + search over all indexed documents
    - PDF file      -> search limited to that PDF
    - no file       -> search over all indexed documents
    """
    tools: list = []
    search_scope = file_id if file_type == "pdf" else None

    if file_id is not None and file_type == "tabular":
        def _df():
            return analysis.load_dataframe(file_id)

        @tool
        def describe_dataset() -> str:
            """Describe the selected table: number of rows and, for every column,
            its type, missing values, unique values and min/max/mean or examples.
            Call this FIRST to learn the exact column names."""
            try:
                return json.dumps(analysis.describe_dataset(_df()), default=str)
            except AnalysisError as exc:
                return f"ERROR: {exc}"

        @tool
        def query_dataset(
            filters: list[Filter] | None = None,
            group_by: list[str] | None = None,
            aggregations: list[Aggregation] | None = None,
            sort_by: str | None = None,
            ascending: bool = False,
            limit: int = 20,
        ) -> str:
            """Run a safe analysis on the selected table. Steps: filters -> group_by
            -> aggregations -> sort -> limit. Use it for ANY number (count, total,
            average, top N, ...). Never guess a figure.
            - filters: [{"column": "Status", "op": "==", "value": "Open"}]
              (ops: ==, !=, >, >=, <, <=, contains, in)
            - group_by: ["Region"]
            - aggregations: [{"column": "Revenue", "func": "sum"}]
              (funcs: count, sum, mean, median, min, max, nunique)
              result columns are named func_column, e.g. sum_Revenue
            - sort_by: a column of the RESULT, e.g. "sum_Revenue"
            - limit: max rows to return (at most 50)
            With no group_by/aggregations it returns raw filtered rows."""
            try:
                result = analysis.run_query(
                    _df(),
                    filters=[f.model_dump() if isinstance(f, BaseModel) else f for f in (filters or [])],
                    group_by=group_by,
                    aggregations=[a.model_dump() if isinstance(a, BaseModel) else a for a in (aggregations or [])],
                    sort_by=sort_by,
                    ascending=ascending,
                    limit=limit,
                )
                return json.dumps(result, default=str)
            except AnalysisError as exc:
                return f"ERROR: {exc}"

        @tool
        def make_chart(
            chart_type: Literal["bar", "line"],
            x: str,
            y: str,
            func: Literal["count", "sum", "mean", "median", "min", "max", "nunique"] = "sum",
            top_n: int = 15,
            title: str | None = None,
        ) -> str:
            """Create a chart of `func` of column `y` grouped by column `x`
            (bar = categories, line = ordered values such as dates).
            Use it when the user asks for a chart, plot or graph."""
            try:
                return json.dumps(
                    analysis.build_chart(_df(), chart_type, x, y, func, top_n, title),
                    default=str,
                )
            except AnalysisError as exc:
                return f"ERROR: {exc}"

        tools += [describe_dataset, query_dataset, make_chart]

    @tool
    def search_documents(question: str) -> str:
        """Search the indexed PDF/text documents for passages that answer the
        question (RAG). Returns passages labelled [S1], [S2]... with file and
        page. Cite them in the final answer. Use it for questions about text,
        reports, definitions, policies, or explanations of the data."""
        from app.rag.engine import RAGConfigurationError, retrieve

        try:
            results = retrieve(question, file_id=search_scope, top_k=4)
        except (RAGConfigurationError, FileNotFoundError, ValueError) as exc:
            return f"ERROR: {exc}"
        except Exception as exc:  # e.g. Qdrant not running
            return f"ERROR: document search is unavailable ({exc})"
        if not results:
            return "No relevant passages found (are the documents indexed?)."
        parts = []
        for i, (doc, _score) in enumerate(results, start=1):
            meta = doc.metadata
            page = f", page {meta['page']}" if meta.get("page") else ""
            parts.append(f"[S{i}] {meta.get('filename', 'file')}{page}\n{doc.page_content}")
        return "\n\n".join(parts)

    tools.append(search_documents)
    return tools
