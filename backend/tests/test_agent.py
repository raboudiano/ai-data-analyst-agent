"""Agent tests. No API key needed: the chat model is replaced by a scripted fake."""
import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agent import analysis
from app.agent.analysis import AnalysisError
from app.agent.graph import run_agent
from app.config import settings
from app.main import app

client = TestClient(app)

CSV = (
    b"region,product,revenue,status\n"
    b"North,A,100,Open\nNorth,B,50,Closed\nSouth,A,300,Open\nSouth,B,25,Open\nEast,A,75,Closed\n"
)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")


@pytest.fixture
def file_id():
    r = client.post("/api/v1/uploads", files={"file": ("sales.csv", io.BytesIO(CSV), "text/csv")})
    assert r.status_code == 201
    return r.json()["file_id"]


@pytest.fixture
def df():
    return pd.read_csv(io.BytesIO(CSV))


# ---------------------------------------------------------------- analysis
def test_group_sum_sorted(df):
    out = analysis.run_query(
        df,
        group_by=["region"],
        aggregations=[{"column": "revenue", "func": "sum"}],
        sort_by="sum_revenue",
    )
    assert out["rows"][0] == {"region": "South", "sum_revenue": 325}


def test_filter_and_count(df):
    out = analysis.run_query(
        df,
        filters=[{"column": "status", "op": "==", "value": "Open"}],
        aggregations=[{"column": "revenue", "func": "count"}],
    )
    assert out["rows"][0]["count_revenue"] == 3


def test_numeric_filter(df):
    out = analysis.run_query(df, filters=[{"column": "revenue", "op": ">", "value": 90}])
    assert out["result_rows"] == 2


def test_unknown_column_is_a_clear_error(df):
    with pytest.raises(AnalysisError, match="Unknown column"):
        analysis.run_query(df, group_by=["nope"])


def test_dangerous_operator_rejected(df):
    with pytest.raises(AnalysisError, match="not allowed"):
        analysis.run_query(df, filters=[{"column": "region", "op": "__import__", "value": "x"}])


def test_mean_of_text_rejected(df):
    with pytest.raises(AnalysisError, match="non-numeric"):
        analysis.run_query(df, aggregations=[{"column": "region", "func": "mean"}])


def test_row_limit_is_capped(df, monkeypatch):
    monkeypatch.setattr(settings, "agent_max_rows_returned", 2)
    assert analysis.run_query(df, limit=1000)["returned"] == 2


def test_chart_points(df):
    chart = analysis.build_chart(df, "bar", "region", "revenue", "sum")
    assert chart["points"][0] == {"x": "South", "y": 325.0}


def test_describe(df):
    info = analysis.describe_dataset(df)
    assert info["rows"] == 5
    assert {c["name"] for c in info["columns"]} == {"region", "product", "revenue", "status"}


# ------------------------------------------------------------ agent graph
class ScriptedLLM:
    """Pretends to be the chat model: returns pre-written messages in order."""

    def __init__(self, script):
        self.script = list(script)
        self.seen_tools = []

    def bind_tools(self, tools):
        self.seen_tools = [t.name for t in tools]
        return self

    def invoke(self, messages):
        return self.script.pop(0)


def call(name, args, id_):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_}])


def test_agent_uses_tool_then_answers(file_id):
    llm = ScriptedLLM([
        call("query_dataset", {
            "group_by": ["region"],
            "aggregations": [{"column": "revenue", "func": "sum"}],
            "sort_by": "sum_revenue",
        }, "c1"),
        AIMessage(content="South has the highest revenue (325)."),
    ])
    out = run_agent("Which region has the highest revenue?", file_id=file_id, llm=llm)
    assert "South" in out["answer"]
    assert out["steps"][0]["tool"] == "query_dataset"
    assert '"sum_revenue": 325' in out["steps"][0]["result_preview"]
    assert {"describe_dataset", "query_dataset", "make_chart", "search_documents"} <= set(llm.seen_tools)


def test_agent_recovers_from_tool_error(file_id):
    llm = ScriptedLLM([
        call("query_dataset", {"group_by": ["country"]}, "c1"),
        call("query_dataset", {"group_by": ["region"]}, "c2"),
        AIMessage(content="done"),
    ])
    out = run_agent("count by region", file_id=file_id, llm=llm)
    assert out["steps"][0]["result_preview"].startswith("ERROR: Unknown column")
    assert not out["steps"][1]["result_preview"].startswith("ERROR")


def test_agent_returns_chart(file_id):
    llm = ScriptedLLM([
        call("make_chart", {"chart_type": "bar", "x": "region", "y": "revenue"}, "c1"),
        AIMessage(content="Bar chart of revenue by region."),
    ])
    out = run_agent("chart revenue by region", file_id=file_id, llm=llm)
    assert out["chart"]["type"] == "bar"
    assert len(out["chart"]["points"]) == 3


def test_model_cannot_choose_another_file(file_id):
    """file_id is not a tool argument, so the model cannot pass one."""
    from app.agent.tools import build_tools

    for t in build_tools(file_id, "tabular"):
        assert "file_id" not in t.args


def test_chat_endpoint_without_key_gives_503(file_id, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    r = client.post("/api/v1/agent/chat", json={"question": "hi", "file_id": file_id})
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_chat_unknown_file_is_404():
    r = client.post(
        "/api/v1/agent/chat",
        json={"question": "hi", "file_id": "00000000-0000-0000-0000-000000000000"},
    )
    assert r.status_code == 404
