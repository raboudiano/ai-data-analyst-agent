"""Safe data analysis helpers.

The LLM never writes Python or SQL. It only fills in a small, validated
"query spec" (filters, group_by, aggregations...). Everything here is plain
pandas code that WE wrote, so the model cannot run anything unexpected.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.config import settings
from app.ingestion.service import get_upload, resolve_id

ALLOWED_OPS = {"==", "!=", ">", ">=", "<", "<=", "contains", "in"}
ALLOWED_FUNCS = {"count", "sum", "mean", "median", "min", "max", "nunique"}
ALLOWED_CHARTS = {"bar", "line"}


class AnalysisError(ValueError):
    """A clear, user-facing error (the agent can read it and retry)."""


# ----------------------------------------------------------------- loading
def load_dataframe(file_id: str) -> pd.DataFrame:
    record = get_upload(file_id)
    if record is None:
        raise AnalysisError("Upload not found.")
    if record["file_type"] != "tabular":
        raise AnalysisError("This file is a PDF, not a table. Use search_documents instead.")
    parsed = resolve_id(file_id)
    path: Path = settings.upload_dir / parsed / f"original{record['extension']}"
    if record["extension"] == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="cp1252")
    sheet = record["content_metadata"].get("analysis_sheet") or 0
    return pd.read_excel(path, sheet_name=sheet)


# --------------------------------------------------------------- describing
def describe_dataset(df: pd.DataFrame) -> dict[str, Any]:
    columns = []
    for name in df.columns:
        s = df[name]
        info: dict[str, Any] = {
            "name": str(name),
            "dtype": str(s.dtype),
            "nulls": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            info["min"] = _plain(s.min())
            info["max"] = _plain(s.max())
            info["mean"] = _plain(round(float(s.mean()), 4)) if len(s.dropna()) else None
        else:
            info["examples"] = [str(v) for v in s.dropna().unique()[:5]]
        columns.append(info)
    return {"rows": int(len(df)), "columns": columns}


# ------------------------------------------------------------------ querying
def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _check_column(df: pd.DataFrame, name: str) -> str:
    if name not in df.columns:
        raise AnalysisError(
            f"Unknown column '{name}'. Available columns: {', '.join(map(str, df.columns))}"
        )
    return name


def _apply_filter(df: pd.DataFrame, flt: dict[str, Any]) -> pd.DataFrame:
    column = _check_column(df, flt.get("column", ""))
    op = flt.get("op")
    value = flt.get("value")
    if op not in ALLOWED_OPS:
        raise AnalysisError(f"Operator '{op}' is not allowed. Use one of {sorted(ALLOWED_OPS)}.")
    s = df[column]
    try:
        if op == "contains":
            return df[s.astype(str).str.contains(str(value), case=False, na=False, regex=False)]
        if op == "in":
            values = value if isinstance(value, list) else [value]
            return df[s.isin(values)]
        if pd.api.types.is_numeric_dtype(s):
            value = float(value)
        elif pd.api.types.is_datetime64_any_dtype(s):
            value = pd.to_datetime(value)
        elif op in {"==", "!="}:
            value = str(value)
            s = s.astype(str)
        if op == "==":
            return df[s == value]
        if op == "!=":
            return df[s != value]
        if op == ">":
            return df[s > value]
        if op == ">=":
            return df[s >= value]
        if op == "<":
            return df[s < value]
        return df[s <= value]
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"Filter on '{column}' failed: {exc}") from exc


def run_query(
    df: pd.DataFrame,
    filters: list[dict[str, Any]] | None = None,
    group_by: list[str] | None = None,
    aggregations: list[dict[str, str]] | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
    limit: int = 20,
) -> dict[str, Any]:
    """Filter -> group -> aggregate -> sort -> limit. Returns plain rows."""
    max_rows = settings.agent_max_rows_returned
    limit = max(1, min(int(limit), max_rows))

    data = df
    for flt in filters or []:
        data = _apply_filter(data, flt)
    matched = int(len(data))

    group_by = [_check_column(df, c) for c in (group_by or [])]
    aggregations = aggregations or []

    if aggregations or group_by:
        if not aggregations:
            aggregations = [{"column": group_by[0], "func": "count"}]
        named: dict[str, tuple[str, str]] = {}
        for agg in aggregations:
            column = _check_column(df, agg.get("column", ""))
            func = agg.get("func")
            if func not in ALLOWED_FUNCS:
                raise AnalysisError(
                    f"Function '{func}' is not allowed. Use one of {sorted(ALLOWED_FUNCS)}."
                )
            if func in {"sum", "mean", "median"} and not pd.api.types.is_numeric_dtype(df[column]):
                raise AnalysisError(f"Cannot compute {func} of non-numeric column '{column}'.")
            named[f"{func}_{column}"] = (column, func)
        if group_by:
            result = data.groupby(group_by, dropna=False).agg(**named).reset_index()
        else:
            result = pd.DataFrame([{k: data[c].agg(f) for k, (c, f) in named.items()}])
    else:
        result = data

    if sort_by:
        if sort_by not in result.columns:
            raise AnalysisError(
                f"Cannot sort by '{sort_by}'. Result columns: {', '.join(map(str, result.columns))}"
            )
        result = result.sort_values(sort_by, ascending=ascending)

    total = int(len(result))
    rows = [
        {str(k): _plain(v) for k, v in row.items()}
        for row in result.head(limit).to_dict(orient="records")
    ]
    return {"rows_matched_by_filters": matched, "result_rows": total,
            "returned": len(rows), "rows": rows}


# ------------------------------------------------------------------- charts
def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: str,
    y: str,
    func: str = "sum",
    top_n: int = 15,
    title: str | None = None,
) -> dict[str, Any]:
    if chart_type not in ALLOWED_CHARTS:
        raise AnalysisError(f"chart_type must be one of {sorted(ALLOWED_CHARTS)}.")
    _check_column(df, x)
    _check_column(df, y)
    if func not in ALLOWED_FUNCS:
        raise AnalysisError(f"Function '{func}' is not allowed. Use one of {sorted(ALLOWED_FUNCS)}.")
    if func in {"sum", "mean", "median"} and not pd.api.types.is_numeric_dtype(df[y]):
        raise AnalysisError(f"Cannot compute {func} of non-numeric column '{y}'.")
    grouped = df.groupby(x, dropna=True)[y].agg(func)
    grouped = grouped.sort_index() if chart_type == "line" else grouped.sort_values(ascending=False)
    grouped = grouped.head(max(1, min(int(top_n), 30)))
    return {
        "type": chart_type,
        "title": title or f"{func} of {y} by {x}",
        "x_label": x,
        "y_label": f"{func}({y})",
        "points": [{"x": str(k), "y": _plain(float(v))} for k, v in grouped.items()],
    }
