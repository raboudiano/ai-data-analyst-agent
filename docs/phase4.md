# Phase 4 — Agent with safe tools (LangGraph)

Structure (course lab 06/16): `START -> agent -> tools -> agent ... -> END`.

## Tools (`backend/app/agent/tools.py`)
| Tool | Use |
|---|---|
| `describe_dataset()` | rows, column names/types, nulls, min/max/mean |
| `query_dataset(filters, group_by, aggregations, sort_by, ascending, limit)` | any count/sum/mean/top-N |
| `make_chart(chart_type, x, y, func, top_n, title)` | bar/line chart spec rendered by the UI |
| `search_documents(question)` | hybrid RAG over indexed PDFs, returns `[S1]..` passages |

## Safety
- No `exec`/`eval`, no SQL from the model. Allowed filter operators: `== != > >= < <= contains in`;
  allowed functions: `count sum mean median min max nunique`.
- `file_id` is fixed when the tools are built; the model cannot choose another file.
- At most 50 rows returned; `recursion_limit` 12.
- Tool errors are returned as `ERROR: ...` text so the model can correct itself.

## API
`POST /api/v1/agent/chat` with `{ "question": "...", "file_id": "<uuid or null>" }`
returns `{ "answer": "...", "steps": [{tool, args, result_preview}], "chart": {...} | null }`.

## Tests
`backend/tests/test_agent.py` runs the real graph with a scripted fake model (no API key).
