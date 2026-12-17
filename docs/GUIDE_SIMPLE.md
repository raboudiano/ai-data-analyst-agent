# Simple guide: how the project works (and which course lab each part comes from)

## The idea in one minute

You upload a file. Then you ask a question in plain language.

- If the file is a **table** (CSV/Excel), an **agent** answers by calling small, safe
  tools that compute the numbers with pandas. The model never invents numbers.
- If the file is a **PDF**, the app **retrieves** the best passages (RAG) and the
  model answers from them, with citations like `[S1]` (file + page).

```
Browser (Next.js)
   │  question + selected file
   ▼
FastAPI  ──►  /api/v1/agent/chat
                 │
                 ▼
           LangGraph agent:   agent ──► tools ──► agent ──► ... ──► answer
                                          │
              ┌───────────────────────────┼────────────────────────┐
              ▼                           ▼                        ▼
       describe_dataset            query_dataset / make_chart   search_documents
       (columns, types)            (safe pandas, no exec)       (hybrid RAG on Qdrant)
```

## Where each course lab is used

| Course lab (teacher's repo) | What it teaches | Where it is in this project |
|---|---|---|
| 01 / 03 / 04 prompt templates | Write clear instructions for the model | `SYSTEM_PROMPT` in `backend/app/agent/graph.py`; the RAG prompt in `backend/app/rag/engine.py` (`answer_question`) |
| 04-rag `10-init_qdrant`, `11-qdrant_retreival` | Chunk text, embed it, store it in Qdrant, search it | `index_file()` and `retrieve()` in `backend/app/rag/engine.py` |
| 04-rag `14-adding_metadata` | Keep file/page info with each chunk | Chunk metadata (`file_id`, `filename`, `page`, `chunk_index`) → used for citations |
| 04-rag `15-using_bm25`, `15bis-dense_vs_sparse_vs_hybrid` | Keyword search + meaning search together | `backend/app/rag/hybrid.py` (BM25 + RRF), used by `retrieve()` |
| 04-rag `16-including_reranking` | Re-order results with a cross-encoder | **Not added yet** (optional next step, see below) |
| 03 `08-langchain_tools` | A tool = function + docstring + typed arguments | `backend/app/agent/tools.py` |
| 06 `15-first_graph`, `16-tool_agent` | `StateGraph`: agent ⇄ tools loop | `build_graph()` in `backend/app/agent/graph.py` (same structure as lab 16) |
| 05 Evaluation | Questions + relevant chunks → recall, precision, MRR | `backend/benchmarks/` (25 questions on 5 PDFs) |

## The agent loop (lab 16), step by step

1. `agent` node: the model reads the question and the tool descriptions.
2. If it wants data, it answers with a **tool call**, e.g. `query_dataset(group_by=["region"], aggregations=[{"column":"revenue","func":"sum"}])`.
3. `tools` node: **our** code runs that call and returns JSON.
4. Back to `agent`: the model reads the result and either calls another tool or writes the final answer.
5. `recursion_limit` (12) stops infinite loops.

If a tool returns `ERROR: Unknown column 'x'...`, the model reads it and fixes its call.
The tests check this behaviour with a scripted fake model (`backend/tests/test_agent.py`).

## Why it is safe

- The model **cannot run Python or SQL**. It only fills a small form (filters, group_by,
  aggregations); only allowed operators and functions are accepted.
- `file_id` is **not** a tool argument: the model can only touch the file you selected.
- Results are capped at 50 rows; columns are validated before use.
- Uploaded files are validated (extension, signature, size ≤ 20 MB).
- Secrets live in `.env` only (ignored by git).

## Hybrid search, in plain words

- **Dense** search finds passages with a similar *meaning* (embeddings).
- **BM25** finds passages sharing the same *words* (good for numbers, names, "ISO 14001").
- **RRF** merges the two rankings: a passage ranked high by both wins.
- On your 25-question benchmark: recall@5 **0.56 → 0.68**, MRR **0.43 → 0.52**.

## Ideas for next steps (optional)

1. **Reranking** (lab 16 in 04-rag): retrieve 20, re-score with a cross-encoder, keep 5.
2. **Query rewriting** (lab 13): rewrite the question before searching.
3. **Generation evaluation** (lab 05): LLM-as-judge on answer quality.
4. **Chat memory** (lab 07): send previous turns so follow-up questions work.
