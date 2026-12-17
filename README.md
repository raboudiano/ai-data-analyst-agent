# AI Data Analyst Agent

Upload a CSV, Excel or PDF file and ask questions in plain language.

- **Tables (CSV/Excel):** a LangGraph agent calls safe pandas tools (describe, query, chart).
  The model never runs code and never invents numbers.
- **PDFs:** hybrid RAG (Gemini embeddings + BM25 + RRF on Qdrant) with citations (file + page).

New to the project? Read [`docs/GUIDE_SIMPLE.md`](docs/GUIDE_SIMPLE.md) (explained with the course labs).

## Status

| Phase | Content | State |
|---|---|---|
| 1 | FastAPI + Next.js scaffold, Qdrant in Docker | done |
| 2 | CSV/Excel/PDF ingestion and metadata | done |
| 3 | RAG with Qdrant, citations, hybrid search | done |
| 4 | LangGraph agent with safe tools | done |
| 5 | Chat UI with tool steps and charts | done |
| 6 | Retrieval benchmark (25 questions) | done, results in `backend/benchmarks/results/` |
| 7 | Tests, report, docs | done (`docs/technical_report.md`) |

## Prerequisites
- Python 3.11+, Node.js 20+, Docker Desktop
- A Gemini API key (embeddings): https://aistudio.google.com/apikey
- A Groq API key (chat model): https://console.groq.com/keys

## 1. Configure secrets (once)

```bash
cp .env.example .env      # then open .env and paste your keys
```

`.env` is ignored by git. **Never put a real key in `.env.example`.**

## 2. Start Qdrant

```bash
docker compose up -d qdrant
```
Dashboard: http://localhost:6333/dashboard

## 3. Backend (Git Bash)

```bash
cd backend
python -m venv .venv
source .venv/Scripts/activate        # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-phase3.txt -r requirements-phase4.txt
uvicorn app.main:app --reload --port 8000
```
Swagger: http://127.0.0.1:8000/docs

## 4. Frontend (second terminal)

```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:3000

## 5. Use it

1. Upload a CSV/Excel/PDF file.
2. Click the file to select it.
3. For a **PDF**, click **Index for search** first (this stores its chunks in Qdrant).
4. Ask a question. Open "tool calls" under an answer to see exactly how it was computed.

Examples for a sales table: "Which region has the highest revenue?", "How many open orders per product?",
"Show a bar chart of revenue by region".

## API summary

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/uploads` | upload + ingest a file |
| `GET /api/v1/uploads`, `GET/DELETE /api/v1/uploads/{id}` | list / details / delete |
| `POST /api/v1/rag/index/{file_id}` | chunk + embed + store a file |
| `POST /api/v1/rag/ask` | RAG answer with citations |
| `POST /api/v1/agent/chat` | agent answer `{answer, steps, chart}` |

## Tests

```bash
cd backend
pytest        # 27 tests, no API key or Qdrant needed
```

## Benchmarks

See [`backend/benchmarks/README.md`](backend/benchmarks/README.md).
Result on 25 questions over 5 PDFs: dense recall@5 = 0.56, hybrid recall@5 = 0.68.

## Engineering notes
- Never execute model-generated Python or SQL. Tools validate every argument.
- Keep API keys in `.env`, out of Git. If a key leaks, revoke it immediately.
- Treat uploaded files as untrusted input.
- For production add authentication, rate limits, per-user isolation and OCR for scanned PDFs.

## Team split (3 students)
1. Backend and data processing: API, validation, pandas tools.
2. AI engineering: RAG, Qdrant, LangGraph agent.
3. Frontend and evaluation: Next.js UI, benchmark.
