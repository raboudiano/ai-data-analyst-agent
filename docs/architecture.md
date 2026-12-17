# Architecture

## Components
- **Next.js** (`frontend/`): upload library, file profile, chat with tool steps and charts.
- **FastAPI** (`backend/app/`): `/uploads`, `/rag`, `/agent` routers.
- **Ingestion**: pandas (CSV/Excel) and PyMuPDF (PDF); each upload stored under `data/uploads/{uuid}/`.
- **RAG**: `RecursiveCharacterTextSplitter` -> Gemini embeddings (768 d) -> Qdrant; hybrid search (dense + BM25 + RRF).
- **Agent**: LangGraph `agent <-> tools` loop with a Groq chat model; tools in `app/agent/`.
- **Qdrant**: vector database (Docker).

## Request flow (agent)
1. Browser sends `{question, file_id}` to `POST /api/v1/agent/chat`.
2. The graph builds tools bound to that file only.
3. The model calls tools (`describe_dataset`, `query_dataset`, `make_chart`, `search_documents`).
4. Tools run validated pandas operations or hybrid retrieval and return JSON/text.
5. The model writes the final answer; the API returns answer, tool steps and optional chart.

## Trust boundaries
- Uploaded files are untrusted (extension, signature and size checks).
- LLM output is data, not authority: it can only call whitelisted tools with validated arguments.
- Secrets stay server-side in `.env`.
