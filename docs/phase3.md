# Phase 3 — RAG with Gemini and Qdrant

## Components
- LangChain `RecursiveCharacterTextSplitter` for chunking
- `GoogleGenerativeAIEmbeddings` with `gemini-embedding-001` (768 dimensions)
- Qdrant dense vector collection with cosine distance
- `ChatGoogleGenerativeAI` for grounded answer generation
- Citation metadata: file ID, filename, page number (PDF), chunk index

## Start Qdrant
From the repository root:
```bash
docker compose -f docker-compose.qdrant.yml up -d
```
Qdrant dashboard/API: http://localhost:6333/dashboard

## Configure environment
Copy `.env.phase3.example` values into the existing root `.env`. Keep secrets out of Git.
The backend settings load the root `.env` file.

## API
- `POST /api/v1/rag/index/{file_id}` — chunk, embed and store one uploaded file
- `POST /api/v1/rag/ask` — retrieve relevant chunks and generate an answer

Example request:
```json
{
  "question": "What is the average revenue?",
  "file_id": "UUID_FROM_UPLOAD",
  "top_k": 5
}
```

## Notes
- Re-indexing a file removes its previous vectors first (idempotent indexing).
- PDF page markers are preserved as page metadata.
- CSV/Excel content is indexed from the extracted schema and preview text produced in Phase 2. It does not yet index every row of large datasets; SQL/Pandas analytical tools will be added in a later phase.
- This phase uses dense semantic retrieval. Benchmarking retrieval and generation quality belongs to the evaluation phase.
- For production, add authentication, rate limits, tenant isolation, robust retry handling and secret management.
