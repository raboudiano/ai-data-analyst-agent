# Technical Report — AI Data Analyst Agent

## 1. Introduction
Analysts often need quick answers from two kinds of material: tables (CSV/Excel) and documents (PDF reports).
Chatting with an LLM about such files is risky: it may invent numbers, or cite things that are not in the document.
This project builds an assistant that answers questions over uploaded tables and PDFs while keeping every number
traceable: figures come from tools that run on the data, and document answers carry citations (file + page).

Objectives:
1. Ingest CSV, Excel and text PDF files with validation and metadata.
2. Answer document questions with retrieval-augmented generation (RAG) and citations.
3. Answer table questions with an agent that uses safe, validated tools instead of generating code.
4. Provide a web interface and measure retrieval quality with a benchmark.

## 2. Requirements
**Functional**
- Upload, list, inspect and delete files (CSV, XLSX, XLS, PDF; ≤ 20 MB).
- Index a file for search; ask questions with cited answers.
- Ask questions about a table: counts, sums, averages, top-N, filters, charts.
- Show how an answer was produced (the tool calls).

**Non-functional**
- Safety: no execution of model-generated code; validated tool arguments; capped output.
- Secrets in environment variables only.
- Reproducibility: pinned benchmark data, stored metrics, tests that run without API keys.

## 3. Architecture and technology choices
| Part | Technology | Why |
|---|---|---|
| Frontend | Next.js + TypeScript | simple upload/chat UI, SVG charts without extra libraries |
| Backend | FastAPI + pydantic | typed API, automatic Swagger docs |
| Parsing | pandas, PyMuPDF | reliable CSV/Excel/PDF extraction |
| Embeddings | Gemini `gemini-embedding-001` (768 d) | multilingual dense vectors |
| Vector DB | Qdrant (Docker) | persistent vector search with metadata filters |
| Chat model | Groq `openai/gpt-oss-120b` via LangChain | fast tool-calling model used in the course labs |
| Agent | LangGraph `StateGraph` + `ToolNode` | explicit agent ⇄ tools loop with a recursion limit |

See `docs/architecture.md` for the request flow and trust boundaries.

## 4. Data ingestion and document management
- Extension, file signature (PDF `%PDF-`, XLSX `PK`, XLS OLE) and size are validated; files are stored under a UUID folder
  with `original.*`, `metadata.json` and `extracted.txt`.
- Tables: schema (types, nulls, unique counts, numeric statistics) and a preview. PDFs: text per page with `[Page n]` markers;
  scanned PDFs (no text) are rejected (no OCR).
- **Chunking:** `RecursiveCharacterTextSplitter`, 1000 characters, 150 overlap, split per page so each chunk keeps its page number.
- **Metadata / citations:** `file_id`, `filename`, `page`, `chunk_index`. Answers cite `[S1]`, `[S2]`… mapped to file and page.
- **Idempotent indexing:** previous vectors of a file are deleted before re-indexing.
- **Hybrid retrieval:** dense top-20 from Qdrant + BM25 ranking over the stored chunks, merged with Reciprocal Rank Fusion
  (`score = Σ 1/(60+rank)`).

## 5. Agent design and tools
The agent follows the LangGraph pattern `agent → tools → agent … → END`. Tools:
`describe_dataset`, `query_dataset`, `make_chart`, `search_documents` (see `docs/phase4.md`).

Design decisions:
- **Constrained query language instead of code generation.** The model fills a structured spec
  (filters, group_by, aggregations, sort, limit). Operators and functions are whitelisted; columns are validated.
  Executing generated Python/SQL was rejected because it cannot be made safe with simple checks.
- **The file is bound outside the model.** `file_id` is not a tool argument, so prompt injection inside a document cannot redirect
  the tools to another upload.
- **Self-correction.** Errors are returned as text (`ERROR: Unknown column…`), letting the model repair its call.
- **Transparency.** The API returns every tool call and a result preview; the UI shows them under each answer.

Limitations: one table sheet (the first) is analysed for Excel; no joins across files; no conversation memory yet.

## 6. Evaluation methodology
**Retrieval benchmark.** 5 public PDFs, 25 questions, each with exactly one answer-bearing chunk (annotated in
`backend/benchmarks/data/answer_bearing_judgments.json`). Metrics at k = 5: recall, precision, hit rate, MRR.
Two methods compared on the same questions and the same index (`rag_benchmark_v1`): dense only, and dense + BM25 with RRF
(restricted to the question's source PDF).

**Software tests.** 27 pytest tests: ingestion, chunking, hybrid retrieval components, analysis functions (including rejection of
unsafe operators and unknown columns) and the whole agent graph driven by a scripted fake model, so they need neither API keys nor Qdrant.

**Not evaluated:** answer quality (generation), latency and cost, and agent accuracy on a labelled set of table questions.

## 7. Results and discussion
| Method | Recall@5 | Precision@5 | Hit rate@5 | MRR |
|---|---|---|---|---|
| Dense | 0.56 | 0.112 | 0.56 | 0.431 |
| Hybrid (dense + BM25 + RRF) | 0.68 | 0.136 | 0.68 | 0.523 |

(Precision@5 has a maximum of 0.2 here because every question has one relevant chunk.)

- Hybrid retrieval found the relevant chunk for 17 of 25 questions versus 14 for dense. It fixed Q002, Q014 and Q022
  (e.g. Q002 asks for exact figures — "operating income and operating margin in 2022" — where keyword matching helps) and lost none.
- 8 questions fail with both methods (Q006, Q009, Q010, Q011, Q013, Q015, Q017, Q021). These need error analysis
  (`scripts/inspect_failed_retrievals.py`); plausible causes are answers split across chunks or questions phrased far from the text,
  but this was not verified.
- With 25 questions the sample is small; the +12-point gain is encouraging, not conclusive.
- The app uses hybrid retrieval by default (`HYBRID_SEARCH=true`).

## 8. Conclusion and future work
The project delivers an end-to-end assistant: validated ingestion, cited hybrid RAG, a safe tool-calling agent for tables, a chat UI,
a retrieval benchmark and an automated test suite. Hybrid search improved recall@5 from 0.56 to 0.68.

Future work, in suggested order:
1. Cross-encoder **reranking** of the top-20 candidates (course lab 04-rag/16).
2. **Error analysis** of the 8 failing questions; try different chunk sizes.
3. **Generation evaluation** (faithfulness and correctness) and a labelled set of table questions for the agent.
4. **Conversation memory** so follow-up questions work.
5. Authentication, per-user isolation, rate limits, OCR for scanned PDFs, multi-sheet Excel support.
