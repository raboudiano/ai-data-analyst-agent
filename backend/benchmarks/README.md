# Retrieval benchmark

**Data:** 5 public PDFs (`data/*.pdf`), 25 questions in `data/retrieval_benchmark_questions.json`,
each with the chunk id(s) that contain the answer (`answer_bearing_judgments.json`).

**Metrics (top_k = 5):** recall@5, precision@5, hit rate@5, MRR.

| Method | Recall@5 | Precision@5 | Hit rate@5 | MRR |
|---|---|---|---|---|
| Dense (Gemini embeddings, Qdrant) | 0.56 | 0.112 | 0.56 | 0.431 |
| Hybrid (dense + BM25, RRF) | **0.68** | 0.136 | **0.68** | **0.523** |

Precision@5 is low by design: each question has usually one relevant chunk, so 0.2 is the maximum.

## Re-run

Qdrant must be running and `.env` must hold `GEMINI_API_KEY`.

```bash
cd backend
python benchmarks/scripts/extract_chunks.py      # PDFs -> chunks.jsonl
python benchmarks/scripts/index_benchmark.py     # embed + store in collection rag_benchmark_v1
python benchmarks/scripts/evaluate_retrieval.py  # dense  -> results/retrieval_evaluation.json
python benchmarks/scripts/evaluate_hybrid.py     # hybrid -> results/hybrid_evaluation.json
python benchmarks/scripts/inspect_failed_retrievals.py   # which questions failed and why
```

(The benchmark scripts need extra packages: `pip install nltk langchain-community pypdf`.)

Hybrid search is now also used by the application (`app/rag/hybrid.py`, `HYBRID_SEARCH=true` by default).
Set `HYBRID_SEARCH=false` in `.env` to compare with dense-only.

## Limits
- 25 questions is a small sample: differences of a few points are not conclusive.
- Only retrieval is measured. Answer quality (generation) is not evaluated yet.
