
import json
import sys
from pathlib import Path

# Add backend directory to Python import path
BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config import settings


# ==========================================
# Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_FILE = BASE_DIR / "data" / "retrieval_benchmark_questions.json"
RESULTS_DIR = BASE_DIR / "results"

TOP_K = 5

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# Load benchmark
# ==========================================

with BENCHMARK_FILE.open("r", encoding="utf-8") as f:
    questions = json.load(f)

print(f"Loaded {len(questions)} benchmark questions.")


# ==========================================
# Initialize Gemini embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.embedding_model,
    google_api_key=settings.gemini_api_key,
    output_dimensionality=settings.embedding_dimension,
)


# ==========================================
# Connect to Qdrant
# ==========================================

client = QdrantClient(url=settings.qdrant_url)

# IMPORTANT:
# Use the dedicated benchmark collection, not the
# application's default collection.
BENCHMARK_COLLECTION = "rag_benchmark_v1"

vector_store = QdrantVectorStore(
    client=client,
    collection_name=BENCHMARK_COLLECTION,
    embedding=embeddings,
)


# ==========================================
# Helper: Extract chunk ID
# ==========================================

def extract_chunk_id(doc):
    """
    Extract chunk_id from LangChain document metadata.

    Qdrant payload structure:
    {
        "page_content": "...",
        "metadata": {
            "chunk_id": "...",
            "document": "...",
            "page": 26
        }
    }
    """

    metadata = doc.metadata or {}

    # Handle nested metadata
    nested_metadata = metadata.get("metadata", {})

    if isinstance(nested_metadata, dict):
        chunk_id = nested_metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)

    # Handle flat metadata
    chunk_id = metadata.get("chunk_id")

    if chunk_id:
        return str(chunk_id)

    return ""


# ==========================================
# Evaluation
# ==========================================

results = []

recall_scores = []
precision_scores = []
mrr_scores = []
hit_scores = []


for item in questions:

    question_id = item["question_id"]
    question = item["question"]
    relevant_ids = set(item["relevant_chunk_ids"])

    retrieved_docs = vector_store.similarity_search(
        question,
        k=TOP_K,
    )

    retrieved_ids = [
        extract_chunk_id(doc)
        for doc in retrieved_docs
    ]

    # Remove empty IDs before evaluation
    retrieved_ids = [
        chunk_id for chunk_id in retrieved_ids if chunk_id
    ]

    retrieved_relevant = [
        chunk_id for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    ]

    # Recall@5
    recall = (
        len(set(retrieved_relevant)) / len(relevant_ids)
        if relevant_ids else 0
    )

    # Precision@5
    precision = (
        len(set(retrieved_relevant)) / TOP_K
    )

    # Hit Rate@5
    hit = 1 if retrieved_relevant else 0

    # Mean Reciprocal Rank
    reciprocal_rank = 0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    recall_scores.append(recall)
    precision_scores.append(precision)
    hit_scores.append(hit)
    mrr_scores.append(reciprocal_rank)

    results.append({
        "question_id": question_id,
        "question": question,
        "relevant_chunk_ids": sorted(relevant_ids),
        "retrieved_chunk_ids": retrieved_ids,
        "recall_at_5": recall,
        "precision_at_5": precision,
        "hit_at_5": hit,
        "reciprocal_rank": reciprocal_rank,
    })

    print(f"\n{question_id}: {question}")
    print(f"Relevant IDs: {relevant_ids}")
    print(f"Retrieved IDs: {retrieved_ids}")
    print(f"Recall@5: {recall:.2f}")
    print(f"Precision@5: {precision:.2f}")
    print(f"Hit@5: {hit}")
    print(f"RR: {reciprocal_rank:.2f}")


# ==========================================
# Aggregate metrics
# ==========================================

n = len(questions)

metrics = {
    "total_questions": n,
    "top_k": TOP_K,
    "recall_at_5": sum(recall_scores) / n if n else 0,
    "precision_at_5": sum(precision_scores) / n if n else 0,
    "hit_rate_at_5": sum(hit_scores) / n if n else 0,
    "mrr": sum(mrr_scores) / n if n else 0,
}


# ==========================================
# Save results
# ==========================================

output_file = RESULTS_DIR / "retrieval_evaluation.json"

with output_file.open("w", encoding="utf-8") as f:
    json.dump(
        {
            "metrics": metrics,
            "results": results,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )


# ==========================================
# Summary
# ==========================================

print("\n" + "=" * 50)
print("RETRIEVAL BENCHMARK SUMMARY")
print("=" * 50)

for metric, value in metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

print(f"\nDetailed results saved to: {output_file}")
