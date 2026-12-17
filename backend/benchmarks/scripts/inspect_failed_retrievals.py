
import json
import sys
from pathlib import Path

# ==========================================
# Add backend directory to Python path
# ==========================================

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from qdrant_client import QdrantClient
from app.config import settings


# ==========================================
# Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_FILE = (
    BASE_DIR / "results" / "hybrid_evaluation.json"
)

COLLECTION = "rag_benchmark_v1"


# ==========================================
# Connect to Qdrant
# ==========================================

client = QdrantClient(
    url=settings.qdrant_url
)


# ==========================================
# Load evaluation results
# ==========================================

if not RESULTS_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation results not found: {RESULTS_FILE}\n"
        "Run evaluate_retrieval.py first."
    )

with RESULTS_FILE.open("r", encoding="utf-8") as f:
    evaluation = json.load(f)

print(f"Loaded evaluation results from: {RESULTS_FILE}")


# ==========================================
# Load indexed chunks from Qdrant
# ==========================================

print("\nLoading chunks from Qdrant...")

chunk_texts = {}
chunk_metadata = {}

offset = None

while True:

    points, next_offset = client.scroll(
        collection_name=COLLECTION,
        limit=256,
        offset=offset,
        with_payload=True,
        with_vectors=False,
    )

    for point in points:

        payload = point.payload or {}

        # Qdrant payload structure:
        # {
        #     "page_content": "...",
        #     "metadata": {
        #         "chunk_id": "...",
        #         "document": "...",
        #         "page": 26
        #     }
        # }

        metadata = payload.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        chunk_id = metadata.get("chunk_id")

        if chunk_id:

            chunk_id = str(chunk_id)

            chunk_texts[chunk_id] = payload.get(
                "page_content", ""
            )

            chunk_metadata[chunk_id] = metadata

    if next_offset is None:
        break

    offset = next_offset


print(f"Loaded {len(chunk_texts)} chunks from Qdrant.")


# ==========================================
# Identify failed questions
# ==========================================

failed_questions = [
    result
    for result in evaluation["results"]
    if result["hit_at_5"] == 0
]

print("\n" + "=" * 80)
print("FAILED RETRIEVAL ANALYSIS")
print("=" * 80)

print(f"Total questions: {evaluation['metrics']['total_questions']}")
print(f"Failed questions: {len(failed_questions)}")
print(f"Successful questions: {len(evaluation['results']) - len(failed_questions)}")


# ==========================================
# Inspect failed questions
# ==========================================

for result in failed_questions:

    question_id = result["question_id"]
    question = result["question"]

    relevant_ids = result["relevant_chunk_ids"]
    retrieved_ids = result["retrieved_chunk_ids"]

    print("\n" + "=" * 80)

    print(f"QUESTION: {question_id}")
    print(f"Question: {question}")

    print("\n" + "-" * 80)
    print("EXPECTED RELEVANT CHUNK")
    print("-" * 80)

    for chunk_id in relevant_ids:

        print(f"\nChunk ID: {chunk_id}")

        metadata = chunk_metadata.get(chunk_id, {})

        print(f"Document: {metadata.get('document', 'Unknown')}")
        print(f"Page: {metadata.get('page', 'Unknown')}")

        text = chunk_texts.get(chunk_id)

        if text is None:
            print("ERROR: Expected chunk not found in Qdrant.")
        else:
            print("\nChunk content:")
            print(text[:1500])

    print("\n" + "-" * 80)
    print("TOP 5 RETRIEVED CHUNKS")
    print("-" * 80)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk_id}")

        metadata = chunk_metadata.get(chunk_id, {})

        print(f"Document: {metadata.get('document', 'Unknown')}")
        print(f"Page: {metadata.get('page', 'Unknown')}")

        text = chunk_texts.get(chunk_id)

        if text is None:
            print("ERROR: Retrieved chunk not found in Qdrant.")
        else:
            print("\nChunk content:")
            print(text[:700])


# ==========================================
# Final summary
# ==========================================

print("\n" + "=" * 80)
print("DIAGNOSTIC SUMMARY")
print("=" * 80)

print(f"Total indexed chunks: {len(chunk_texts)}")
print(f"Failed questions inspected: {len(failed_questions)}")

print("\nDiagnostic completed.")
