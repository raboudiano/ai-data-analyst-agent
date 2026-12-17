
import json
import sys
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings

BASE_DIR = Path(__file__).resolve().parents[1]
CHUNKS_PATH = BASE_DIR / "data" / "chunks.jsonl"

COLLECTION_NAME = "rag_benchmark_v1"
BATCH_SIZE = 32
WAIT_SECONDS = 65


def load_chunks():
    documents = []

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)

            documents.append(
                Document(
                    page_content=chunk["text"],
                    metadata={
                        "chunk_id": chunk["chunk_id"],
                        "document": chunk["document"],
                        "page": chunk["page"],
                        "start_index": chunk["start_index"],
                    },
                )
            )

    return documents


def get_existing_chunk_ids(client):
    existing_ids = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            metadata = point.payload.get("metadata", {})
            chunk_id = metadata.get("chunk_id")

            if chunk_id:
                existing_ids.add(chunk_id)

        if offset is None:
            break

    return existing_ids


def main():
    print("=" * 55)
    print("RESUMABLE ENTERPRISE RAG INDEXING")
    print("=" * 55)

    documents = load_chunks()
    print(f"Total benchmark chunks: {len(documents)}")

    client = QdrantClient(url=settings.qdrant_url)

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Collection {COLLECTION_NAME} does not exist."
        )

    # Find previously indexed chunks
    existing_ids = get_existing_chunk_ids(client)

    print(f"Already indexed: {len(existing_ids)}")

    remaining = [
        doc for doc in documents
        if doc.metadata["chunk_id"] not in existing_ids
    ]

    print(f"Remaining chunks: {len(remaining)}")

    if not remaining:
        print("All chunks are already indexed.")
        return

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.gemini_api_key,
        output_dimensionality=settings.embedding_dimension,
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    for i in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[i:i + BATCH_SIZE]

        try:
            vector_store.add_documents(batch)

            completed = min(i + len(batch), len(remaining))

            print(
                f"Indexed {completed}/{len(remaining)} "
                f"remaining chunks"
            )

        except Exception as error:
            message = str(error).lower()

            if (
                "429" in message
                or "resource_exhausted" in message
                or "quota exceeded" in message
            ):
                print("\nGemini quota exhausted.")
                print("Stopping safely. Existing vectors are preserved.")
                print("Run this script again after quota reset.")
                return

            raise

        if i + BATCH_SIZE < len(remaining):
            print(f"Waiting {WAIT_SECONDS} seconds...")
            time.sleep(WAIT_SECONDS)

    final_count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count

    print("\nINDEXING SUMMARY")
    print(f"Expected: {len(documents)}")
    print(f"Indexed: {final_count}")
    print(f"Remaining: {len(documents) - final_count}")


if __name__ == "__main__":
    main()
