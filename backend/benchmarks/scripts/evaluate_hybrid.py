
import json
import re
import math
import sys
from pathlib import Path
from collections import Counter
from nltk.stem import PorterStemmer

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from app.config import settings


# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_FILE = BASE_DIR / "data" / "retrieval_benchmark_questions.json"
RESULTS_DIR = BASE_DIR / "results"

COLLECTION = "rag_benchmark_v1"
TOP_K = 5
DENSE_K = 20
RRF_K = 60

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Load questions
with BENCHMARK_FILE.open(encoding="utf-8") as f:
    questions = json.load(f)

print(f"Loaded {len(questions)} questions.")


# Connect to Qdrant
client = QdrantClient(url=settings.qdrant_url)

embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.embedding_model,
    google_api_key=settings.gemini_api_key,
    output_dimensionality=settings.embedding_dimension,
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION,
    embedding=embeddings,
)


# Load existing chunks from Qdrant (no embedding calls)
documents = {}
chunk_documents = {}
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
        metadata = payload.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        chunk_id = metadata.get(
            "chunk_id", payload.get("chunk_id", "")
        )

        content = payload.get("page_content", "")
        document_name = metadata.get("document")

        if chunk_id and content and document_name:
            chunk_id = str(chunk_id)
            documents[chunk_id] = content
            chunk_documents[chunk_id] = document_name

    if next_offset is None:
        break

    offset = next_offset

print(f"Loaded {len(documents)} chunks from Qdrant.")
print(f"Loaded {len(chunk_documents)} document mappings.")


# BM25 implementation
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


corpus = {
    chunk_id: tokenize(content)
    for chunk_id, content in documents.items()
}


def bm25_search(query, target_document):
    query_terms = set(tokenize(query))

    # Restrict corpus to the target PDF
    filtered_corpus = {
        chunk_id: tokens
        for chunk_id, tokens in corpus.items()
        if chunk_documents.get(chunk_id) == target_document
    }

    if not filtered_corpus:
        print(f"WARNING: No chunks found for {target_document}")
        return []

    N = len(filtered_corpus)
    avgdl = (
        sum(map(len, filtered_corpus.values())) / N
    )

    document_frequencies = Counter()

    for tokens in filtered_corpus.values():
        document_frequencies.update(set(tokens))

    scores = {}

    k1 = 1.5
    b = 0.75

    for chunk_id, tokens in filtered_corpus.items():
        frequencies = Counter(tokens)
        doc_length = len(tokens)
        score = 0.0

        for term in query_terms:
            tf = frequencies[term]
            df = document_frequencies[term]

            if tf == 0:
                continue

            idf = math.log(
                1 + (N - df + 0.5) / (df + 0.5)
            )

            denominator = tf + k1 * (
                1 - b + b * doc_length / avgdl
            )

            score += idf * (
                tf * (k1 + 1) / denominator
            )

        scores[chunk_id] = score

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )


# Extract chunk ID from retrieved documents
def extract_chunk_id(doc):
    metadata = doc.metadata or {}
    nested = metadata.get("metadata", {})

    if isinstance(nested, dict):
        chunk_id = nested.get("chunk_id")
        if chunk_id:
            return str(chunk_id)

    return str(metadata.get("chunk_id", ""))


# Hybrid evaluation
results = []
recalls, precisions, hits, reciprocal_ranks = [], [], [], []

for item in questions:
    question_id = item["question_id"]
    question = item["question"]
    target_document = item["document"]
    relevant_ids = set(item["relevant_chunk_ids"])

    # Filter by source PDF
    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.document",
                match=models.MatchValue(value=target_document),
            )
        ]
    )

    # Dense retrieval: Gemini + Qdrant
    dense_docs = vector_store.similarity_search(
        question,
        k=DENSE_K,
        filter=document_filter,
    )

    dense_ids = [
        extract_chunk_id(doc)
        for doc in dense_docs
    ]

    dense_ids = [x for x in dense_ids if x]

    # Local BM25 retrieval, restricted to the same PDF
    bm25_ids = bm25_search(question, target_document)

    # Reciprocal Rank Fusion
    rrf_scores = {}

    for ranking in [dense_ids, bm25_ids]:
        for rank, chunk_id in enumerate(ranking, start=1):
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (RRF_K + rank)
            )

    retrieved_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )[:TOP_K]

    relevant_found = [
        x for x in retrieved_ids if x in relevant_ids
    ]

    recall = (
        len(set(relevant_found)) / len(relevant_ids)
        if relevant_ids else 0
    )

    precision = len(set(relevant_found)) / TOP_K
    hit = int(bool(relevant_found))

    rr = 0
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            rr = 1 / rank
            break

    recalls.append(recall)
    precisions.append(precision)
    hits.append(hit)
    reciprocal_ranks.append(rr)

    results.append({
        "question_id": question_id,
        "document": target_document,
        "question": question,
        "relevant_chunk_ids": sorted(relevant_ids),
        "retrieved_chunk_ids": retrieved_ids,
        "recall_at_5": recall,
        "precision_at_5": precision,
        "hit_at_5": hit,
        "reciprocal_rank": rr,
    })

    print(
        f"{question_id}: Recall={recall:.2f}, "
        f"Precision={precision:.2f}, RR={rr:.2f}"
    )


# Metrics
n = len(questions)

metrics = {
    "total_questions": n,
    "top_k": TOP_K,
    "recall_at_5": sum(recalls) / n if n else 0,
    "precision_at_5": sum(precisions) / n if n else 0,
    "hit_rate_at_5": sum(hits) / n if n else 0,
    "mrr": sum(reciprocal_ranks) / n if n else 0,
}

output_file = RESULTS_DIR / "hybrid_evaluation.json"

with output_file.open("w", encoding="utf-8") as f:
    json.dump(
        {"metrics": metrics, "results": results},
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\nDOCUMENT-FILTERED HYBRID RETRIEVAL RESULTS")

for key, value in metrics.items():
    print(
        f"{key}: {value:.4f}"
        if isinstance(value, float)
        else f"{key}: {value}"
    )

print(f"\nSaved to: {output_file}")
