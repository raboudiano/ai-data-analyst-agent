import json
import random
from collections import defaultdict
from pathlib import Path

random.seed(42)

file_path = Path("benchmarks/data/chunks.jsonl")

chunks = []

with file_path.open("r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

grouped = defaultdict(list)

for chunk in chunks:
    # Skip very short chunks such as cover pages
    if len(chunk["text"]) >= 500:
        grouped[chunk["document"]].append(chunk)

print("========== SAMPLES FOR BENCHMARK ==========")

for document, document_chunks in grouped.items():

    selected = random.sample(
        document_chunks,
        min(8, len(document_chunks))
    )

    print(f"\n\nDOCUMENT: {document}")
    print("=" * 100)

    for chunk in selected:
        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Page: {chunk['page']}")
        print(f"Characters: {len(chunk['text'])}")
        print("-" * 80)
        print(chunk["text"])
        print("-" * 80)