import json
from collections import Counter
from pathlib import Path

file_path = Path("benchmarks/data/chunks.jsonl")

chunks = []

with file_path.open("r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print(f"Total chunks: {len(chunks)}")

counts = Counter(chunk["document"] for chunk in chunks)

print("\nChunks per document:")
for document, count in counts.items():
    print(f"{document}: {count}")

print("\n========== SAMPLE CHUNKS ==========\n")

for chunk in chunks[:3]:
    print(f"ID: {chunk['chunk_id']}")
    print(f"Document: {chunk['document']}")
    print(f"Page: {chunk['page']}")
    print(f"Characters: {len(chunk['text'])}")
    print("-" * 80)
    print(chunk["text"][:800])
    print("-" * 80)

