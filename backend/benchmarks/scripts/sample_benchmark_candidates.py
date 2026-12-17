import json
import random
from collections import defaultdict
from pathlib import Path

INPUT_FILE = Path("benchmarks/data/chunks.jsonl")
OUTPUT_FILE = Path("benchmarks/data/annotation_template.json")

random.seed(42)

chunks = []

with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        chunk = json.loads(line)
        if len(chunk["text"].strip()) >= 500:
            chunks.append(chunk)

grouped = defaultdict(list)

for chunk in chunks:
    grouped[chunk["document"]].append(chunk)

candidates = []

for document, document_chunks in sorted(grouped.items()):
    # Sample chunks across the document, not just the beginning.
    selected = random.sample(document_chunks, min(8, len(document_chunks)))

    for chunk in selected:
        candidates.append({
            "document": chunk["document"],
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "question": ""
        })

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(candidates, f, indent=2, ensure_ascii=False)

print(f"Total candidates: {len(candidates)}")

for document in sorted(grouped):
    count = sum(c["document"] == document for c in candidates)
    print(f"{document}: {count} candidates")

print(f"Saved to: {OUTPUT_FILE}")
