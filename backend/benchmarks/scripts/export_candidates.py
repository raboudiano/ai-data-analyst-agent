import json
from collections import defaultdict
from pathlib import Path

INPUT_FILE = Path("benchmarks/data/chunks.jsonl")
OUTPUT_FILE = Path("benchmarks/data/benchmark_candidates.json")

chunks = []

with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

grouped = defaultdict(list)

for chunk in chunks:
    if len(chunk["text"]) >= 500:
        grouped[chunk["document"]].append(chunk)

candidates = []

for document, document_chunks in grouped.items():

    # Select 8 chunks per document
    selected = document_chunks[:8]

    candidates.extend(selected)

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(candidates, f, indent=2, ensure_ascii=False)

print(f"Exported {len(candidates)} candidate chunks.")
print(f"File: {OUTPUT_FILE}")