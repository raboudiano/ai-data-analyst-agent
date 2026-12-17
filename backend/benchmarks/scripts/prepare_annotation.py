import json
from pathlib import Path

INPUT_FILE = Path("benchmarks/data/benchmark_candidates.json")
OUTPUT_FILE = Path("benchmarks/data/annotation_template.json")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    chunks = json.load(f)

template = []

for chunk in chunks:
    template.append({
        "document": chunk["document"],
        "chunk_id": chunk["chunk_id"],
        "page": chunk["page"],
        "text": chunk["text"],
        "question": "",
    })

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(template, f, indent=2, ensure_ascii=False)

print(f"Annotation template created with {len(template)} chunks.")
print(f"Saved to: {OUTPUT_FILE}")