import json
from pathlib import Path

INPUT_FILE = Path("benchmarks/data/annotation_template.json")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    candidates = json.load(f)

for i, chunk in enumerate(candidates, 1):
    print("=" * 100)
    print(f"CANDIDATE {i}")
    print(f"DOCUMENT: {chunk['document']}")
    print(f"CHUNK ID: {chunk['chunk_id']}")
    print(f"PAGE: {chunk['page']}")
    print("-" * 100)
    print(chunk["text"])
    print()
