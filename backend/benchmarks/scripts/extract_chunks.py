import json
import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("benchmarks/data")
OUTPUT_FILE = Path("benchmarks/data/chunks.jsonl")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

all_chunks = []

for pdf_path in sorted(DATA_DIR.glob("*.pdf")):

    print(f"\nProcessing: {pdf_path.name}")

    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    chunks = splitter.split_documents(pages)

    for chunk in chunks:

        content = chunk.page_content.strip()

        if not content:
            continue

        page = chunk.metadata.get("page", 0)
        start_index = chunk.metadata.get("start_index", 0)

        chunk_id = hashlib.sha256(
            f"{pdf_path.name}|{page}|{start_index}|{content}".encode("utf-8")
        ).hexdigest()[:16]

        record = {
            "chunk_id": chunk_id,
            "document": pdf_path.name,
            "page": page + 1,
            "start_index": start_index,
            "text": content,
        }

        all_chunks.append(record)

    print(f"Chunks created: {len(chunks)}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("\n================================")
print(f"Total chunks: {len(all_chunks)}")
print(f"Saved to: {OUTPUT_FILE}")
print("================================")