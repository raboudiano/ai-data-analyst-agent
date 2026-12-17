
from __future__ import annotations
import time
import re
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings
from app.llm import get_chat_model
from app.rag.hybrid import bm25_rank, rrf_fuse
from app.ingestion.service import get_upload, get_text


class RAGConfigurationError(RuntimeError):
    """Raised when RAG credentials or vector database configuration is missing."""


def _require_settings() -> None:
    if not settings.gemini_api_key:
        raise RAGConfigurationError(
            "GEMINI_API_KEY is missing. Add it to the project .env file."
        )
    if not settings.qdrant_url:
        raise RAGConfigurationError(
            "QDRANT_URL is missing. Configure a local or cloud Qdrant endpoint."
        )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    _require_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.gemini_api_key,
        output_dimensionality=settings.embedding_dimension,
    )


def get_qdrant_client() -> QdrantClient:
    _require_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=qmodels.VectorParams(
                size=settings.embedding_dimension,
                distance=qmodels.Distance.COSINE,
            ),
        )


def get_vector_store() -> QdrantVectorStore:
    client = get_qdrant_client()
    ensure_collection(client)
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )


def _documents_for_file(file_id: str, filename: str, text: str) -> list[Document]:
    """Split extracted content while preserving PDF page numbers where available."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    page_pattern = re.compile(r"(?m)^\[Page (\d+)\]\s*$")
    matches = list(page_pattern.finditer(text))
    sections: list[tuple[int | None, str]] = []

    if matches:
        for index, match in enumerate(matches):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            page_text = text[start:end].strip()
            if page_text:
                sections.append((int(match.group(1)), page_text))
    else:
        sections.append((None, text.strip()))

    documents: list[Document] = []
    chunk_index = 0
    for page_number, section in sections:
        if not section:
            continue
        chunks = splitter.split_text(section)
        for chunk in chunks:
            metadata: dict[str, Any] = {
                "file_id": file_id,
                "filename": filename,
                "source": filename,
                "chunk_index": chunk_index,
                "source_type": "pdf" if page_number is not None else "tabular_or_text",
            }
            if page_number is not None:
                metadata["page"] = page_number
            documents.append(Document(page_content=chunk, metadata=metadata))
            chunk_index += 1
    return documents


def index_file(file_id: str) -> dict[str, Any]:
    record = get_upload(file_id)
    if record is None:
        raise FileNotFoundError("Upload not found.")
    extracted = get_text(file_id)
    if not extracted or not extracted.strip():
        raise ValueError("No extracted text is available for this file.")

    documents = _documents_for_file(file_id, record["filename"], extracted)
    if not documents:
        raise ValueError("The extracted file did not produce any indexable chunks.")

    client = get_qdrant_client()
    ensure_collection(client)

    # Idempotency: remove previous chunks for this file before re-indexing.
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="metadata.file_id",
                        match=qmodels.MatchValue(value=file_id),
                    )
                ]
            )
        ),
        wait=True,
    )

    store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )
    store.add_documents(documents)
    return {
        "file_id": file_id,
        "filename": record["filename"],
        "chunks_indexed": len(documents),
        "collection": settings.qdrant_collection,
        "embedding_model": settings.embedding_model,
        "status": "indexed",
    }


def _doc_key(document: Document) -> str:
    meta = document.metadata
    return f"{meta.get('file_id')}:{meta.get('chunk_index')}"


def merge_hybrid(
    query: str,
    dense: list[tuple[Document, float]],
    corpus: list[Document],
    top_k: int,
) -> list[tuple[Document, float]]:
    """Fuse the dense ranking with a BM25 ranking over `corpus` using RRF."""
    by_key = {_doc_key(d): d for d, _ in dense}
    by_key.update({_doc_key(d): d for d in corpus})
    dense_ranking = [_doc_key(d) for d, _ in dense]
    bm25_ranking = bm25_rank(query, {_doc_key(d): d.page_content for d in corpus})
    fused = rrf_fuse([dense_ranking, bm25_ranking])
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [(by_key[key], fused[key]) for key in best]


def _load_corpus(client: QdrantClient, search_filter) -> list[Document]:
    """Read the stored chunks (text + metadata) so BM25 can score them."""
    corpus: list[Document] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=search_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            text = payload.get("page_content", "")
            if text:
                corpus.append(Document(page_content=text, metadata=payload.get("metadata", {})))
        if offset is None:
            return corpus


def retrieve(query: str, file_id: str | None = None, top_k: int | None = None):
    if not query.strip():
        raise ValueError("Question cannot be empty.")

    store = get_vector_store()
    search_filter = None
    if file_id:
        if get_upload(file_id) is None:
            raise FileNotFoundError("Upload not found.")
        search_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.file_id",
                    match=qmodels.MatchValue(value=file_id),
                )
            ]
        )

    k = top_k or settings.retrieval_top_k
    if not settings.hybrid_search:
        return store.similarity_search_with_score(query, k=k, filter=search_filter)

    dense = store.similarity_search_with_score(
        query, k=max(settings.hybrid_dense_k, k), filter=search_filter
    )
    try:
        corpus = _load_corpus(store.client, search_filter)
    except Exception as exc:  # keep answering with dense results only
        print(f"[RAG] BM25 corpus unavailable, using dense only: {exc}")
        return dense[:k]
    return merge_hybrid(query, dense, corpus, k)


def answer_question(
    query: str,
    file_id: str | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:

    start = time.perf_counter()
    print("[RAG] Starting retrieval...")

    results = retrieve(query, file_id=file_id, top_k=top_k)

    print(f"[RAG] Retrieval finished in {time.perf_counter() - start:.2f}s")

    if not results:
        return {
            "answer": "I could not find relevant information in the indexed documents.",
            "citations": [],
            "retrieved_count": 0,
        }

    context_parts = []
    citations = []

    for index, (document, score) in enumerate(results, start=1):
        metadata = document.metadata

        citation = {
            "id": f"S{index}",
            "file_id": metadata.get("file_id"),
            "filename": metadata.get("filename", "Unknown file"),
            "page": metadata.get("page"),
            "chunk_index": metadata.get("chunk_index"),
            "relevance_score": round(float(score), 4),
        }

        citations.append(citation)

        page_label = f", page {citation['page']}" if citation["page"] else ""

        context_parts.append(
            f"[S{index}] Source: {citation['filename']}{page_label}\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""You are an AI data analyst. Answer the user's question using ONLY
the supplied retrieved context. If the context does not contain the answer,
say that the available documents do not provide enough information.
Do not invent facts, figures, or sources.
Cite every factual claim with the source labels exactly as [S1], [S2], etc.
If sources conflict, explain the conflict and cite both.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{query}

Return a clear, structured answer. Include citations inline."""

    _require_settings()

    llm = get_chat_model()
    print("[RAG] Sending prompt to the chat model...")
    generation_start = time.perf_counter()

    response = llm.invoke(prompt)

    print(
        f"[RAG] Generation finished in "
        f"{time.perf_counter() - generation_start:.2f}s"
    )

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in answer
        )

    return {
        "answer": str(answer),
        "citations": citations,
        "retrieved_count": len(results),
    }