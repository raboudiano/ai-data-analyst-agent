from langchain_core.documents import Document

from app.rag.engine import merge_hybrid
from app.rag.hybrid import bm25_rank, rrf_fuse


def doc(i, text):
    return Document(page_content=text, metadata={"file_id": "f", "chunk_index": i, "filename": "r.pdf"})


def test_bm25_finds_exact_keyword():
    corpus = {"a": "revenue grew in 2022", "b": "ISO 14001 certification risk", "c": "other text"}
    assert bm25_rank("ISO 14001", corpus)[0] == "b"


def test_bm25_ignores_non_matching():
    assert bm25_rank("zebra", {"a": "revenue", "b": "profit"}) == []


def test_rrf_rewards_agreement():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert fused["b"] > fused["c"] and fused["a"] > fused["c"]
    assert fused["d"] < fused["a"]


def test_hybrid_rescues_chunk_that_dense_missed():
    """Dense returns 3 vague chunks; the keyword 'EBITDA' lives in chunk 9."""
    corpus = [doc(i, f"general discussion {i}") for i in range(5)] + [doc(9, "EBITDA margin was 12.4 percent")]
    dense = [(corpus[0], 0.9), (corpus[1], 0.8), (corpus[2], 0.7)]
    result = merge_hybrid("EBITDA margin", dense, corpus, top_k=3)
    kept = [d.metadata["chunk_index"] for d, _ in result]
    assert 9 in kept          # dense alone never returned it
    assert len(result) == 3
