from app.rag.engine import _documents_for_file

def test_tabular_content_is_chunked_and_has_metadata():
    docs = _documents_for_file(
        "file-123",
        "sales.csv",
        "Dataset has 2 rows and 2 columns.\nColumns: product (object), revenue (int64)\nPreview:\nA,100\nB,200",
    )
    assert docs
    assert docs[0].metadata["file_id"] == "file-123"
    assert docs[0].metadata["filename"] == "sales.csv"
    assert docs[0].metadata["chunk_index"] == 0

def test_pdf_page_markers_are_preserved():
    docs = _documents_for_file(
        "file-456",
        "report.pdf",
        "[Page 1]\nRevenue was 100.\n\n[Page 2]\nRevenue was 200.",
    )
    assert len(docs) == 2
    assert docs[0].metadata["page"] == 1
    assert docs[1].metadata["page"] == 2
