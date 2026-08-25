import pytest

from app.ingestion.chunker import chunk_document
from app.models.document import Document
from app.models.document_page import DocumentPage


def test_chunker_preserves_page_attribution():
    document = Document(
        id="doc-1",
        filename="sample.pdf",
        pages=[
            DocumentPage(page_number=1, text="A normal first sentence."),
            DocumentPage(page_number=2, text="A normal second sentence."),
        ],
    )

    chunks = chunk_document(document, chunk_size=200, overlap=20)

    assert len(chunks) == 1
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2


def test_chunker_rejects_invalid_overlap():
    document = Document(id="doc-1", filename="sample.pdf")

    with pytest.raises(ValueError, match="smaller"):
        chunk_document(document, chunk_size=100, overlap=100)
