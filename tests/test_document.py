from app.models.document import Document
from app.models.document_page import DocumentPage


def test_document_initializes_with_pages():
    doc = Document(
        id="doc-1",
        filename="sample.pdf",
        pages=[
            DocumentPage(page_number=1, text="first page"),
            DocumentPage(page_number=2, text="second page"),
        ],
    )

    assert doc.id == "doc-1"
    assert doc.filename == "sample.pdf"
    assert doc.page_count == 2
    assert doc.text == "first page\n\nsecond page"
