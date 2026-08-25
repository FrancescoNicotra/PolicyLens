import pytest

from app.storage.document_catalog import IndexedDocument
from app.utils.document_selector import (
    DocumentSelectionCancelled,
    select_document,
)


def _document(document_id: str, filename: str) -> IndexedDocument:
    return IndexedDocument(
        id=document_id,
        filename=filename,
        title=None,
        page_count=100,
        chunk_count=200,
    )


class FakeCatalog:
    def __init__(self, documents: list[IndexedDocument]) -> None:
        self.documents = documents
        self.references: list[str] = []

    def list_indexed(self) -> list[IndexedDocument]:
        return self.documents

    def resolve(self, reference: str) -> IndexedDocument:
        self.references.append(reference)
        reference = reference.casefold()
        matches = [
            document
            for document in self.documents
            if reference in document.filename.casefold()
        ]
        if len(matches) != 1:
            from app.storage.document_catalog import DocumentResolutionError

            raise DocumentResolutionError("No unique match")
        return matches[0]


def test_selector_automatically_uses_only_document():
    document = _document("doc-1", "programme-a.pdf")

    selected = select_document(FakeCatalog([document]))

    assert selected is document


def test_selector_displays_menu_and_accepts_number():
    documents = [
        _document("doc-1", "programme-a.pdf"),
        _document("doc-2", "programme-b.pdf"),
    ]
    output: list[str] = []

    selected = select_document(
        FakeCatalog(documents),
        read=lambda _: "2",
        write=output.append,
    )

    assert selected.id == "doc-2"
    rendered = "\n".join(output)
    assert "1. Programme A" in rendered
    assert "2. Programme B" in rendered


def test_selector_accepts_a_partial_name():
    documents = [
        _document("doc-1", "futuro-nazionale.pdf"),
        _document("doc-2", "altro-programma.pdf"),
    ]
    catalog = FakeCatalog(documents)

    selected = select_document(
        catalog,
        read=lambda _: "futuro",
        write=lambda _: None,
    )

    assert selected.id == "doc-1"
    assert catalog.references == ["futuro"]


def test_selector_can_be_cancelled():
    catalog = FakeCatalog(
        [
            _document("doc-1", "programme-a.pdf"),
            _document("doc-2", "programme-b.pdf"),
        ]
    )

    with pytest.raises(DocumentSelectionCancelled):
        select_document(
            catalog,
            read=lambda _: "esci",
            write=lambda _: None,
        )
