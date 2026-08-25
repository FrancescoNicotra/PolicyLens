from pathlib import Path

import pytest

from app.models.chunk import Chunk
from app.models.document import Document
from app.models.document_page import DocumentPage
from app.storage.database import Database
from app.storage.document_catalog import (
    DocumentCatalog,
    DocumentResolutionError,
)
from app.storage.vector_store import VectorStore


def _save_document(
    store: VectorStore,
    document_id: str,
    filename: str,
) -> None:
    document = Document(
        id=document_id,
        filename=filename,
        pages=[DocumentPage(page_number=1, text="Political text")],
    )
    chunk = Chunk(
        id=f"chunk-{document_id}",
        document_id=document_id,
        index=0,
        text="Political text",
        page_start=1,
        page_end=1,
    )
    store.save_document_index(
        document=document,
        file_hash=f"hash-{document_id}",
        chunks=[chunk],
        embeddings=[[1.0, 0.0]],
        model="embed-model",
        chunk_size=100,
        chunk_overlap=10,
        chunker_version=1,
    )


def test_catalog_resolves_partial_human_name(tmp_path: Path):
    database = Database(tmp_path / "database.sqlite3")
    _save_document(
        VectorStore(database),
        "doc-1",
        "programma-generale-futuro-nazionale.pdf",
    )

    document = DocumentCatalog(database).resolve("Futuro Nazionale")

    assert document.id == "doc-1"
    assert document.chunk_count == 1


def test_catalog_selects_the_only_document_without_reference(tmp_path: Path):
    database = Database(tmp_path / "database.sqlite3")
    _save_document(VectorStore(database), "doc-1", "programme.pdf")

    assert DocumentCatalog(database).resolve().id == "doc-1"


def test_catalog_rejects_ambiguous_reference(tmp_path: Path):
    database = Database(tmp_path / "database.sqlite3")
    store = VectorStore(database)
    _save_document(store, "doc-1", "programma-nazionale-a.pdf")
    _save_document(store, "doc-2", "programma-nazionale-b.pdf")

    with pytest.raises(DocumentResolutionError, match="ambiguous"):
        DocumentCatalog(database).resolve("programma nazionale")
