from pathlib import Path

import numpy as np
import pytest

from app.models.chunk import Chunk
from app.models.document import Document
from app.models.document_page import DocumentPage
from app.storage.database import Database
from app.storage.vector_store import VectorStore


def _document_and_chunks() -> tuple[Document, list[Chunk]]:
    document = Document(
        id="doc-1",
        filename="sample.pdf",
        pages=[DocumentPage(page_number=1, text="First page")],
    )
    chunks = [
        Chunk(
            id="chunk-1",
            document_id=document.id,
            index=0,
            text="First chunk",
            page_start=1,
            page_end=1,
        ),
        Chunk(
            id="chunk-2",
            document_id=document.id,
            index=1,
            text="Second chunk",
            page_start=1,
            page_end=1,
        ),
    ]
    return document, chunks


def test_document_index_round_trip(tmp_path: Path):
    store = VectorStore(Database(tmp_path / "database.sqlite3"))
    document, chunks = _document_and_chunks()

    store.save_document_index(
        document=document,
        file_hash="hash-1",
        chunks=chunks,
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        model="test-model",
        chunk_size=100,
        chunk_overlap=10,
        chunker_version=1,
    )

    loaded = store.load_document_index(document.id)

    assert loaded.chunks == chunks
    assert loaded.model == "test-model"
    assert loaded.dimensions == 2
    np.testing.assert_array_equal(
        loaded.embeddings,
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    assert store.get_indexed_document_id(
        "hash-1", "test-model", 100, 10, 1
    ) == document.id


def test_rejects_inconsistent_embedding_dimensions(tmp_path: Path):
    store = VectorStore(Database(tmp_path / "database.sqlite3"))
    document, chunks = _document_and_chunks()

    with pytest.raises(ValueError, match="same dimensions"):
        store.save_document_index(
            document=document,
            file_hash="hash-1",
            chunks=chunks,
            embeddings=[[1.0, 0.0], [1.0]],
            model="test-model",
            chunk_size=100,
            chunk_overlap=10,
            chunker_version=1,
        )

    assert store.get_document_id("hash-1") is None


def test_reindex_replaces_previous_configuration(tmp_path: Path):
    store = VectorStore(Database(tmp_path / "database.sqlite3"))
    document, chunks = _document_and_chunks()

    store.save_document_index(
        document, "hash-1", chunks, [[1.0, 0.0], [0.0, 1.0]],
        "model-a", 100, 10, 1,
    )

    replacement = document.model_copy(update={"id": "doc-2"})
    replacement_chunks = [
        chunk.model_copy(
            update={
                "id": f"replacement-{chunk.index}",
                "document_id": replacement.id,
            }
        )
        for chunk in chunks
    ]
    store.save_document_index(
        replacement,
        "hash-1",
        replacement_chunks,
        [[1.0, 0.0], [0.0, 1.0]],
        "model-b",
        100,
        10,
        1,
    )

    assert store.get_document_id("hash-1") == replacement.id
    with pytest.raises(LookupError):
        store.load_document_index(document.id)
