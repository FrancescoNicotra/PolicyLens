from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.models.chunk import Chunk
from app.models.document import Document
from app.storage.database import Database


@dataclass(frozen=True, slots=True)
class DocumentIndex:
    chunks: list[Chunk]
    embeddings: np.ndarray
    model: str
    dimensions: int
    chunk_size: int
    chunk_overlap: int
    chunker_version: int


class VectorStore:
    def __init__(
        self,
        database: Database,
    ) -> None:
        self.database = database

    def save_document_index(
        self,
        document: Document,
        file_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        model: str,
        chunk_size: int,
        chunk_overlap: int,
        chunker_version: int,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot save an index with no chunks")
        if any(chunk.document_id != document.id for chunk in chunks):
            raise ValueError("All chunks must belong to the document")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Invalid chunk_overlap")

        embedding_rows, dimensions = self._prepare_embedding_rows(
            chunks=chunks,
            embeddings=embeddings,
            model=model,
        )

        with self.database.connect() as connection:
            existing = connection.execute(
                "SELECT id FROM documents WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
            if existing is not None:
                connection.execute(
                    "DELETE FROM documents WHERE id = ?",
                    (existing["id"],),
                )

            connection.execute(
                """
                INSERT INTO documents (
                    id, filename, title, file_hash, page_count
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    document.filename,
                    document.title,
                    file_hash,
                    document.page_count,
                ),
            )
            connection.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, chunk_index, text,
                    page_start, page_end, section
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.index,
                        chunk.text,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.section,
                    )
                    for chunk in chunks
                ],
            )
            connection.executemany(
                """
                INSERT INTO embeddings (
                    chunk_id, model, dimensions, vector
                ) VALUES (?, ?, ?, ?)
                """,
                embedding_rows,
            )
            connection.execute(
                """
                INSERT INTO document_indexes (
                    document_id, embedding_model, dimensions,
                    chunk_size, chunk_overlap, chunker_version
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    model,
                    dimensions,
                    chunk_size,
                    chunk_overlap,
                    chunker_version,
                ),
            )

    @staticmethod
    def _prepare_embedding_rows(
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        model: str,
    ) -> tuple[list[tuple[str, str, int, bytes]], int]:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have the same length")
        if not model.strip():
            raise ValueError("Embedding model cannot be empty")

        rows: list[tuple[str, str, int, bytes]] = []
        dimensions: int | None = None

        for chunk, embedding in zip(chunks, embeddings, strict=True):
            vector = np.asarray(embedding, dtype=np.float32)
            if vector.ndim != 1 or vector.size == 0:
                raise ValueError("Embeddings must be non-empty vectors")
            if not np.isfinite(vector).all():
                raise ValueError("Embeddings must contain finite values")
            if dimensions is None:
                dimensions = int(vector.size)
            elif vector.size != dimensions:
                raise ValueError("All embeddings must have the same dimensions")

            rows.append(
                (chunk.id, model, int(vector.size), vector.tobytes())
            )

        if dimensions is None:
            raise ValueError("Cannot save an index with no embeddings")
        return rows, dimensions

    def load_document_index(
        self,
        document_id: str,
    ) -> DocumentIndex:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.id,
                    c.document_id,
                    c.chunk_index,
                    c.text,
                    c.page_start,
                    c.page_end,
                    c.section,

                    e.dimensions,
                    e.vector,
                    e.model AS vector_model,
                    i.embedding_model,
                    i.dimensions AS index_dimensions,
                    i.chunk_size,
                    i.chunk_overlap,
                    i.chunker_version

                FROM chunks c

                JOIN embeddings e
                    ON e.chunk_id = c.id

                JOIN document_indexes i
                    ON i.document_id = c.document_id

                WHERE c.document_id = ?

                ORDER BY c.chunk_index ASC
                """,
                (document_id,),
            ).fetchall()

        if not rows:
            raise LookupError(f"Document index not found: {document_id}")

        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        model = rows[0]["embedding_model"]
        dimensions = rows[0]["index_dimensions"]

        for row in rows:
            chunks.append(
                Chunk(
                    id=row["id"],
                    document_id=row["document_id"],
                    index=row["chunk_index"],
                    text=row["text"],
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                    section=row["section"],
                )
            )

            vector = np.frombuffer(
                row["vector"],
                dtype=np.float32,
                count=row["dimensions"],
            )

            if row["dimensions"] != dimensions:
                raise ValueError("Stored index has inconsistent dimensions")
            if row["vector_model"] != model:
                raise ValueError("Stored index has inconsistent models")

            vectors.append(vector)

        return DocumentIndex(
            chunks=chunks,
            embeddings=np.vstack(vectors),
            model=model,
            dimensions=dimensions,
            chunk_size=rows[0]["chunk_size"],
            chunk_overlap=rows[0]["chunk_overlap"],
            chunker_version=rows[0]["chunker_version"],
        )

    def get_document_id(
        self,
        file_hash: str,
    ) -> str | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id
                FROM documents
                WHERE file_hash = ?
                LIMIT 1
                """,
                (file_hash,),
            ).fetchone()

        if row is None:
            return None

        return row["id"]

    def get_indexed_document_id(
        self,
        file_hash: str,
        model: str,
        chunk_size: int,
        chunk_overlap: int,
        chunker_version: int,
    ) -> str | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT d.id
                FROM documents d
                JOIN document_indexes i ON i.document_id = d.id
                WHERE d.file_hash = ?
                  AND i.embedding_model = ?
                  AND i.chunk_size = ?
                  AND i.chunk_overlap = ?
                  AND i.chunker_version = ?
                LIMIT 1
                """,
                (
                    file_hash,
                    model,
                    chunk_size,
                    chunk_overlap,
                    chunker_version,
                ),
            ).fetchone()

        return None if row is None else row["id"]
