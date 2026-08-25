import re
from dataclasses import dataclass
from pathlib import Path

from app.storage.database import Database


class DocumentResolutionError(LookupError):
    pass


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    id: str
    filename: str
    title: str | None
    page_count: int
    chunk_count: int

    @property
    def label(self) -> str:
        return (
            Path(self.filename)
            .stem.replace("-", " ")
            .replace("_", " ")
            .title()
        )


class DocumentCatalog:
    def __init__(self, database: Database) -> None:
        self.database = database

    def list_indexed(self) -> list[IndexedDocument]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.filename, d.title, d.page_count,
                       COUNT(c.id) AS chunk_count
                FROM documents d
                JOIN document_indexes i ON i.document_id = d.id
                JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id, d.filename, d.title, d.page_count
                ORDER BY d.filename COLLATE NOCASE
                """
            ).fetchall()

        return [
            IndexedDocument(
                id=row["id"],
                filename=row["filename"],
                title=row["title"],
                page_count=row["page_count"],
                chunk_count=row["chunk_count"],
            )
            for row in rows
        ]

    def resolve(self, reference: str | None = None) -> IndexedDocument:
        documents = self.list_indexed()
        if not documents:
            raise DocumentResolutionError("No indexed documents found")

        if reference is None or not reference.strip():
            if len(documents) == 1:
                return documents[0]
            raise DocumentResolutionError(
                "More than one document is indexed. Specify a name or ID:\n"
                + self._choices(documents)
            )

        reference = reference.strip()
        exact_id = [document for document in documents if document.id == reference]
        if exact_id:
            return exact_id[0]

        needle = _normalize(reference)
        matches = [
            document
            for document in documents
            if needle in _searchable_text(document)
        ]

        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise DocumentResolutionError(
                f"No indexed document matches {reference!r}. Available:\n"
                + self._choices(documents)
            )
        raise DocumentResolutionError(
            f"Document reference {reference!r} is ambiguous. Matches:\n"
            + self._choices(matches)
        )

    @staticmethod
    def _choices(documents: list[IndexedDocument]) -> str:
        return "\n".join(
            f"- {document.label} ({document.id})" for document in documents
        )


def _searchable_text(document: IndexedDocument) -> str:
    values = [document.filename, Path(document.filename).stem]
    if document.title:
        values.append(document.title)
    return " | ".join(_normalize(value) for value in values)


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
