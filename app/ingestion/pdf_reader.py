from pathlib import Path
from uuid import uuid4

import pymupdf

from app.models.document import Document
from app.models.document_page import DocumentPage


def read_pdf(path: str | Path) -> Document:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {path}")

    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"PDF is password protected: {path}")

        pages = [
            DocumentPage(
                page_number=index + 1,
                text=page.get_text("text"),
            )
            for index, page in enumerate(pdf)
        ]
        title = pdf.metadata.get("title") or None

    if not pages:
        raise ValueError(f"PDF contains no pages: {path}")

    return Document(
        id=str(uuid4()),
        filename=path.name,
        title=title,
        pages=pages,
    )
