from pydantic import BaseModel, Field

from app.models.document_page import DocumentPage


class Document(BaseModel):
    id: str
    filename: str
    title: str | None = None
    pages: list[DocumentPage] = Field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)
