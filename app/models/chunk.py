from pydantic import BaseModel, Field, model_validator


class Chunk(BaseModel):
    id: str
    document_id: str

    index: int = Field(ge=0)
    text: str = Field(min_length=1)

    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)

    section: str | None = None

    @model_validator(mode="after")
    def validate_page_range(self) -> "Chunk":
        if self.page_end < self.page_start:
            raise ValueError("page_end cannot be smaller than page_start")
        return self
