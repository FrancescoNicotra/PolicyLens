from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RagSource:
    source_id: str
    chunk_id: str
    page_start: int
    page_end: int
    section: str | None
    score: float


@dataclass(frozen=True, slots=True)
class RagAnswer:
    question: str
    answer: str
    sources: list[RagSource]
