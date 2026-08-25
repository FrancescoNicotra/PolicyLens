import re

from app.models.rag import RagSource
from app.rag.retriever import RetrievalResult


class InvalidCitationError(ValueError):
    pass


def build_context(
    results: list[RetrievalResult],
) -> tuple[str, list[RagSource]]:
    blocks: list[str] = []
    sources: list[RagSource] = []

    for position, result in enumerate(results, start=1):
        chunk = result.chunk
        source_id = f"SOURCE {position}"
        pages = (
            str(chunk.page_start)
            if chunk.page_start == chunk.page_end
            else f"{chunk.page_start}-{chunk.page_end}"
        )
        section = chunk.section or "Not specified"

        blocks.append(
            f"[{source_id}]\n"
            f"Pages: {pages}\n"
            f"Section: {section}\n\n"
            f"{chunk.text}"
        )
        sources.append(
            RagSource(
                source_id=source_id,
                chunk_id=chunk.id,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section=chunk.section,
                score=result.score,
            )
        )

    return "\n\n".join(blocks), sources


def validate_citations(answer: str, sources: list[RagSource]) -> None:
    provided_ids = {source.source_id for source in sources}
    cited_ids = {
        f"SOURCE {match}"
        for match in re.findall(r"\[SOURCE\s+(\d+)\]", answer)
    }
    invalid_ids = sorted(cited_ids - provided_ids)

    if invalid_ids:
        formatted = ", ".join(f"[{source_id}]" for source_id in invalid_ids)
        raise InvalidCitationError(
            f"The model cited sources that were not provided: {formatted}"
        )
