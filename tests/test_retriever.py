import pytest

from app.models.chunk import Chunk
from app.rag.retriever import Retriever


class FakeEmbeddings:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return self.vector


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id=f"chunk-{index}",
            document_id="doc-1",
            index=index,
            text=f"Chunk {index}",
            page_start=1,
            page_end=1,
        )
        for index in range(3)
    ]


def test_search_embeds_only_the_query_and_orders_results():
    service = FakeEmbeddings([1.0, 0.0])
    retriever = Retriever(
        service,
        _chunks(),
        [[1.0, 0.0], [0.5, 0.5], [-1.0, 0.0]],
    )

    results = retriever.search("  question  ", top_k=2)

    assert service.queries == ["question"]
    assert [result.chunk.index for result in results] == [0, 1]
    assert results[0].score == pytest.approx(1.0)


def test_search_rejects_an_incompatible_query_vector():
    retriever = Retriever(
        FakeEmbeddings([1.0]),
        _chunks(),
        [[1.0, 0.0], [0.5, 0.5], [-1.0, 0.0]],
    )

    with pytest.raises(ValueError, match="different dimensions"):
        retriever.search("question")
