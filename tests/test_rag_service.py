from app.models.chunk import Chunk
from app.rag.rag_service import RAG_SYSTEM_PROMPT, RagService
from app.rag.retriever import RetrievalResult


class FakeRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return "Supported answer [SOURCE 1]."


def _result() -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            id="chunk-1",
            document_id="doc-1",
            index=0,
            text="The programme proposes a tax reform.",
            page_start=8,
            page_end=9,
            section="Fiscal policy",
        ),
        score=0.91,
    )


def test_ask_builds_traceable_context_and_structured_answer():
    retriever = FakeRetriever([_result()])
    llm = FakeLLM()
    service = RagService(retriever=retriever, llm=llm)

    result = service.ask("  What is proposed?  ", top_k=6)

    assert retriever.calls == [("What is proposed?", 6)]
    assert result.question == "What is proposed?"
    assert result.answer == "Supported answer [SOURCE 1]."
    assert result.sources[0].source_id == "SOURCE 1"
    assert result.sources[0].chunk_id == "chunk-1"
    assert result.sources[0].page_start == 8
    assert result.sources[0].page_end == 9

    system_prompt, user_prompt = llm.calls[0]
    assert system_prompt == RAG_SYSTEM_PROMPT
    assert "[SOURCE 1]" in user_prompt
    assert "Pages: 8-9" in user_prompt
    assert "Section: Fiscal policy" in user_prompt
    assert "The programme proposes a tax reform." in user_prompt


def test_ask_rejects_empty_questions():
    service = RagService(retriever=FakeRetriever([]), llm=FakeLLM())

    try:
        service.ask("  ")
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("Expected an empty question to be rejected")
