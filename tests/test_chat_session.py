from app.models.rag import RagAnswer, RagSource
from app.rag.chat_session import ChatSession


class FakeRagService:
    def __init__(self) -> None:
        self.questions: list[tuple[str, int]] = []

    def ask(self, question: str, top_k: int = 6) -> RagAnswer:
        self.questions.append((question, top_k))
        return RagAnswer(
            question=question,
            answer="Risposta supportata [SOURCE 1].",
            sources=[
                RagSource(
                    source_id="SOURCE 1",
                    chunk_id="chunk-1",
                    page_start=9,
                    page_end=10,
                    section="Diritti",
                    score=0.9,
                )
            ],
        )


def test_chat_session_reuses_service_for_multiple_questions():
    service = FakeRagService()
    questions = iter(["Prima domanda", "Seconda domanda", "esci"])
    output: list[str] = []
    session = ChatSession(
        document_label="Futuro Nazionale",
        rag_service=service,
        top_k=4,
    )

    session.run(read=lambda _: next(questions), write=output.append)

    assert service.questions == [
        ("Prima domanda", 4),
        ("Seconda domanda", 4),
    ]
    rendered = "\n".join(output)
    assert "PolicyLens — Futuro Nazionale" in rendered
    assert "Risposta supportata [SOURCE 1]." in rendered
    assert "pp. 9-10 — Diritti" in rendered
    assert rendered.endswith("Sessione terminata.")
