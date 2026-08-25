from collections.abc import Callable

from app.models.rag import RagAnswer
from app.rag.rag_service import RagService


class ChatSession:
    EXIT_COMMANDS = {"exit", "quit", "esci"}

    def __init__(
        self,
        document_label: str,
        rag_service: RagService,
        top_k: int = 6,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        self.document_label = document_label
        self.rag_service = rag_service
        self.top_k = top_k

    def run(
        self,
        read: Callable[[str], str] = input,
        write: Callable[[str], None] = print,
    ) -> None:
        write(f"PolicyLens — {self.document_label}")
        write('Scrivi "esci" per terminare. Ogni domanda è indipendente.\n')

        while True:
            try:
                question = read("Domanda: ").strip()
            except (EOFError, KeyboardInterrupt):
                write("\nSessione terminata.")
                return

            if question.casefold() in self.EXIT_COMMANDS:
                write("Sessione terminata.")
                return
            if not question:
                continue

            try:
                result = self.rag_service.ask(question, top_k=self.top_k)
            except Exception as error:
                write(f"\nErrore: {error}\n")
                continue

            write(f"\n{format_rag_answer(result)}\n")


def format_rag_answer(result: RagAnswer) -> str:
    lines = [result.answer, "", "Fonti:"]
    for source in result.sources:
        pages = (
            str(source.page_start)
            if source.page_start == source.page_end
            else f"{source.page_start}-{source.page_end}"
        )
        section = source.section or "Sezione non specificata"
        lines.append(
            f"- [{source.source_id}] pp. {pages} — {section} "
            f"(score: {source.score:.4f})"
        )
    return "\n".join(lines)
