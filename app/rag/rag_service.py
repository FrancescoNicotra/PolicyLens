from dataclasses import dataclass
from typing import Protocol

from app.rag.retriever import RetrievalResult


RAG_SYSTEM_PROMPT = """You are analyzing a political programme.

Answer exclusively using the provided sources.

Rules:
- Do not use external knowledge.
- Do not infer positions that are not explicitly supported.
- Distinguish concrete proposals from general principles or aspirations.
- If the answer is not contained in the sources, say so clearly.
- Cite the provided source identifier for every significant claim.
- Do not cite sources that do not support the claim.
- Do not judge whether a proposal is good or bad.
- Answer in the same language as the question.
"""


class RetrievalService(Protocol):
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]: ...


class LanguageModel(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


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


class RagService:
    def __init__(
        self,
        retriever: RetrievalService,
        llm: LanguageModel,
    ) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(
        self,
        question: str,
        top_k: int = 6,
    ) -> RagAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        results = self.retriever.search(question, top_k=top_k)
        if not results:
            raise RuntimeError("Retriever returned no sources")

        context, sources = self._build_context(results)
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Sources:\n{context}\n\n"
            "Write a precise answer and cite sources using the exact "
            "format [SOURCE N]."
        )
        answer = self.llm.generate(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return RagAnswer(
            question=question,
            answer=answer,
            sources=sources,
        )

    @staticmethod
    def _build_context(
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
