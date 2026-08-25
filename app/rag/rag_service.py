from typing import Protocol

from app.models.rag import RagAnswer
from app.rag.context_builder import build_context, validate_citations
from app.rag.prompts import RAG_SYSTEM_PROMPT
from app.rag.retriever import RetrievalResult


class RetrievalService(Protocol):
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]: ...


class LanguageModel(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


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

        context, sources = build_context(results)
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
        validate_citations(answer, sources)

        return RagAnswer(
            question=question,
            answer=answer,
            sources=sources,
        )
