from dataclasses import dataclass
from pathlib import Path

import typer

from app.config import Settings
from app.embeddings.ollama_embeddings import OllamaEmbeddings
from app.ingestion.chunker import CHUNKER_VERSION, chunk_document
from app.ingestion.pdf_reader import read_pdf
from app.llm.ollama_client import OllamaLLM
from app.rag.rag_service import RagAnswer, RagService
from app.rag.retriever import RetrievalResult, Retriever
from app.storage.database import Database
from app.storage.vector_store import VectorStore
from app.utils.files import calculate_file_hash

app = typer.Typer(no_args_is_help=True)


@dataclass(frozen=True, slots=True)
class IndexingResult:
    document_id: str
    chunk_count: int
    created: bool


@app.callback()
def cli() -> None:
    """Index and analyze local PDF documents."""


def index_document(
    path: str | Path,
    settings: Settings,
) -> IndexingResult:
    path = Path(path)
    file_hash = calculate_file_hash(path)
    vector_store = VectorStore(Database(settings.database_path))

    document_id = vector_store.get_indexed_document_id(
        file_hash=file_hash,
        model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        chunker_version=CHUNKER_VERSION,
    )
    if document_id is not None:
        index = vector_store.load_document_index(document_id)
        return IndexingResult(
            document_id=document_id,
            chunk_count=len(index.chunks),
            created=False,
        )

    document = read_pdf(path)
    chunks = chunk_document(
        document=document,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"No indexable text found in PDF: {path}")

    embedding_service = OllamaEmbeddings(
        model=settings.embedding_model,
        host=settings.ollama_host,
        batch_size=settings.embedding_batch_size,
    )
    embeddings = embedding_service.embed_chunks(chunks)

    vector_store.save_document_index(
        document=document,
        file_hash=file_hash,
        chunks=chunks,
        embeddings=embeddings,
        model=embedding_service.model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        chunker_version=CHUNKER_VERSION,
    )

    return IndexingResult(
        document_id=document.id,
        chunk_count=len(chunks),
        created=True,
    )


def load_retriever(
    document_id: str,
    settings: Settings,
) -> Retriever:
    vector_store = VectorStore(Database(settings.database_path))
    index = vector_store.load_document_index(document_id)

    if index.model != settings.embedding_model:
        raise ValueError(
            "The document index was generated with "
            f"{index.model!r}, but the configured model is "
            f"{settings.embedding_model!r}"
        )

    embedding_service = OllamaEmbeddings(
        model=settings.embedding_model,
        host=settings.ollama_host,
        batch_size=settings.embedding_batch_size,
    )

    return Retriever(
        embedding_service=embedding_service,
        chunks=index.chunks,
        embeddings=index.embeddings,
    )


def search_document(
    document_id: str,
    query: str,
    settings: Settings,
    top_k: int = 5,
) -> list[RetrievalResult]:
    return load_retriever(document_id, settings).search(query, top_k=top_k)


def ask_document(
    document_id: str,
    question: str,
    settings: Settings,
    top_k: int = 6,
) -> RagAnswer:
    retriever = load_retriever(document_id, settings)
    llm = OllamaLLM(
        model=settings.llm_model,
        host=settings.ollama_host,
        context_size=settings.llm_context_size,
    )
    return RagService(retriever=retriever, llm=llm).ask(
        question=question,
        top_k=top_k,
    )


@app.command("index")
def index_command(path: Path) -> None:
    """Create or reuse the vector index for a PDF document."""

    result = index_document(path=path, settings=Settings.from_env())
    state = "indexed successfully" if result.created else "already indexed"
    typer.echo(
        f"Document {state}: "
        f"{result.document_id} ({result.chunk_count} chunks)"
    )

@app.command("search")
def search_command(
    document_id: str,
    query: str,
    top_k: int = typer.Option(5, min=1),
) -> None:
    """Show the document passages most relevant to a query."""
    results = search_document(
        document_id=document_id,
        query=query,
        settings=Settings.from_env(),
        top_k=top_k,
    )

    for position, result in enumerate(results, start=1):
        chunk = result.chunk
        pages = (
            str(chunk.page_start)
            if chunk.page_start == chunk.page_end
            else f"{chunk.page_start}-{chunk.page_end}"
        )

        typer.echo(
            f"\n{position}. Score: {result.score:.4f}"
            f"\n   Pages: {pages}"
            f"\n   Section: {chunk.section or '-'}"
            f"\n\n{chunk.text}\n"
        )


@app.command("ask")
def ask_command(
    document_id: str,
    question: str,
    top_k: int = typer.Option(6, min=1),
) -> None:
    """Answer a question using only sources from an indexed document."""

    result = ask_document(
        document_id=document_id,
        question=question,
        settings=Settings.from_env(),
        top_k=top_k,
    )

    typer.echo(result.answer)
    typer.echo("\nSources:")

    for source in result.sources:
        pages = (
            str(source.page_start)
            if source.page_start == source.page_end
            else f"{source.page_start}-{source.page_end}"
        )
        section = source.section or "Section not specified"
        typer.echo(
            f"- [{source.source_id}] pp. {pages} — {section} "
            f"(score: {source.score:.4f})"
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
