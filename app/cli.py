from dataclasses import dataclass
from pathlib import Path

import typer

from app.analysis.program_analyzer import (
    ProgramAnalysisResult,
    ProgramAnalyzer,
)
from app.analysis.proposal_extractor import ProposalExtractor
from app.config import Settings
from app.embeddings.ollama_embeddings import OllamaEmbeddings
from app.ingestion.chunker import CHUNKER_VERSION, chunk_document
from app.ingestion.pdf_reader import read_pdf
from app.llm.ollama_client import OllamaLLM
from app.models.rag import RagAnswer
from app.rag.chat_session import ChatSession, format_rag_answer
from app.rag.rag_service import RagService
from app.rag.retriever import RetrievalResult, Retriever
from app.storage.database import Database
from app.storage.analysis_store import AnalysisStore
from app.storage.document_catalog import (
    DocumentCatalog,
    DocumentResolutionError,
    IndexedDocument,
)
from app.utils.document_selector import (
    DocumentSelectionCancelled,
    select_document,
)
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
    return build_rag_service(document_id, settings).ask(
        question=question,
        top_k=top_k,
    )


def build_rag_service(
    document_id: str,
    settings: Settings,
) -> RagService:
    retriever = load_retriever(document_id, settings)
    llm = OllamaLLM(
        model=settings.llm_model,
        host=settings.ollama_host,
        context_size=settings.llm_context_size,
        keep_alive=0,
    )
    return RagService(retriever=retriever, llm=llm)


def resolve_document(
    reference: str | None,
    settings: Settings,
) -> IndexedDocument:
    return DocumentCatalog(Database(settings.database_path)).resolve(reference)


def analyze_document(
    document_id: str,
    settings: Settings,
) -> ProgramAnalysisResult:
    database = Database(settings.database_path)
    llm = OllamaLLM(
        model=settings.llm_model,
        host=settings.ollama_host,
        context_size=settings.llm_context_size,
        keep_alive=settings.analysis_llm_keep_alive,
    )
    analyzer = ProgramAnalyzer(
        vector_store=VectorStore(database),
        analysis_store=AnalysisStore(database),
        proposal_extractor=ProposalExtractor(llm),
        llm_model=settings.llm_model,
    )
    return analyzer.analyze(document_id)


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
    document: str,
    query: str,
    top_k: int = typer.Option(5, min=1),
) -> None:
    """Show the document passages most relevant to a query."""
    settings = Settings.from_env()
    resolved = _resolve_for_command(document, settings)
    results = search_document(
        document_id=resolved.id,
        query=query,
        settings=settings,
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
    document: str,
    question: str,
    top_k: int = typer.Option(6, min=1),
) -> None:
    """Answer a question using only sources from an indexed document."""

    settings = Settings.from_env()
    resolved = _resolve_for_command(document, settings)
    result = ask_document(
        document_id=resolved.id,
        question=question,
        settings=settings,
        top_k=top_k,
    )

    typer.echo(format_rag_answer(result))


@app.command("analyze")
def analyze_command(document: str) -> None:
    """Extract political statements from every unprocessed chunk."""

    settings = Settings.from_env()
    resolved = _resolve_for_command(document, settings)
    result = analyze_document(document_id=resolved.id, settings=settings)
    proposal_count = sum(
        len(analysis.proposals) for analysis in result.analyses
    )
    typer.echo(
        f"Analysis complete: {result.run_id}\n"
        f"Chunks processed now: {result.processed_chunks}\n"
        f"Chunks resumed: {result.resumed_chunks}\n"
        f"Political statements: {proposal_count}"
    )


@app.command("documents")
def documents_command() -> None:
    """List documents available for search, ask, and chat."""

    settings = Settings.from_env()
    documents = DocumentCatalog(
        Database(settings.database_path)
    ).list_indexed()
    if not documents:
        typer.echo("No indexed documents found.")
        return

    for document in documents:
        typer.echo(
            f"{document.label}\n"
            f"  ID: {document.id}\n"
            f"  File: {document.filename}\n"
            f"  Pages: {document.page_count}\n"
            f"  Chunks: {document.chunk_count}"
        )


@app.command("chat")
def chat_command(
    document: str | None = typer.Argument(None),
    top_k: int = typer.Option(6, min=1),
) -> None:
    """Start an interactive question session for one document."""

    settings = Settings.from_env()
    catalog = DocumentCatalog(Database(settings.database_path))
    try:
        resolved = select_document(catalog, reference=document)
    except DocumentSelectionCancelled:
        typer.echo("Sessione annullata.")
        return
    except DocumentResolutionError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    session = ChatSession(
        document_label=resolved.label,
        rag_service=build_rag_service(resolved.id, settings),
        top_k=top_k,
    )
    session.run()


def _resolve_for_command(
    reference: str | None,
    settings: Settings,
) -> IndexedDocument:
    try:
        return resolve_document(reference, settings)
    except DocumentResolutionError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


def main() -> None:
    app()


if __name__ == "__main__":
    main()
