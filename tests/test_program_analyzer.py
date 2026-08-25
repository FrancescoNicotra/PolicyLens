from pathlib import Path

import pytest

from app.analysis.program_analyzer import ProgramAnalyzer
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.document_page import DocumentPage
from app.models.political import ChunkPoliticalAnalysis
from app.storage.analysis_store import AnalysisStore
from app.storage.database import Database
from app.storage.vector_store import VectorStore


class InterruptingExtractor:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.chunk_ids: list[str] = []

    def extract(self, chunk: Chunk) -> ChunkPoliticalAnalysis:
        self.chunk_ids.append(chunk.id)
        if self.fail_on_call == len(self.chunk_ids):
            raise RuntimeError("interrupted")
        return ChunkPoliticalAnalysis(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            chunk_index=chunk.index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section,
            proposals=[],
        )


def _stores(tmp_path: Path) -> tuple[VectorStore, AnalysisStore]:
    database = Database(tmp_path / "database.sqlite3")
    vector_store = VectorStore(database)
    document = Document(
        id="doc-1",
        filename="programme.pdf",
        pages=[DocumentPage(page_number=1, text="Text")],
    )
    chunks = [
        Chunk(
            id=f"chunk-{index}",
            document_id=document.id,
            index=index,
            text=f"Political text {index}",
            page_start=1,
            page_end=1,
        )
        for index in range(2)
    ]
    vector_store.save_document_index(
        document=document,
        file_hash="hash-1",
        chunks=chunks,
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        model="embed-model",
        chunk_size=100,
        chunk_overlap=10,
        chunker_version=1,
    )
    return vector_store, AnalysisStore(database)


def test_program_analyzer_resumes_after_interruption(tmp_path: Path):
    vector_store, analysis_store = _stores(tmp_path)
    interrupted = InterruptingExtractor(fail_on_call=2)
    first = ProgramAnalyzer(
        vector_store,
        analysis_store,
        interrupted,
        llm_model="llm-model",
    )

    with pytest.raises(RuntimeError, match="interrupted"):
        first.analyze("doc-1")

    resumed_extractor = InterruptingExtractor()
    resumed = ProgramAnalyzer(
        vector_store,
        analysis_store,
        resumed_extractor,
        llm_model="llm-model",
    ).analyze("doc-1")

    assert resumed.resumed_chunks == 1
    assert resumed.processed_chunks == 1
    assert resumed_extractor.chunk_ids == ["chunk-1"]
    assert len(resumed.analyses) == 2
