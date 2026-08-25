from dataclasses import dataclass
from typing import Protocol

from app.analysis.proposal_extractor import (
    PROPOSAL_ANALYSIS_VERSION,
    PROPOSAL_PROMPT_VERSION,
)
from app.models.chunk import Chunk
from app.models.political import ChunkPoliticalAnalysis
from app.storage.analysis_store import AnalysisStore
from app.storage.vector_store import VectorStore


class ChunkAnalyzer(Protocol):
    def extract(self, chunk: Chunk) -> ChunkPoliticalAnalysis: ...


@dataclass(frozen=True, slots=True)
class ProgramAnalysisResult:
    run_id: str
    document_id: str
    analyses: list[ChunkPoliticalAnalysis]
    processed_chunks: int
    resumed_chunks: int


class ProgramAnalyzer:
    def __init__(
        self,
        vector_store: VectorStore,
        analysis_store: AnalysisStore,
        proposal_extractor: ChunkAnalyzer,
        llm_model: str,
        analysis_version: str = PROPOSAL_ANALYSIS_VERSION,
        prompt_version: str = PROPOSAL_PROMPT_VERSION,
    ) -> None:
        self.vector_store = vector_store
        self.analysis_store = analysis_store
        self.proposal_extractor = proposal_extractor
        self.llm_model = llm_model
        self.analysis_version = analysis_version
        self.prompt_version = prompt_version

    def analyze(self, document_id: str) -> ProgramAnalysisResult:
        index = self.vector_store.load_document_index(document_id)
        run = self.analysis_store.get_or_create_run(
            document_id=document_id,
            llm_model=self.llm_model,
            analysis_version=self.analysis_version,
            prompt_version=self.prompt_version,
        )
        saved = self.analysis_store.load_chunk_analyses(run.id)
        resumed_chunks = len(saved)
        processed_chunks = 0

        for chunk in index.chunks:
            if chunk.id in saved:
                continue

            analysis = self.proposal_extractor.extract(chunk)
            self.analysis_store.save_chunk_analysis(run, analysis)
            saved[chunk.id] = analysis
            processed_chunks += 1

        self.analysis_store.mark_complete(run.id)
        analyses = [saved[chunk.id] for chunk in index.chunks]

        return ProgramAnalysisResult(
            run_id=run.id,
            document_id=document_id,
            analyses=analyses,
            processed_chunks=processed_chunks,
            resumed_chunks=resumed_chunks,
        )
