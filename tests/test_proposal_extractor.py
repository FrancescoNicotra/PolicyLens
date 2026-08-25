from app.analysis.proposal_extractor import ProposalExtractor
from app.models.chunk import Chunk
from app.models.political import (
    ChunkExtraction,
    ExtractedPoliticalProposal,
    PoliticalStatementType,
    PoliticalTopic,
)


class FakeStructuredLLM:
    def __init__(self, extraction: ChunkExtraction) -> None:
        self.extraction = extraction
        self.response_models: list[type[ChunkExtraction]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ChunkExtraction],
    ) -> ChunkExtraction:
        self.response_models.append(response_model)
        return self.extraction


def _chunk() -> Chunk:
    return Chunk(
        id="chunk-fiscal",
        document_id="doc-1",
        index=12,
        text=(
            "Proponiamo l'introduzione del quoziente familiare. "
            "Crediamo nella centralità della famiglia."
        ),
        page_start=9,
        page_end=10,
        section="Fiscalità",
    )


def _extraction() -> ChunkExtraction:
    return ChunkExtraction(
        proposals=[
            ExtractedPoliticalProposal(
                topic=PoliticalTopic.TAXATION,
                statement_type=PoliticalStatementType.EXPLICIT_PROPOSAL,
                title="Introduzione del quoziente familiare",
                summary="Introduzione del quoziente familiare.",
                proposal="Introdurre il quoziente familiare.",
            )
        ]
    )


def test_extractor_attaches_source_metadata_in_python():
    llm = FakeStructuredLLM(_extraction())

    analysis = ProposalExtractor(llm).extract(_chunk())

    proposal = analysis.proposals[0]
    assert proposal.topic == PoliticalTopic.TAXATION
    assert proposal.statement_type == PoliticalStatementType.EXPLICIT_PROPOSAL
    assert proposal.funding is None
    assert proposal.timeline is None
    assert proposal.evidence.chunk_id == "chunk-fiscal"
    assert proposal.evidence.page_start == 9
    assert proposal.evidence.page_end == 10
    assert proposal.evidence.section == "Fiscalità"
    assert proposal.evidence.excerpt is None
    assert llm.response_models == [ChunkExtraction]
