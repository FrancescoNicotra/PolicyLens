from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.models.chunk import Chunk
from app.models.political import (
    ChunkExtraction,
    ChunkPoliticalAnalysis,
    ExtractedPoliticalProposal,
    PoliticalEvidence,
    PoliticalProposal,
)


PROPOSAL_ANALYSIS_VERSION = "1"
PROPOSAL_PROMPT_VERSION = "3"

PROPOSAL_SYSTEM_PROMPT = """You extract political statements from one chunk of a political programme.

Classify every relevant statement as exactly one of:
- explicit_proposal: a concrete action or policy the programme commits to;
- general_objective: a desired outcome without a sufficiently concrete action;
- general_principle: a value, belief, or ideological position;
- quantitative_commitment: an explicit target containing a number, amount, percentage, or deadline.

Rules:
- Do not turn principles or aspirations into explicit proposals.
- Use only information stated in the chunk.
- Do not infer implementation, funding, timelines, or numbers.
- Use null when implementation, funding, or timeline is not stated.
- Choose the primary topic from the operative policy instrument, not only from
  its beneficiaries. Tax rates, deductions, tax allowances, family quotients,
  and changes to fiscal indicators are taxation; use family for non-fiscal
  family policy.
- Mandatory examples: quoziente familiare -> taxation; IRPEF changes ->
  taxation; ISEE changes -> taxation. Never classify these as family.
- Do not generate source identifiers, pages, sections, or evidence quotations;
  Python attaches source metadata from the original chunk.
- Return an empty proposals list when there is no politically relevant statement.
- Write titles and summaries in the same language as the chunk.
"""


StructuredResponse = TypeVar("StructuredResponse", bound=BaseModel)


class StructuredLanguageModel(Protocol):
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredResponse],
    ) -> StructuredResponse: ...


class ProposalExtractor:
    def __init__(self, llm: StructuredLanguageModel) -> None:
        self.llm = llm

    def extract(self, chunk: Chunk) -> ChunkPoliticalAnalysis:
        user_prompt = (
            f"Section: {chunk.section or 'Not specified'}\n\n"
            f"Chunk text:\n{chunk.text}"
        )
        extraction = self.llm.generate_structured(
            system_prompt=PROPOSAL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ChunkExtraction,
        )

        proposals = [
            self._attach_source(chunk, extracted)
            for extracted in extraction.proposals
        ]
        return ChunkPoliticalAnalysis(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            chunk_index=chunk.index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section,
            proposals=proposals,
        )

    @staticmethod
    def _attach_source(
        chunk: Chunk,
        extracted: ExtractedPoliticalProposal,
    ) -> PoliticalProposal:
        return PoliticalProposal(
            topic=extracted.topic,
            statement_type=extracted.statement_type,
            title=extracted.title,
            summary=extracted.summary,
            proposal=extracted.proposal,
            implementation=extracted.implementation,
            funding=extracted.funding,
            timeline=extracted.timeline,
            quantitative_commitments=extracted.quantitative_commitments,
            evidence=PoliticalEvidence(
                chunk_id=chunk.id,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section=chunk.section,
            ),
        )
