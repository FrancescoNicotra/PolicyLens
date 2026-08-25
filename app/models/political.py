from enum import StrEnum

from pydantic import BaseModel, Field


class PoliticalTopic(StrEnum):
    TAXATION = "taxation"
    ECONOMY = "economy"
    LABOR = "labor"
    WELFARE = "welfare"
    FAMILY = "family"
    HEALTHCARE = "healthcare"
    EDUCATION = "education"
    ENVIRONMENT = "environment"
    ENERGY = "energy"
    JUSTICE = "justice"
    SECURITY = "security"
    IMMIGRATION = "immigration"
    EUROPEAN_UNION = "european_union"
    FOREIGN_POLICY = "foreign_policy"
    DEFENSE = "defense"
    INSTITUTIONS = "institutions"
    DIGITALIZATION = "digitalization"
    INFRASTRUCTURE = "infrastructure"
    AGRICULTURE = "agriculture"
    CULTURE = "culture"
    OTHER = "other"


class PoliticalStatementType(StrEnum):
    EXPLICIT_PROPOSAL = "explicit_proposal"
    GENERAL_OBJECTIVE = "general_objective"
    GENERAL_PRINCIPLE = "general_principle"
    QUANTITATIVE_COMMITMENT = "quantitative_commitment"


class PoliticalEvidence(BaseModel):
    chunk_id: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section: str | None = None
    excerpt: str | None = None


class ExtractedPoliticalProposal(BaseModel):
    topic: PoliticalTopic = Field(
        description=(
            "Primary topic determined by the operative policy instrument. "
            "Family quotient, IRPEF, ISEE, tax rates, deductions, and fiscal "
            "burden changes MUST be taxation, even when families benefit."
        )
    )
    statement_type: PoliticalStatementType
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    proposal: str | None = None
    implementation: str | None = None
    funding: str | None = None
    timeline: str | None = None
    quantitative_commitments: list[str] = Field(default_factory=list)


class PoliticalProposal(BaseModel):
    topic: PoliticalTopic
    statement_type: PoliticalStatementType
    title: str
    summary: str
    proposal: str | None = None
    implementation: str | None = None
    funding: str | None = None
    timeline: str | None = None
    quantitative_commitments: list[str] = Field(default_factory=list)
    evidence: PoliticalEvidence


class ChunkExtraction(BaseModel):
    proposals: list[ExtractedPoliticalProposal] = Field(default_factory=list)


class ChunkPoliticalAnalysis(BaseModel):
    document_id: str
    chunk_id: str
    chunk_index: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section: str | None = None
    proposals: list[PoliticalProposal] = Field(default_factory=list)
