import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    database_path: Path = Path("data/database.sqlite3")
    documents_path: Path = Path("data/documents")
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "qwen3-embedding:0.6b"
    llm_model: str = "qwen3.5:9b"
    llm_context_size: int = 8192
    analysis_llm_keep_alive: str = "10m"
    embedding_batch_size: int = 16
    chunk_size: int = 2400
    chunk_overlap: int = 300

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        settings = cls(
            database_path=Path(
                os.getenv("DATABASE_PATH", "data/database.sqlite3")
            ),
            documents_path=Path(
                os.getenv("DOCUMENTS_PATH", "data/documents")
            ),
            ollama_host=os.getenv(
                "OLLAMA_HOST", "http://localhost:11434"
            ),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "qwen3-embedding:0.6b"
            ),
            llm_model=os.getenv("LLM_MODEL", "qwen3.5:9b"),
            llm_context_size=int(os.getenv("LLM_CONTEXT_SIZE", "8192")),
            analysis_llm_keep_alive=os.getenv(
                "ANALYSIS_LLM_KEEP_ALIVE", "10m"
            ),
            embedding_batch_size=int(
                os.getenv("EMBEDDING_BATCH_SIZE", "16")
            ),
            chunk_size=int(os.getenv("CHUNK_SIZE", "2400")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "300")),
        )
        return settings

    def validate(self) -> None:
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be greater than 0")
        if not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if not self.llm_model.strip():
            raise ValueError("llm_model cannot be empty")
        if self.llm_context_size <= 0:
            raise ValueError("llm_context_size must be greater than 0")
        if not self.analysis_llm_keep_alive.strip():
            raise ValueError("analysis_llm_keep_alive cannot be empty")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
