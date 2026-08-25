from dataclasses import dataclass
from sqlite3 import Row
from uuid import uuid4

from app.models.political import ChunkPoliticalAnalysis
from app.storage.database import Database


@dataclass(frozen=True, slots=True)
class AnalysisRun:
    id: str
    document_id: str
    llm_model: str
    analysis_version: str
    prompt_version: str
    status: str


class AnalysisStore:
    def __init__(self, database: Database) -> None:
        self.database = database

    def get_or_create_run(
        self,
        document_id: str,
        llm_model: str,
        analysis_version: str,
        prompt_version: str,
    ) -> AnalysisRun:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, document_id, llm_model,
                       analysis_version, prompt_version, status
                FROM analysis_runs
                WHERE document_id = ?
                  AND llm_model = ?
                  AND analysis_version = ?
                  AND prompt_version = ?
                LIMIT 1
                """,
                (
                    document_id,
                    llm_model,
                    analysis_version,
                    prompt_version,
                ),
            ).fetchone()

            if row is None:
                run_id = str(uuid4())
                connection.execute(
                    """
                    INSERT INTO analysis_runs (
                        id, document_id, llm_model,
                        analysis_version, prompt_version
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        document_id,
                        llm_model,
                        analysis_version,
                        prompt_version,
                    ),
                )
                return AnalysisRun(
                    id=run_id,
                    document_id=document_id,
                    llm_model=llm_model,
                    analysis_version=analysis_version,
                    prompt_version=prompt_version,
                    status="running",
                )

        return self._row_to_run(row)

    def load_chunk_analyses(
        self,
        run_id: str,
    ) -> dict[str, ChunkPoliticalAnalysis]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, analysis_json
                FROM chunk_analyses
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchall()

        return {
            row["chunk_id"]: ChunkPoliticalAnalysis.model_validate_json(
                row["analysis_json"]
            )
            for row in rows
        }

    def save_chunk_analysis(
        self,
        run: AnalysisRun,
        analysis: ChunkPoliticalAnalysis,
    ) -> None:
        if analysis.document_id != run.document_id:
            raise ValueError("Analysis and run belong to different documents")

        with self.database.connect() as connection:
            chunk = connection.execute(
                """
                SELECT 1 FROM chunks
                WHERE id = ? AND document_id = ?
                """,
                (analysis.chunk_id, analysis.document_id),
            ).fetchone()
            if chunk is None:
                raise ValueError("Analysis references an unknown chunk")

            connection.execute(
                """
                INSERT INTO chunk_analyses (
                    run_id, document_id, chunk_id, llm_model,
                    analysis_version, prompt_version, analysis_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, chunk_id) DO UPDATE SET
                    analysis_json = excluded.analysis_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    run.id,
                    run.document_id,
                    analysis.chunk_id,
                    run.llm_model,
                    run.analysis_version,
                    run.prompt_version,
                    analysis.model_dump_json(),
                ),
            )
            connection.execute(
                """
                UPDATE analysis_runs
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (run.id,),
            )

    def mark_complete(self, run_id: str) -> None:
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE analysis_runs
                SET status = 'complete', updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (run_id,),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"Analysis run not found: {run_id}")

    @staticmethod
    def _row_to_run(row: Row) -> AnalysisRun:
        return AnalysisRun(
            id=row["id"],
            document_id=row["document_id"],
            llm_model=row["llm_model"],
            analysis_version=row["analysis_version"],
            prompt_version=row["prompt_version"],
            status=row["status"],
        )
