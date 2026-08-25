from collections.abc import Sequence
from typing import Protocol

import ollama

from app.models.chunk import Chunk


class EmbedClient(Protocol):
    def embed(self, **kwargs: object) -> object: ...


class OllamaEmbeddings:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        batch_size: int = 16,
        client: EmbedClient | None = None,
    ) -> None:
        self.model = model or "qwen3-embedding:0.6b"
        self.host = host or "http://localhost:11434"

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self.batch_size = batch_size

        self.client = client or ollama.Client(host=self.host)

    def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate an embedding for a single text.
        """

        text = text.strip()

        if not text:
            raise ValueError("Cannot embed empty text")

        response = self.client.embed(
            model=self.model,
            input=text,
        )

        if not response.embeddings:
            raise RuntimeError(
                "Ollama returned no embeddings"
            )

        return list(response.embeddings[0])

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.

        Requests are sent to Ollama in batches to avoid building
        excessively large requests.
        """

        if not texts:
            return []

        cleaned_texts = [
            text.strip()
            for text in texts
        ]

        if any(not text for text in cleaned_texts):
            raise ValueError(
                "Cannot embed empty text"
            )

        embeddings: list[list[float]] = []

        for start in range(
            0,
            len(cleaned_texts),
            self.batch_size,
        ):
            batch = cleaned_texts[
                start:start + self.batch_size
            ]

            response = self.client.embed(
                model=self.model,
                input=batch,
            )

            batch_embeddings = [
                list(vector)
                for vector in response.embeddings
            ]

            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    "Ollama returned an unexpected number "
                    "of embeddings"
                )

            embeddings.extend(batch_embeddings)

        return embeddings

    def embed_chunks(
        self,
        chunks: Sequence[Chunk],
    ) -> list[list[float]]:
        """
        Generate embeddings for document chunks.

        The section title is included in the embedding input so
        semantic retrieval can use both section context and content.
        """

        texts = [
            self._chunk_to_text(chunk)
            for chunk in chunks
        ]

        return self.embed_texts(texts)

    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate the embedding used to search the document index.
        """

        query = query.strip()
        if not query:
            raise ValueError("Cannot embed empty text")

        response = self.client.embed(
            model=self.model,
            input=query,
            keep_alive=0,
        )

        if not response.embeddings:
            raise RuntimeError("Ollama returned no embeddings")

        return list(response.embeddings[0])

    @staticmethod
    def _chunk_to_text(
        chunk: Chunk,
    ) -> str:
        parts: list[str] = []

        if chunk.section:
            parts.append(
                f"Sezione: {chunk.section}"
            )

        parts.append(chunk.text)

        return "\n\n".join(parts)
