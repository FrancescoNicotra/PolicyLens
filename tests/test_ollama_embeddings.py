from dataclasses import dataclass

from app.embeddings.ollama_embeddings import OllamaEmbeddings


@dataclass
class FakeEmbedResponse:
    embeddings: list[list[float]]


class FakeEmbedClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def embed(self, **kwargs: object) -> FakeEmbedResponse:
        self.calls.append(kwargs)
        return FakeEmbedResponse(embeddings=[[1.0, 2.0]])


def test_embed_query_unloads_embedding_model_after_request():
    client = FakeEmbedClient()
    service = OllamaEmbeddings(model="embed-model", client=client)

    embedding = service.embed_query("  question  ")

    assert embedding == [1.0, 2.0]
    assert client.calls == [
        {
            "model": "embed-model",
            "input": "question",
            "keep_alive": 0,
        }
    ]


def test_batch_embeddings_keep_model_loaded_between_batches():
    client = FakeEmbedClient()
    service = OllamaEmbeddings(
        model="embed-model",
        batch_size=1,
        client=client,
    )

    service.embed_texts(["first", "second"])

    assert all("keep_alive" not in call for call in client.calls)
