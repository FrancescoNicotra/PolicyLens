from dataclasses import dataclass

import pytest

from app.llm.ollama_client import OllamaLLM


@dataclass
class FakeMessage:
    content: str


@dataclass
class FakeResponse:
    message: FakeMessage


class FakeChatClient:
    def __init__(self, content: str = "Generated answer") -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def chat(self, **kwargs: object) -> FakeResponse:
        self.calls.append(kwargs)
        return FakeResponse(message=FakeMessage(content=self.content))


def test_generate_sends_system_and_user_messages():
    client = FakeChatClient()
    llm = OllamaLLM(model="test-model", client=client)

    answer = llm.generate("System rules", "User question")

    assert answer == "Generated answer"
    assert client.calls == [
        {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "System rules"},
                {"role": "user", "content": "User question"},
            ],
            "options": {"temperature": 0.1, "num_ctx": 8192},
            "think": False,
            "keep_alive": 0,
        }
    ]


def test_generate_rejects_an_empty_response():
    llm = OllamaLLM(client=FakeChatClient("  "))

    with pytest.raises(RuntimeError, match="empty response"):
        llm.generate("System rules", "User question")
