from dataclasses import dataclass

import pytest
from pydantic import BaseModel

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


class StructuredAnswer(BaseModel):
    title: str
    count: int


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


def test_generate_structured_uses_schema_and_validates_response():
    client = FakeChatClient('{"title":"Tax reform","count":2}')
    llm = OllamaLLM(
        model="test-model",
        keep_alive="10m",
        client=client,
    )

    result = llm.generate_structured(
        "System rules",
        "Extract proposals",
        StructuredAnswer,
    )

    assert result == StructuredAnswer(title="Tax reform", count=2)
    call = client.calls[0]
    assert call["format"] == StructuredAnswer.model_json_schema()
    assert call["keep_alive"] == "10m"
    assert call["think"] is False
    assert '"title"' in call["messages"][1]["content"]
