from typing import Protocol

import ollama


class ChatClient(Protocol):
    def chat(self, **kwargs: object) -> object: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen3.5:9b",
        host: str = "http://localhost:11434",
        context_size: int = 8192,
        client: ChatClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("LLM model cannot be empty")
        if context_size <= 0:
            raise ValueError("context_size must be greater than 0")

        self.model = model
        self.host = host
        self.context_size = context_size
        self.client = client or ollama.Client(host=host)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        system_prompt = system_prompt.strip()
        user_prompt = user_prompt.strip()

        if not system_prompt:
            raise ValueError("System prompt cannot be empty")
        if not user_prompt:
            raise ValueError("User prompt cannot be empty")

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0.1,
                "num_ctx": self.context_size,
            },
            think=False,
            keep_alive=0,
        )
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty response")

        return content.strip()
