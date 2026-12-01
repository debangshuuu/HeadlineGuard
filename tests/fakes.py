
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

from headlineguard.config import Settings
from headlineguard.llm import LLMClient, LLMResponse


class FakeLLMClient(LLMClient):
    """Scripted LLM client for offline testing."""

    def __init__(
        self,
        script: list[LLMResponse | Exception]
        | Callable[..., LLMResponse],
    ):
        super().__init__(
            settings=Settings(
                _env_file=None,
                openrouter_api_key="fake-test-key",
            ),
            client=Mock(),
        )

        self.script = (
            script if callable(script) else list(script)
        )

        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        """Return a predefined response without network access."""

        call = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "json_mode": json_mode,
            "temperature": temperature,
            "timeout": timeout,
        }

        self.calls.append(call)

        if callable(self.script):
            response = self.script(**call)

        else:
            if not self.script:
                raise AssertionError(
                    "FakeLLMClient script exhausted"
                )

            response = self.script.pop(0)

        if isinstance(response, Exception):
            raise response

        if not isinstance(response, LLMResponse):
            raise TypeError(
                "Fake response must be an LLMResponse"
            )

        return response
