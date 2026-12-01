
import json
import logging

from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    APIStatusError,
)

from typing import TypeVar

from pydantic import BaseModel, Field, ValidationError

from tenacity import (
    Retrying,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from headlineguard.config import Settings, get_settings


logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


# Custom exceptions

class LLMError(Exception):
    """Raised when an LLM request fails."""


class LLMJSONError(LLMError):
    """Raised when an LLM returns invalid structured data."""


# Response models

class ToolCall(BaseModel):
    """A tool execution requested by the LLM."""

    id: str
    name: str
    arguments: dict


class LLMResponse(BaseModel):
    """A normalized response from any supported LLM."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: dict = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict)


def is_retryable(error: BaseException) -> bool:
    """Determine whether an API failure can be retried."""

    if isinstance(error, APIConnectionError):
        return True

    if isinstance(error, APIStatusError):
        return (
            error.status_code == 429
            or 500 <= error.status_code < 600
        )

    return False


class LLMClient:
    """Shared client for communicating with hosted LLMs."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ):
        self.settings = settings or get_settings()

        if client is not None:
            self.client = client
        else:
            if not self.settings.openrouter_api_key.strip():
                raise LLMError("OPENROUTER_API_KEY is missing")

            self.client = OpenAI(
                api_key=self.settings.openrouter_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_s,
                max_retries=0,
            )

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
        """Send a request and normalize the model response."""

        if not model.strip():
            raise LLMError("Model name cannot be empty")

        request = {
            "model": model,
            "messages": messages,
            "temperature": (
                self.settings.temperature
                if temperature is None
                else temperature
            ),
            "timeout": (
                self.settings.llm_timeout_s
                if timeout is None
                else timeout
            ),
        }

        if tools is not None:
            request["tools"] = tools

        if tool_choice is not None:
            request["tool_choice"] = tool_choice

        if json_mode:
            request["response_format"] = {
                "type": "json_object"
            }

        try:
            retryer = Retrying(
                stop=stop_after_attempt(
                    self.settings.llm_max_retries + 1
                ),
                wait=wait_exponential(
                    multiplier=1,
                    min=1,
                    max=8,
                ),
                retry=retry_if_exception(is_retryable),
                reraise=True,
            )

            response = retryer(
                self.client.chat.completions.create,
                **request,
            )

        except APIError as error:
            logger.warning(
                "LLM request failed: %s",
                type(error).__name__,
            )

            raise LLMError(
                f"LLM request failed: {type(error).__name__}"
            ) from error

        return self._parse_response(response)

    def json_call(
        self,
        model: str,
        system: str,
        user: str,
        schema: type[ModelT],
    ) -> ModelT:
        """Request structured JSON and validate it against a schema."""

        schema_json = json.dumps(
            schema.model_json_schema(),
            ensure_ascii=False,
        )

        messages = [
            {
                "role": "system",
                "content": (
                    system
                    + "\n\nReturn only a valid JSON object "
                    "matching this schema:\n"
                    + schema_json
                ),
            },
            {
                "role": "user",
                "content": user,
            },
        ]

        for attempt in range(2):
            response = self.chat(
                model=model,
                messages=messages,
                json_mode=True,
            )

            raw_content = response.content or ""
            content = self._strip_code_fences(raw_content)

            try:
                return schema.model_validate_json(content)

            except ValidationError as error:
                if attempt == 1:
                    raise LLMJSONError(
                        "LLM returned invalid JSON after one repair attempt"
                    ) from error

                logger.warning(
                    "Invalid structured response; requesting repair"
                )

                messages = [
                    *messages,
                    {
                        "role": "assistant",
                        "content": raw_content,
                    },
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed validation.\n"
                            f"Validation errors:\n{error}\n\n"
                            "Correct the errors and return only "
                            "a valid JSON object matching the schema."
                        ),
                    },
                ]

        raise LLMJSONError("JSON validation failed")

    @staticmethod
    def _strip_code_fences(content: str) -> str:
        """Remove surrounding Markdown code fences from JSON."""

        content = content.strip()

        if content.startswith("```") and content.endswith("```"):
            lines = content.splitlines()

            if len(lines) >= 3:
                return "\n".join(lines[1:-1]).strip()

        return content

    @staticmethod
    def _parse_response(response) -> LLMResponse:
        """Convert an SDK response into our shared format."""

        if not response.choices:
            raise LLMError("LLM returned no choices")

        message = response.choices[0].message

        parsed_calls = []

        for call in message.tool_calls or []:
            raw_arguments = call.function.arguments

            try:
                arguments = json.loads(raw_arguments)

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be a JSON object"
                    )

            except (json.JSONDecodeError, ValueError, TypeError):
                arguments = {
                    "_parse_error": raw_arguments
                }

            parsed_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=arguments,
                )
            )

        usage = (
            response.usage.model_dump()
            if response.usage is not None
            else {}
        )

        return LLMResponse(
            content=message.content,
            tool_calls=parsed_calls,
            usage=usage,
            raw=response.model_dump(mode="json"),
        )
