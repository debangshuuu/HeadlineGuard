
from unittest.mock import Mock

import httpx
import pytest

from openai import (
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
)

from headlineguard.config import Settings
from headlineguard.llm import (
    LLMClient,
    LLMError,
    LLMResponse,
)


@pytest.fixture
def sdk():
    """Fake OpenAI SDK client."""
    return Mock()


@pytest.fixture
def settings():
    """Configuration that requires no real credentials."""
    return Settings(
        _env_file=None,
        openrouter_api_key="fake-test-key",
        llm_max_retries=2,
        temperature=0,
        llm_timeout_s=40,
    )


@pytest.fixture
def llm(settings, sdk):
    """LLM client using the fake SDK."""
    return LLMClient(settings=settings, client=sdk)


@pytest.fixture(autouse=True)
def disable_retry_wait(monkeypatch):
    """Avoid unnecessary waiting during retry tests."""
    monkeypatch.setattr(
        "headlineguard.llm.wait_exponential",
        lambda **kwargs: lambda state: 0,
    )


def make_response(content=None, tool_calls=None):
    """Build a fake SDK response."""

    response = Mock()

    message = Mock()
    message.content = content
    message.tool_calls = tool_calls or []

    response.choices = [Mock(message=message)]
    response.usage = None
    response.model_dump.return_value = {}

    return response


def make_tool_call(arguments):
    """Build a fake tool call."""

    call = Mock()
    call.id = "call_001"
    call.function.name = "lookup_listing"
    call.function.arguments = arguments

    return call


def make_status_error(status_code):
    """Build an SDK exception with an HTTP status code."""

    request = httpx.Request(
        "POST",
        "https://example.com",
    )

    response = httpx.Response(
        status_code,
        request=request,
    )

    return APIStatusError(
        "Test API failure",
        response=response,
        body=None,
    )


def test_text_response(llm, sdk):
    sdk.chat.completions.create.return_value = (
        make_response(content="Hello")
    )

    result = llm.chat(
        model="test/model",
        messages=[{"role": "user", "content": "Hello"}],
    )

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello"
    assert result.tool_calls == []


def test_tool_call_parsing(llm, sdk):
    call = make_tool_call('{"query": "Infosys"}')

    sdk.chat.completions.create.return_value = (
        make_response(tool_calls=[call])
    )

    result = llm.chat(
        model="test/model",
        messages=[],
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "lookup_listing"
    assert result.tool_calls[0].arguments == {
        "query": "Infosys"
    }


def test_malformed_tool_arguments(llm, sdk):
    call = make_tool_call("{invalid JSON")

    sdk.chat.completions.create.return_value = (
        make_response(tool_calls=[call])
    )

    result = llm.chat(
        model="test/model",
        messages=[],
    )

    assert result.tool_calls[0].arguments == {
        "_parse_error": "{invalid JSON"
    }


def test_non_object_tool_arguments(llm, sdk):
    call = make_tool_call('["Infosys"]')

    sdk.chat.completions.create.return_value = (
        make_response(tool_calls=[call])
    )

    result = llm.chat(
        model="test/model",
        messages=[],
    )

    assert "_parse_error" in result.tool_calls[0].arguments


def test_json_mode(llm, sdk):
    sdk.chat.completions.create.return_value = (
        make_response(content='{"company": "Infosys"}')
    )

    llm.chat(
        model="test/model",
        messages=[],
        json_mode=True,
    )

    kwargs = sdk.chat.completions.create.call_args.kwargs

    assert kwargs["response_format"] == {
        "type": "json_object"
    }


def test_request_configuration(llm, sdk):
    sdk.chat.completions.create.return_value = (
        make_response(content="Hello")
    )

    llm.chat(
        model="test/model",
        messages=[],
        temperature=0.5,
        timeout=15,
    )

    kwargs = sdk.chat.completions.create.call_args.kwargs

    assert kwargs["model"] == "test/model"
    assert kwargs["temperature"] == 0.5
    assert kwargs["timeout"] == 15


def test_tool_schemas_are_forwarded(llm, sdk):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_listing",
                "description": "Find a company",
                "parameters": {"type": "object"},
            },
        }
    ]

    sdk.chat.completions.create.return_value = (
        make_response(content="Hello")
    )

    llm.chat(
        model="test/model",
        messages=[],
        tools=tools,
        tool_choice="auto",
    )

    kwargs = sdk.chat.completions.create.call_args.kwargs

    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"


def test_timeout_retry(llm, sdk):
    sdk.chat.completions.create.side_effect = [
        APITimeoutError(
            request=httpx.Request(
                "POST",
                "https://example.com",
            )
        ),
        make_response(content="Recovered"),
    ]

    result = llm.chat(
        model="test/model",
        messages=[],
    )

    assert result.content == "Recovered"
    assert sdk.chat.completions.create.call_count == 2


def test_connection_failure_exhausts_retries(llm, sdk):
    sdk.chat.completions.create.side_effect = (
        APIConnectionError(
            request=httpx.Request(
                "POST",
                "https://example.com",
            )
        )
    )

    with pytest.raises(LLMError):
        llm.chat(
            model="test/model",
            messages=[],
        )

    assert sdk.chat.completions.create.call_count == 3


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_retryable_http_errors(llm, sdk, status_code):
    sdk.chat.completions.create.side_effect = [
        make_status_error(status_code),
        make_response(content="Recovered"),
    ]

    result = llm.chat(
        model="test/model",
        messages=[],
    )

    assert result.content == "Recovered"
    assert sdk.chat.completions.create.call_count == 2


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_non_retryable_http_errors(llm, sdk, status_code):
    sdk.chat.completions.create.side_effect = (
        make_status_error(status_code)
    )

    with pytest.raises(LLMError):
        llm.chat(
            model="test/model",
            messages=[],
        )

    assert sdk.chat.completions.create.call_count == 1


def test_empty_response(llm, sdk):
    response = Mock()
    response.choices = []

    sdk.chat.completions.create.return_value = response

    with pytest.raises(LLMError, match="no choices"):
        llm.chat(
            model="test/model",
            messages=[],
        )


def test_missing_api_key():
    settings = Settings(
        _env_file=None,
        openrouter_api_key="",
    )

    with pytest.raises(LLMError, match="API_KEY"):
        LLMClient(settings=settings)


def test_missing_model_name(llm):
    with pytest.raises(LLMError, match="Model name"):
        llm.chat(
            model="",
            messages=[],
        )
