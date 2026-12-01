
import pytest

from headlineguard.llm import LLMError, LLMResponse
from tests.fakes import FakeLLMClient


def test_sequential_responses():
    fake = FakeLLMClient([
        LLMResponse(content="First"),
        LLMResponse(content="Second"),
    ])

    first = fake.chat(model="test/model", messages=[])
    second = fake.chat(model="test/model", messages=[])

    assert first.content == "First"
    assert second.content == "Second"


def test_script_exhaustion():
    fake = FakeLLMClient([])

    with pytest.raises(AssertionError, match="exhausted"):
        fake.chat(model="test/model", messages=[])


def test_scripted_exception():
    fake = FakeLLMClient([
        LLMError("Simulated API failure")
    ])

    with pytest.raises(LLMError, match="Simulated"):
        fake.chat(model="test/model", messages=[])


def test_call_recording():
    fake = FakeLLMClient([
        LLMResponse(content="Hello")
    ])

    fake.chat(
        model="test/model",
        messages=[{"role": "user", "content": "Hello"}],
        json_mode=True,
    )

    assert len(fake.calls) == 1
    assert fake.calls[0]["model"] == "test/model"
    assert fake.calls[0]["json_mode"] is True
    assert fake.calls[0]["messages"][0]["content"] == "Hello"


def test_callable_script():
    def respond(**kwargs):
        return LLMResponse(content=kwargs["model"])

    fake = FakeLLMClient(respond)

    result = fake.chat(
        model="provider/model-a",
        messages=[],
    )

    assert result.content == "provider/model-a"


def test_original_script_not_modified():
    script = [
        LLMResponse(content="Hello")
    ]

    fake = FakeLLMClient(script)

    fake.chat(model="test/model", messages=[])

    assert len(script) == 1


def test_invalid_script_response():
    fake = FakeLLMClient(["invalid response"])

    with pytest.raises(TypeError):
        fake.chat(model="test/model", messages=[])
