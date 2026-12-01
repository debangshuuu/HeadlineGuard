
import pytest

from pydantic import BaseModel, Field

from headlineguard.llm import LLMError, LLMJSONError, LLMResponse
from tests.fakes import FakeLLMClient


class SampleAnswer(BaseModel):
    company: str
    confidence: float = Field(ge=0, le=1)


VALID_JSON = '{"company": "Infosys", "confidence": 0.9}'


def request_answer(fake):
    """Request a structured answer using the fake client."""

    return fake.json_call(
        model="test/model",
        system="Identify the company.",
        user="Infosys reports earnings.",
        schema=SampleAnswer,
    )


def test_valid_json_response():
    fake = FakeLLMClient([
        LLMResponse(content=VALID_JSON)
    ])

    result = request_answer(fake)

    assert isinstance(result, SampleAnswer)
    assert result.company == "Infosys"
    assert result.confidence == 0.9
    assert len(fake.calls) == 1


def test_json_mode_enabled():
    fake = FakeLLMClient([
        LLMResponse(content=VALID_JSON)
    ])

    request_answer(fake)

    assert fake.calls[0]["json_mode"] is True


def test_schema_in_system_prompt():
    fake = FakeLLMClient([
        LLMResponse(content=VALID_JSON)
    ])

    request_answer(fake)

    system_message = fake.calls[0]["messages"][0]["content"]

    assert "company" in system_message
    assert "confidence" in system_message
    assert "schema" in system_message


def test_markdown_code_fences():
    fake = FakeLLMClient([
        LLMResponse(
            content=f"```json\n{VALID_JSON}\n```"
        )
    ])

    result = request_answer(fake)

    assert result.company == "Infosys"
    assert len(fake.calls) == 1


def test_malformed_json_repaired():
    fake = FakeLLMClient([
        LLMResponse(content="not valid JSON"),
        LLMResponse(content=VALID_JSON),
    ])

    result = request_answer(fake)

    assert result.company == "Infosys"
    assert len(fake.calls) == 2


def test_invalid_schema_repaired():
    fake = FakeLLMClient([
        LLMResponse(
            content='{"company": "Infosys", "confidence": 5}'
        ),
        LLMResponse(content=VALID_JSON),
    ])

    result = request_answer(fake)

    assert result.confidence == 0.9
    assert len(fake.calls) == 2


def test_repair_contains_validation_feedback():
    fake = FakeLLMClient([
        LLMResponse(content="invalid"),
        LLMResponse(content=VALID_JSON),
    ])

    request_answer(fake)

    repair_message = fake.calls[1]["messages"][-1]

    assert repair_message["role"] == "user"
    assert "failed validation" in repair_message["content"]


def test_repeated_invalid_json_raises_error():
    fake = FakeLLMClient([
        LLMResponse(content="invalid"),
        LLMResponse(content="still invalid"),
    ])

    with pytest.raises(LLMJSONError):
        request_answer(fake)

    assert len(fake.calls) == 2


def test_empty_response_repaired():
    fake = FakeLLMClient([
        LLMResponse(content=None),
        LLMResponse(content=VALID_JSON),
    ])

    result = request_answer(fake)

    assert result.company == "Infosys"
    assert len(fake.calls) == 2


def test_missing_required_field_repaired():
    fake = FakeLLMClient([
        LLMResponse(content='{"company": "Infosys"}'),
        LLMResponse(content=VALID_JSON),
    ])

    result = request_answer(fake)

    assert result.confidence == 0.9
    assert len(fake.calls) == 2


def test_network_error_not_treated_as_json_error():
    fake = FakeLLMClient([
        LLMError("Connection failed")
    ])

    with pytest.raises(LLMError, match="Connection failed"):
        request_answer(fake)

    assert len(fake.calls) == 1
