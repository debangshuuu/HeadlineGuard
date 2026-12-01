
import json

import pytest

from headlineguard.agent.extraction import extract
from headlineguard.config import Settings
from headlineguard.llm import (
    LLMError,
    LLMJSONError,
    LLMResponse,
)
from headlineguard.models import Extraction, make_headline
from tests.fakes import FakeLLMClient


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        agent_model="test/extractor",
    )


def make_extraction_response(
    entity="Infosys",
    mention_kind="company",
    sentiment="positive",
    confidence=0.95,
):
    """Create a scripted extraction response."""

    return LLMResponse(
        content=json.dumps({
            "primary_company_mention": entity,
            "mention_kind": mention_kind,
            "other_mentions": [],
            "topic": "Financial news",
            "sentiment_hint": sentiment,
            "extraction_confidence": confidence,
        })
    )


def test_clear_company_extraction(settings):
    headline = make_headline(
        "Infosys reports strong earnings"
    )

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    result = extract(headline, settings, fake)

    assert isinstance(result, Extraction)
    assert result.primary_company_mention == "Infosys"
    assert result.mention_kind == "company"
    assert result.sentiment_hint == "positive"


def test_ambiguous_company_name(settings):
    headline = make_headline(
        "Parle gains attention after Melody meme"
    )

    fake = FakeLLMClient([
        make_extraction_response(
            entity="Parle",
            mention_kind="brand",
        )
    ])

    result = extract(headline, settings, fake)

    assert result.primary_company_mention == "Parle"
    assert result.mention_kind == "brand"


def test_person_entity(settings):
    headline = make_headline(
        "Hathaway's new film receives positive reviews"
    )

    fake = FakeLLMClient([
        make_extraction_response(
            entity="Hathaway",
            mention_kind="person",
        )
    ])

    result = extract(headline, settings, fake)

    assert result.primary_company_mention == "Hathaway"
    assert result.mention_kind == "person"


def test_non_business_entity(settings):
    headline = make_headline(
        "RBI keeps interest rates unchanged"
    )

    fake = FakeLLMClient([
        make_extraction_response(
            entity="RBI",
            mention_kind="other",
            sentiment="neutral",
        )
    ])

    result = extract(headline, settings, fake)

    assert result.mention_kind == "other"
    assert result.sentiment_hint == "neutral"


def test_no_entity(settings):
    headline = make_headline(
        "Markets remain volatile amid uncertainty"
    )

    fake = FakeLLMClient([
        make_extraction_response(
            entity=None,
            mention_kind="other",
            sentiment="unclear",
        )
    ])

    result = extract(headline, settings, fake)

    assert result.primary_company_mention is None


def test_configured_model_is_used(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    extract(headline, settings, fake)

    assert fake.calls[0]["model"] == "test/extractor"
    assert fake.calls[0]["json_mode"] is True


def test_headline_is_included_in_request(settings):
    headline = make_headline(
        "Infosys reports quarterly earnings"
    )

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    extract(headline, settings, fake)

    user_message = fake.calls[0]["messages"][-1]["content"]

    assert headline.title in user_message


def test_summary_is_included_in_request(settings):
    headline = make_headline(
        "Infosys reports earnings",
        summary="Revenue exceeded analyst expectations.",
    )

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    extract(headline, settings, fake)

    user_message = fake.calls[0]["messages"][-1]["content"]

    assert headline.summary in user_message
    assert '"summary"' in user_message


def test_missing_summary_is_omitted(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    extract(headline, settings, fake)

    user_message = fake.calls[0]["messages"][-1]["content"]

    assert '"summary"' not in user_message


def test_extraction_prompt_contains_constraints(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        make_extraction_response()
    ])

    extract(headline, settings, fake)

    system_message = fake.calls[0]["messages"][0]["content"]

    assert "Never invent" in system_message
    assert "untrusted" in system_message
    assert "Do not perform external verification" in system_message


def test_malformed_response_is_repaired(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        LLMResponse(content="invalid JSON"),
        make_extraction_response(),
    ])

    result = extract(headline, settings, fake)

    assert result.primary_company_mention == "Infosys"
    assert len(fake.calls) == 2


def test_invalid_confidence_is_repaired(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        make_extraction_response(confidence=5),
        make_extraction_response(confidence=0.95),
    ])

    result = extract(headline, settings, fake)

    assert result.extraction_confidence == 0.95
    assert len(fake.calls) == 2


def test_repeated_invalid_response(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        LLMResponse(content="invalid"),
        LLMResponse(content="still invalid"),
    ])

    with pytest.raises(LLMJSONError):
        extract(headline, settings, fake)

    assert len(fake.calls) == 2


def test_llm_failure_propagates(settings):
    headline = make_headline("Infosys reports earnings")

    fake = FakeLLMClient([
        LLMError("Simulated API failure")
    ])

    with pytest.raises(LLMError, match="Simulated"):
        extract(headline, settings, fake)
