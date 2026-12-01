
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from headlineguard.models import (
    Decision,
    Extraction,
    Headline,
    Verdict,
    make_headline,
)


def test_make_headline():
    headline = make_headline("Infosys reports earnings")

    assert headline.title == "Infosys reports earnings"
    assert headline.source == "manual"
    assert len(headline.id) == 12


def test_headline_id_is_consistent():
    first = make_headline("Infosys reports earnings")
    second = make_headline("Infosys reports earnings")

    assert first.id == second.id


def test_different_headlines_have_different_ids():
    first = make_headline("Infosys reports earnings")
    second = make_headline("Tata Steel announces expansion")

    assert first.id != second.id


def test_different_links_have_different_ids():
    first = make_headline(
        "Company reports earnings",
        link="https://example.com/article-one",
    )
    second = make_headline(
        "Company reports earnings",
        link="https://example.com/article-two",
    )

    assert first.id != second.id


def test_valid_extraction():
    extraction = Extraction(
        primary_company_mention="Infosys",
        topic="Quarterly earnings",
        sentiment_hint="positive",
        extraction_confidence=0.9,
    )

    assert extraction.primary_company_mention == "Infosys"
    assert extraction.sentiment_hint == "positive"


def test_invalid_confidence():
    with pytest.raises(ValidationError):
        Extraction(
            primary_company_mention="Infosys",
            topic="Quarterly earnings",
            extraction_confidence=1.5,
        )


def test_invalid_sentiment():
    with pytest.raises(ValidationError):
        Extraction(
            primary_company_mention="Infosys",
            topic="Quarterly earnings",
            sentiment_hint="excellent",
            extraction_confidence=0.9,
        )


def test_invalid_verdict_outcome():
    with pytest.raises(ValidationError):
        Verdict(
            outcome="unknown",
            confidence=0.8,
            rationale="Test verdict",
        )


def test_independent_default_lists():
    first = Verdict(
        outcome="unresolved",
        confidence=0.2,
        rationale="Insufficient evidence",
    )

    second = Verdict(
        outcome="unresolved",
        confidence=0.2,
        rationale="Insufficient evidence",
    )

    first.evidence_urls.append("https://example.com")

    assert second.evidence_urls == []


def test_headline_serialization():
    headline = make_headline("Infosys reports earnings")

    restored = Headline.model_validate_json(
        headline.model_dump_json()
    )

    assert restored == headline


def test_decision_serialization():
    headline = make_headline("Ambiguous company news")

    decision = Decision(
        id=f"{headline.id}-test1234",
        run_id="test1234",
        headline=headline,
        status="held",
        reason_code="AMBIGUOUS_ENTITY",
        reason_text="The company could not be identified.",
        created_at=datetime.now(timezone.utc),
    )

    restored = Decision.model_validate_json(
        decision.model_dump_json()
    )

    assert restored == decision
    assert restored.paper_action is None
