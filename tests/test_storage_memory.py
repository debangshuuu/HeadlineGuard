"""Tests for headlineguard.storage.memory."""

from datetime import datetime, timedelta, timezone

import pytest

from headlineguard.models import Decision, EntityFact, make_headline
from headlineguard.storage.db import get_connection, init_db
from headlineguard.storage.decisions import save_decision
from headlineguard.storage.memory import (
    is_fact_fresh,
    lookup_entity_facts,
    save_entity_fact,
)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "memory.db"
    init_db(path)
    return path


def _make_fact(
    *,
    company_name: str = "Maruti Suzuki India Limited",
    listed: bool = True,
    ticker: str | None = "MARUTI",
    exchange: str | None = "NSE",
    business_summary: str = "Manufactures and sells passenger vehicles in India.",
    evidence_urls: list[str] | None = None,
    verified_at: datetime | None = None,
) -> EntityFact:
    return EntityFact(
        company_name=company_name,
        listed=listed,
        ticker=ticker if listed else None,
        exchange=exchange if listed else None,
        business_summary=business_summary,
        evidence_urls=evidence_urls if evidence_urls is not None else ["https://example.com/nse"],
        verified_at=verified_at or datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
    )


def test_is_fact_fresh_respects_ttl_boundary():
    now = datetime(2026, 12, 31, 10, 0, tzinfo=timezone.utc)
    assert is_fact_fresh(now, ttl_days=30, now=now) is True
    assert is_fact_fresh(now - timedelta(days=30), ttl_days=30, now=now) is True
    assert is_fact_fresh(now - timedelta(days=30, seconds=1), ttl_days=30, now=now) is False
    assert is_fact_fresh(now + timedelta(days=365), ttl_days=30, now=now) is False

    with pytest.raises(ValueError):
        is_fact_fresh(now, ttl_days=-1, now=now)


def test_save_and_lookup_listed_and_unlisted_facts(db_path):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    listed_fact = _make_fact(verified_at=now - timedelta(days=2))
    unlisted_fact = _make_fact(
        company_name="Parle Agro Private Limited",
        listed=False,
        business_summary="Makes Frooti and Appy beverages.",
        evidence_urls=["https://www.parleagro.com/about-us"],
        verified_at=now - timedelta(days=1),
    )

    save_entity_fact(db_path, "Maruti Suzuki Ltd.", listed_fact)
    save_entity_fact(db_path, "Parle Agro", unlisted_fact)

    listed_results = lookup_entity_facts(db_path, "Maruti Suzuki", now=now)
    assert listed_results == [listed_fact]

    unlisted_results = lookup_entity_facts(db_path, "Parle Agro Private Limited", now=now)
    assert unlisted_results == [unlisted_fact]
    assert unlisted_results[0].listed is False
    assert unlisted_results[0].ticker is None


def test_lookup_filters_stale_facts_unless_include_stale(db_path):
    now = datetime(2026, 12, 31, 10, 0, tzinfo=timezone.utc)
    stale = _make_fact(
        business_summary="Old summary",
        verified_at=now - timedelta(days=45),
    )
    fresh = _make_fact(
        business_summary="Fresh summary",
        verified_at=now - timedelta(days=5),
    )

    save_entity_fact(db_path, "Maruti Suzuki", fresh)
    save_entity_fact(db_path, "Maruti Suzuki", stale)

    fresh_only = lookup_entity_facts(db_path, "Maruti Suzuki", ttl_days=30, now=now)
    assert [f.business_summary for f in fresh_only] == ["Fresh summary"]

    all_facts = lookup_entity_facts(
        db_path, "Maruti Suzuki", ttl_days=30, include_stale=True, now=now
    )
    assert [f.business_summary for f in all_facts] == ["Fresh summary", "Old summary"]


def test_save_entity_fact_links_source_decision_id(db_path):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    decision = Decision(
        id="dec-1",
        run_id="run-1",
        headline=make_headline("Infosys wins deal"),
        status="signal",
        reason_code="verified",
        reason_text="Verified.",
        created_at=now,
    )
    decision_row_id = save_decision(db_path, decision)
    fact_id = save_entity_fact(
        db_path,
        "Infosys",
        _make_fact(
            company_name="Infosys Limited",
            ticker="INFY",
            verified_at=now,
        ),
        source_decision_id=decision_row_id,
    )

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT source_decision_id FROM entity_facts WHERE id = ?",
            (fact_id,),
        ).fetchone()
    assert row["source_decision_id"] == decision_row_id


def test_save_blank_name_raises_and_blank_lookup_returns_empty(db_path):
    with pytest.raises(ValueError):
        save_entity_fact(db_path, "   ", _make_fact())

    assert lookup_entity_facts(db_path, "   ") == []


def test_save_listed_fact_requires_ticker_and_exchange(db_path):
    missing_exchange = _make_fact(
        company_name="Infosys Limited",
        listed=True,
        ticker="INFY",
        exchange=None,
    )
    with pytest.raises(ValueError, match="ticker and exchange"):
        save_entity_fact(db_path, "Infosys", missing_exchange)


def test_lookup_handles_legacy_single_evidence_url_and_whole_second_timestamp(db_path):
    now = datetime(2026, 12, 3, 12, 0, 5, tzinfo=timezone.utc)
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO entity_facts "
            "(entity_name, normalized_name, company_name, ticker, exchange, "
            "relationship, evidence_url, verified_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "Infosys",
                "infosys",
                "Infosys Limited",
                "INFY",
                "NSE",
                "IT services",
                "https://example.com/legacy",
                "2026-12-03T12:00:00Z",
            ),
        )

    results = lookup_entity_facts(db_path, "Infosys", now=now)
    assert len(results) == 1
    assert results[0].evidence_urls == ["https://example.com/legacy"]
