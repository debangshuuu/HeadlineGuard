"""Tests for headlineguard.storage.decisions."""

from datetime import datetime, timezone

import pytest

from headlineguard.models import (
    Decision,
    Extraction,
    HumanReview,
    Verdict,
    make_headline,
)
from headlineguard.storage.db import get_connection, init_db
from headlineguard.storage.decisions import (
    StoredDecision,
    get_decision,
    list_decisions,
    save_decision,
    update_human_review,
)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "decisions.db"
    init_db(path)
    return path


def _make_decision(
    *,
    decision_id: str = "dec-1",
    title: str = "Reliance posts record quarterly profit",
    company_name: str | None = "Reliance Industries",
    outcome: str | None = "resolved",
    status: str = "signal",
    paper_action: str | None = "BUY",
    created_at: datetime | None = None,
    human_review: HumanReview | None = None,
) -> Decision:
    verdict = None
    if outcome is not None:
        verdict = Verdict(
            outcome=outcome,
            company_name=company_name,
            ticker="RELIANCE" if company_name else None,
            exchange="NSE" if company_name else None,
            link_verified=outcome == "resolved",
            confidence=0.92,
            rationale="Verified against NSE listing and business profile.",
            evidence_urls=["https://example.com/news"],
        )

    return Decision(
        id=decision_id,
        run_id="run-1",
        headline=make_headline(title),
        extraction=Extraction(
            primary_company_mention=company_name,
            topic="quarterly earnings",
            sentiment_hint="positive",
            extraction_confidence=0.95,
        ),
        verdict=verdict,
        status=status,
        reason_code="verified_signal" if status == "signal" else "needs_review",
        reason_text="Verified company and positive sentiment.",
        paper_action=paper_action,
        created_at=created_at or datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc),
        human_review=human_review,
    )


# ---------- save_decision & get_decision ----------


def test_save_and_get_decision_round_trip(db_path):
    decision = _make_decision()
    row_id = save_decision(db_path, decision)

    assert isinstance(row_id, int)
    loaded = get_decision(db_path, row_id)
    assert loaded == decision


def test_save_decision_without_verdict_uses_unresolved_outcome(db_path):
    decision = _make_decision(
        company_name="Parle",
        outcome=None,
        status="held",
        paper_action=None,
    )
    row_id = save_decision(db_path, decision)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT outcome, entity_name, signal FROM decisions WHERE id = ?",
            (row_id,),
        ).fetchone()

    assert row["outcome"] == "unresolved"
    assert row["entity_name"] == "Parle"
    assert row["signal"] is None


def test_get_decision_returns_none_when_missing(db_path):
    assert get_decision(db_path, 999) is None


# ---------- list_decisions ----------


def test_list_decisions_orders_newest_first(db_path):
    older = _make_decision(
        decision_id="d-old",
        title="Older headline",
        created_at=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
    )
    newer = _make_decision(
        decision_id="d-new",
        title="Newer headline",
        created_at=datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc),
    )
    save_decision(db_path, older)
    save_decision(db_path, newer)

    results = list_decisions(db_path)
    assert [item.decision.id for item in results] == ["d-new", "d-old"]


def test_list_decisions_preserves_fractional_seconds_and_whole_second_rows(db_path):
    # Save newer sub-second timestamp first, then older sub-second timestamp.
    save_decision(
        db_path,
        _make_decision(
            decision_id="d-900",
            created_at=datetime(2026, 12, 2, 10, 0, 0, 900000, tzinfo=timezone.utc),
        ),
    )
    save_decision(
        db_path,
        _make_decision(
            decision_id="d-100",
            created_at=datetime(2026, 12, 2, 10, 0, 0, 100000, tzinfo=timezone.utc),
        ),
    )

    # Simulate legacy/default rows stored with whole-second "Z" timestamps.
    legacy_zero = _make_decision(
        decision_id="d-legacy-0",
        created_at=datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc),
    )
    legacy_next = _make_decision(
        decision_id="d-legacy-1",
        created_at=datetime(2026, 12, 2, 10, 0, 1, tzinfo=timezone.utc),
    )
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO decisions (created_at, headline, outcome, record_json) "
            "VALUES (?, ?, ?, ?)",
            ("2026-12-02T10:00:00Z", legacy_zero.headline.title, "resolved", legacy_zero.model_dump_json()),
        )
        conn.execute(
            "INSERT INTO decisions (created_at, headline, outcome, record_json) "
            "VALUES (?, ?, ?, ?)",
            ("2026-12-02T10:00:01Z", legacy_next.headline.title, "resolved", legacy_next.model_dump_json()),
        )

    results = list_decisions(db_path)
    assert [item.decision.id for item in results] == [
        "d-legacy-1",
        "d-900",
        "d-100",
        "d-legacy-0",
    ]


def test_list_decisions_row_id_supports_get_and_review(db_path):
    save_decision(
        db_path,
        _make_decision(decision_id="d-review", status="held", outcome="ambiguous", paper_action=None),
    )

    items = list_decisions(db_path)
    assert len(items) == 1
    item = items[0]
    assert isinstance(item, StoredDecision)
    assert get_decision(db_path, item.row_id) == item.decision

    reviewed = update_human_review(
        db_path,
        item.row_id,
        action="approve",
        note="Confirmed via list",
    )
    assert get_decision(db_path, item.row_id) == reviewed


def test_list_decisions_filters_by_outcome_entity_and_unreviewed(db_path):
    reviewed = HumanReview(
        action="approve",
        note="Looks right",
        at=datetime(2026, 12, 2, 11, 0, tzinfo=timezone.utc),
    )
    save_decision(
        db_path,
        _make_decision(
            decision_id="d1",
            company_name="Reliance Industries",
            outcome="resolved",
            human_review=reviewed,
        ),
    )
    save_decision(
        db_path,
        _make_decision(
            decision_id="d2",
            company_name="TCS",
            outcome="resolved",
        ),
    )
    save_decision(
        db_path,
        _make_decision(
            decision_id="d3",
            company_name="Parle",
            outcome="unlisted",
            status="held",
            paper_action=None,
        ),
    )

    assert [item.decision.id for item in list_decisions(db_path, outcome="unlisted")] == ["d3"]
    assert [item.decision.id for item in list_decisions(db_path, entity_name="TCS")] == ["d2"]
    assert [item.decision.id for item in list_decisions(db_path, unreviewed_only=True)] == ["d3", "d2"]


def test_list_decisions_supports_limit_and_offset(db_path):
    for i in range(3):
        save_decision(
            db_path,
            _make_decision(
                decision_id=f"d{i}",
                created_at=datetime(2026, 12, 2, 10, i, tzinfo=timezone.utc),
            ),
        )

    page = list_decisions(db_path, limit=1, offset=1)
    assert [item.decision.id for item in page] == ["d1"]


def test_list_decisions_rejects_negative_pagination(db_path):
    with pytest.raises(ValueError):
        list_decisions(db_path, limit=-1)
    with pytest.raises(ValueError):
        list_decisions(db_path, offset=-1)


# ---------- update_human_review ----------


def test_update_human_review_updates_columns_and_record_json(db_path):
    decision = _make_decision(status="held", outcome="ambiguous", paper_action=None)
    row_id = save_decision(db_path, decision)
    reviewed_at = datetime(2026, 12, 2, 12, 30, tzinfo=timezone.utc)

    updated = update_human_review(
        db_path,
        row_id,
        action="reject",
        note="Wrong subsidiary",
        reviewed_at=reviewed_at,
    )

    assert updated.human_review is not None
    assert updated.human_review.action == "reject"
    assert updated.human_review.note == "Wrong subsidiary"
    assert updated.human_review.at == reviewed_at

    reloaded = get_decision(db_path, row_id)
    assert reloaded == updated
    assert list_decisions(db_path, unreviewed_only=True) == []

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT human_review_status, human_review_note, human_reviewed_at "
            "FROM decisions WHERE id = ?",
            (row_id,),
        ).fetchone()
    assert row["human_review_status"] == "reject"
    assert row["human_review_note"] == "Wrong subsidiary"
    assert row["human_reviewed_at"] == "2026-12-02T12:30:00.000000Z"


def test_update_human_review_raises_for_missing_decision(db_path):
    with pytest.raises(KeyError):
        update_human_review(db_path, 999, action="approve")
