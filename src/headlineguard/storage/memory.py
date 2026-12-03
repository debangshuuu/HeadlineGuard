"""Entity memory persistence and freshness checks backed by SQLite."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from headlineguard.models import EntityFact
from headlineguard.storage.db import get_connection
from headlineguard.tools.listings import normalize_company_name


def _ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    """Format a datetime as a UTC ISO-8601 string with microseconds."""
    return _ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(raw: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into a UTC datetime."""
    return _ensure_utc(datetime.fromisoformat(raw.replace("Z", "+00:00")))


def _serialize_evidence_urls(urls: list[str]) -> str | None:
    """Encode evidence URLs for storage in the evidence_url text column."""
    return json.dumps(urls) if urls else None


def _deserialize_evidence_urls(raw: str | None) -> list[str]:
    """Decode stored evidence_url text (JSON list or legacy single URL)."""
    if not raw:
        return []
    stripped = raw.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        return [str(item) for item in parsed]
    return [stripped]


def is_fact_fresh(
    verified_at: datetime,
    *,
    ttl_days: int = 30,
    now: datetime | None = None,
) -> bool:
    """Return True if ``verified_at`` is between 0 and ``ttl_days`` before ``now``."""
    if ttl_days < 0:
        raise ValueError("ttl_days must be non-negative")
    reference = _ensure_utc(now or datetime.now(timezone.utc))
    verified = _ensure_utc(verified_at)
    age = reference - verified
    return timedelta(0) <= age <= timedelta(days=ttl_days)


def save_entity_fact(
    db_path: str | Path,
    entity_name: str,
    fact: EntityFact,
    *,
    source_decision_id: int | None = None,
) -> int:
    """Persist a verified ``EntityFact`` for ``entity_name`` and return row id."""
    cleaned_name = entity_name.strip()
    normalized = normalize_company_name(cleaned_name)
    if not cleaned_name or not normalized:
        raise ValueError("entity_name must not be blank")
    if fact.listed and (not fact.ticker or not fact.exchange):
        raise ValueError("Listed EntityFact must include both ticker and exchange")

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO entity_facts (
                entity_name,
                normalized_name,
                company_name,
                ticker,
                exchange,
                relationship,
                evidence_url,
                verified_at,
                source_decision_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned_name,
                normalized,
                fact.company_name,
                fact.ticker if fact.listed else None,
                fact.exchange if fact.listed else None,
                fact.business_summary,
                _serialize_evidence_urls(fact.evidence_urls),
                _format_utc(fact.verified_at),
                source_decision_id,
            ),
        )
        return int(cur.lastrowid)


def lookup_entity_facts(
    db_path: str | Path,
    name: str,
    *,
    ttl_days: int = 30,
    include_stale: bool = False,
    now: datetime | None = None,
) -> list[EntityFact]:
    """Look up cached ``EntityFact`` records for ``name`` newest-first."""
    if ttl_days < 0:
        raise ValueError("ttl_days must be non-negative")

    normalized = normalize_company_name(name)
    if not normalized:
        return []

    sort_key = (
        "CASE WHEN length(verified_at) = 20 "
        "THEN substr(verified_at, 1, 19) || '.000000Z' "
        "ELSE verified_at END"
    )

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT company_name, ticker, exchange, relationship,
                   evidence_url, verified_at
              FROM entity_facts
             WHERE normalized_name = ?
             ORDER BY {sort_key} DESC, id DESC
            """,
            (normalized,),
        ).fetchall()
        if not rows:
            rows = conn.execute(
                f"""
                SELECT company_name, ticker, exchange, relationship,
                       evidence_url, verified_at
                  FROM entity_facts
                 WHERE normalized_name LIKE ?
                 ORDER BY {sort_key} DESC, id DESC
                """,
                (f"{normalized} %",),
            ).fetchall()

    facts: list[EntityFact] = []
    for row in rows:
        verified_at = _parse_utc(row["verified_at"])
        if not include_stale and not is_fact_fresh(
            verified_at, ttl_days=ttl_days, now=now
        ):
            continue

        ticker = row["ticker"]
        exchange = row["exchange"]
        facts.append(
            EntityFact(
                company_name=row["company_name"],
                listed=bool(ticker and exchange),
                ticker=ticker,
                exchange=exchange,
                business_summary=row["relationship"] or "",
                evidence_urls=_deserialize_evidence_urls(row["evidence_url"]),
                verified_at=verified_at,
            )
        )

    return facts
