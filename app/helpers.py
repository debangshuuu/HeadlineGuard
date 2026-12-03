"""Testable helper functions backing the HeadlineGuard Streamlit app."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from headlineguard.agent.pipeline import process_headline
from headlineguard.config import Settings, get_settings
from headlineguard.models import Decision, Event, Headline
from headlineguard.storage.db import init_db
from headlineguard.storage.decisions import save_decision
from headlineguard.tools.feeds import fetch_feeds


def load_samples(samples_path: str | Path = "data/samples.json") -> list[dict[str, str]]:
    """Load curated sample headlines from JSON."""
    path = Path(samples_path)
    if not path.is_file():
        raise FileNotFoundError(f"Samples file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Samples file {path} must contain a JSON array")

    samples: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("title") or "").strip():
            continue
        samples.append(
            {
                "label": str(item.get("label") or item["title"]).strip(),
                "title": str(item["title"]).strip(),
                "summary": str(item.get("summary") or "").strip(),
                "source": str(item.get("source") or "sample").strip(),
                "link": str(item.get("link") or "").strip(),
            }
        )
    return samples


def format_event_line(event: Event) -> str:
    """Format a pipeline ``Event`` into a single readable status line."""
    data = event.data or {}
    if event.type == "extraction":
        mention = data.get("primary_company_mention") or "none"
        return f"Extracted entity: {mention} (topic: {data.get('topic', 'n/a')})"
    if event.type == "tool_call":
        return f"Tool `{data.get('tool', 'unknown')}`: {data.get('result_summary', 'done')}"
    if event.type == "verdict":
        verdict = data.get("verdict") or {}
        outcome = verdict.get("outcome", "unknown")
        company = verdict.get("company_name") or "n/a"
        ticker = verdict.get("ticker") or "-"
        return f"Verdict (rev {data.get('revision', 0)}): {outcome} -> {company} ({ticker})"
    if event.type == "review":
        review = data.get("review") or {}
        return f"Reviewer verdict: {review.get('verdict', 'unknown')}"
    if event.type == "vote":
        return f"Sentiment vote: {data.get('label') or 'no majority'}"
    if event.type == "decision":
        return f"Final status: {data.get('status', 'unknown')} ({data.get('reason_code', '')})"
    return f"{event.type}: {json.dumps(data, default=str)}"


def analyze_headline(
    headline: Headline,
    *,
    settings: Settings | None = None,
    on_event: Callable[[Event], None] | None = None,
    save: bool = True,
) -> tuple[Decision, int | None]:
    """Run the HeadlineGuard agent pipeline and optionally persist the Decision."""
    cfg = settings if settings is not None else get_settings()
    init_db(cfg.db_path)

    decision = process_headline(
        headline=headline,
        settings=cfg,
        on_event=on_event,
    )

    row_id: int | None = None
    if save:
        row_id = save_decision(cfg.db_path, decision)
    return decision, row_id


def ingest_rss_headlines(
    feeds_path: str | Path | None = None,
    *,
    limit_per_feed: int = 5,
    settings: Settings | None = None,
) -> list[Headline]:
    """Fetch headlines from configured RSS feeds."""
    cfg = settings if settings is not None else get_settings()
    return fetch_feeds(
        feeds_path or cfg.feeds_path,
        limit_per_feed=limit_per_feed,
    )
