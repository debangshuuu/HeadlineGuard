"""Tests for app/helpers.py, data/samples.json, and app/streamlit_app.py."""

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.helpers import (
    analyze_headline,
    format_event_line,
    ingest_rss_headlines,
    load_samples,
)
from headlineguard.config import Settings
from headlineguard.models import Decision, Event, Verdict, make_headline
from headlineguard.storage.decisions import get_decision

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_repo_samples_json():
    samples = load_samples(REPO_ROOT / "data" / "samples.json")
    assert len(samples) >= 5
    assert all(s["label"] and s["title"] for s in samples)


def test_load_samples_validates_missing_and_invalid_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_samples(bad)


def test_format_event_line_formats_known_and_custom_events():
    assert "Infosys" in format_event_line(
        Event(type="extraction", data={"primary_company_mention": "Infosys", "topic": "deal"})
    )
    assert "lookup_listing" in format_event_line(
        Event(type="tool_call", data={"tool": "lookup_listing", "result_summary": "1 match(es)"})
    )
    assert "INFY" in format_event_line(
        Event(
            type="verdict",
            data={
                "revision": 0,
                "verdict": {
                    "outcome": "resolved",
                    "company_name": "Infosys Limited",
                    "ticker": "INFY",
                },
            },
        )
    )
    assert "pass" in format_event_line(
        Event(type="review", data={"review": {"verdict": "pass"}})
    )
    assert "positive" in format_event_line(
        Event(type="vote", data={"label": "positive"})
    )
    assert "signal" in format_event_line(
        Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"})
    )
    assert "custom" in format_event_line(Event(type="custom", data={"k": 1}))


def test_analyze_headline_runs_pipeline_and_saves_decision(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "app.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    headline = make_headline("Infosys wins deal")
    fake_decision = Decision(
        id="dec-app-1",
        run_id="run-app-1",
        headline=headline,
        verdict=Verdict(
            outcome="resolved",
            company_name="Infosys Limited",
            ticker="INFY",
            exchange="NSE",
            link_verified=True,
            confidence=0.95,
            rationale="Verified.",
            evidence_urls=["https://example.com/infy"],
        ),
        status="signal",
        reason_code="SIGNAL_OK",
        reason_text="Verified signal.",
        paper_action="BUY",
        created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
    )

    def fake_process(headline, settings, on_event=None, **_kwargs):
        if on_event is not None:
            on_event(Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"}))
        return fake_decision

    monkeypatch.setattr("app.helpers.process_headline", fake_process)

    seen_events = []
    decision, row_id = analyze_headline(
        headline,
        settings=settings,
        on_event=seen_events.append,
        save=True,
    )

    assert decision == fake_decision
    assert isinstance(row_id, int)
    assert get_decision(settings.db_path, row_id) == fake_decision
    assert len(seen_events) == 1


def test_ingest_rss_headlines_delegates_to_fetch_feeds(tmp_path, monkeypatch):
    captured = {}

    def fake_fetch_feeds(feeds_path, *, limit_per_feed=10, **_kw):
        captured["feeds_path"] = feeds_path
        captured["limit_per_feed"] = limit_per_feed
        return [make_headline("Sample RSS headline")]

    monkeypatch.setattr("app.helpers.fetch_feeds", fake_fetch_feeds)
    settings = Settings(feeds_path="config/feeds.yaml", db_path=str(tmp_path / "d.db"))
    items = ingest_rss_headlines(limit_per_feed=3, settings=settings)

    assert len(items) == 1
    assert captured == {"feeds_path": "config/feeds.yaml", "limit_per_feed": 3}


def test_streamlit_app_imports_cleanly():
    spec = importlib.util.spec_from_file_location(
        "streamlit_app", REPO_ROOT / "app" / "streamlit_app.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def test_streamlit_ui_launches_and_completes_investigation(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    settings = Settings(
        db_path=str(tmp_path / "ui.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )

    def fake_process(headline, settings, on_event=None, **_kwargs):
        if on_event is not None:
            on_event(Event(type="extraction", data={"primary_company_mention": "Infosys", "topic": "deal"}))
            on_event(Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"}))
        return Decision(
            id="dec-ui-1",
            run_id="run-ui-1",
            headline=headline,
            verdict=Verdict(
                outcome="resolved",
                company_name="Infosys Limited",
                ticker="INFY",
                exchange="NSE",
                link_verified=True,
                confidence=0.94,
                rationale="Verified Infosys cloud contract.",
                evidence_urls=["https://example.com/infy"],
            ),
            status="signal",
            reason_code="SIGNAL_OK",
            reason_text="Verified signal.",
            paper_action="BUY",
            created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        )

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.helpers.process_headline", fake_process)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run()
    assert not at.exception
    assert any("Academic Simulation Notice" in el.value for el in at.info)

    at.text_input(key="input_title").input("Infosys wins cloud deal")
    submit_btn = next(b for b in at.button if b.label == "Run HeadlineGuard")
    submit_btn.click().run()

    assert not at.exception
    assert any("SIMULATED PAPER-TRADE SIGNAL (BUY)" in el.value for el in at.success)
    assert any(m.value == "NSE:INFY" for m in at.metric)


def test_streamlit_ui_sanitizes_investigation_errors(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    settings = Settings(
        db_path=str(tmp_path / "ui_err.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("Upstream 401 sk-secret-provider-key-xyz")

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.helpers.process_headline", boom)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run()
    at.text_input(key="input_title").input("Infosys wins cloud deal")
    submit_btn = next(b for b in at.button if b.label == "Run HeadlineGuard")
    submit_btn.click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "internal error" in at.error[0].value
    assert "sk-secret-provider-key-xyz" not in at.error[0].value
