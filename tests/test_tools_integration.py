"""Tests for tool integration, MemoryStore, ToolCache, and registry.ToolBox."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from headlineguard.agent import pipeline
from headlineguard.agent.pipeline import _create_memory, _create_toolbox
from headlineguard.config import Settings
from headlineguard.llm import LLMResponse, ToolCall
from headlineguard.models import (
    ArticleResult,
    EntityFact,
    SearchResult,
    make_headline,
)
from headlineguard.tools.cache import ToolCache
from headlineguard.tools.listings import ListingIndex
from headlineguard.tools.memory import MemoryStore
from headlineguard.tools.registry import ToolBox
from tests.fakes import FakeLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(tmp_path, *, tool_mode="live"):
    return Settings(
        db_path=str(tmp_path / "hg.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "tool_cache"),
        tool_mode=tool_mode,
    )


def test_listing_index_direct_init_and_policy_helpers():
    index = ListingIndex(REPO_ROOT / "data" / "listings.csv")
    assert index.exists("infy") is True
    assert index.exists("NOT_A_TICKER") is False

    infy = index.get("INFY")
    assert infy is not None
    assert infy.symbol == "INFY"
    assert infy.exchange == "NSE"

    assert index.name_matches("INFY", "Infosys Limited") is True
    assert index.name_matches("INFY", "Infosys") is True
    assert index.name_matches("INFY", "Reliance Industries") is False


def test_memory_store_remember_and_lookup(tmp_path):
    store = MemoryStore(tmp_path / "mem.db", ttl_days=30)
    fact = EntityFact(
        company_name="Infosys Limited",
        listed=True,
        ticker="INFY",
        exchange="NSE",
        business_summary="Global IT services and consulting.",
        evidence_urls=["https://example.com/infy"],
        verified_at=datetime.now(timezone.utc),
    )
    store.remember(fact)

    loaded = store.lookup("Infosys")
    assert len(loaded) == 1
    assert loaded[0].ticker == "INFY"


def test_tool_cache_round_trip_and_corrupt_file(tmp_path):
    cache = ToolCache(tmp_path / "cache")
    args_a = {"query": "Infosys", "region": "in-en"}
    args_b = {"region": "in-en", "query": "Infosys"}
    assert cache.get("search_web", args_a) is None

    path = cache.set("search_web", args_a, {"results": [{"title": "A"}]})
    assert cache.get("search_web", args_b) == {"results": [{"title": "A"}]}

    path.write_text("{broken json", encoding="utf-8")
    assert cache.get("search_web", args_a) is None


def test_registry_toolbox_cached_and_offline_modes(tmp_path):
    search_calls = 0
    fetch_calls = 0

    def fake_search(query, *, region="in-en"):
        nonlocal search_calls
        search_calls += 1
        return [
            SearchResult(
                title=f"Result for {query}",
                url="https://example.com/story",
                snippet=f"Region {region}",
            )
        ]

    def fake_fetch(url):
        nonlocal fetch_calls
        fetch_calls += 1
        if "fail" in url:
            return ArticleResult(url=url, ok=False, error="404")
        return ArticleResult(
            url=url, ok=True, title="Story", text="Article body text."
        )

    cached_settings = _make_settings(tmp_path, tool_mode="cached")
    listings = ListingIndex(cached_settings.listings_path)
    memory = MemoryStore(cached_settings.db_path)
    box = ToolBox(
        cached_settings,
        listings,
        memory,
        search_fn=fake_search,
        fetch_fn=fake_fetch,
    )
    box.begin_run(make_headline("Infosys wins deal"))

    # First search populates cache; second hits cache without calling fake_search.
    p1, r1 = box.call("search_web", {"query": "Infosys"}, step=1)
    p2, r2 = box.call("search_web", {"query": "Infosys"}, step=2)
    assert search_calls == 1
    assert r1.ok is True and r1.cache_hit is False
    assert r2.ok is True and r2.cache_hit is True
    assert p1 == p2

    # Failed fetch is not cached.
    fp1, fr1 = box.call("fetch_article", {"url": "https://example.com/fail"}, step=3)
    assert fr1.ok is False and fp1["ok"] is False
    assert fetch_calls == 1

    # Offline mode serves cached search_web hit and rejects uncached fetch_article.
    offline_box = ToolBox(
        _make_settings(tmp_path, tool_mode="offline"),
        listings,
        memory,
        search_fn=fake_search,
        fetch_fn=fake_fetch,
    )
    _, or1 = offline_box.call("search_web", {"query": "Infosys"}, step=1)
    assert or1.ok is True and or1.cache_hit is True
    assert search_calls == 1

    miss_payload, miss_rec = offline_box.call(
        "fetch_article", {"url": "https://example.com/uncached"}, step=2
    )
    assert miss_rec.ok is False
    assert "Offline cache miss" in miss_payload["error"]
    assert fetch_calls == 1


def test_pipeline_factories_wire_memory_and_toolbox(tmp_path):
    settings = _make_settings(tmp_path, tool_mode="offline")
    memory = _create_memory(settings)
    toolbox = _create_toolbox(settings, memory)

    assert len(toolbox.schemas()) == 4
    assert toolbox.listings.exists("MARUTI") is True

    payload, record = toolbox.call(
        "lookup_listing", {"query": "Maruti Suzuki"}, step=1
    )
    assert record.ok is True
    assert payload["matches"][0]["symbol"] == "MARUTI"

    memory.remember(
        EntityFact(
            company_name="Maruti Suzuki India Limited",
            listed=True,
            ticker="MARUTI",
            exchange="NSE",
            business_summary="Manufactures passenger vehicles.",
            evidence_urls=["https://example.com/maruti"],
            verified_at=datetime.now(timezone.utc),
        )
    )
    mem_payload, mem_record = toolbox.call(
        "memory_lookup", {"name": "Maruti Suzuki"}, step=2
    )
    assert mem_record.ok is True
    assert mem_payload["facts"][0]["ticker"] == "MARUTI"


def test_registry_toolbox_ignores_cache_write_errors(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, tool_mode="cached")
    listings = ListingIndex(settings.listings_path)
    memory = MemoryStore(settings.db_path)
    box = ToolBox(
        settings,
        listings,
        memory,
        search_fn=lambda query, *, region="in-en": [
            SearchResult(
                title="Infosys IT services",
                url="https://example.com/infy",
                snippet="Infosys Limited news.",
            )
        ],
        fetch_fn=lambda url: ArticleResult(
            url=url, ok=True, title="Infosys", text="Body text"
        ),
    )

    def fail_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(box.cache, "set", fail_write)

    search_payload, search_rec = box.call("search_web", {"query": "Infosys"}, step=1)
    assert search_rec.ok is True
    assert search_payload["results"][0]["url"] == "https://example.com/infy"

    fetch_payload, fetch_rec = box.call(
        "fetch_article", {"url": "https://example.com/infy"}, step=2
    )
    assert fetch_rec.ok is True
    assert fetch_payload["title"] == "Infosys"


def test_listing_index_validates_same_record_for_multi_exchange_symbol(tmp_path):
    csv_path = tmp_path / "multi.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "company_name", "exchange", "isin"])
        writer.writerow(["ACME", "Acme Alpha NSE Limited", "NSE", ""])
        writer.writerow(["ACME", "Acme Beta BSE Limited", "BSE", ""])

    index = ListingIndex(csv_path)
    primary = index.get("ACME")
    assert primary is not None
    assert primary.exchange == "NSE"
    assert index.name_matches("ACME", "Acme Alpha NSE Limited") is True
    assert index.name_matches("ACME", "Acme Beta BSE Limited") is False
    assert index.name_matches("ACME", "Acme Beta BSE Limited", exchange="BSE") is True


def test_process_headline_end_to_end_with_production_toolbox(tmp_path, monkeypatch):
    settings = Settings(
        openrouter_api_key="test-key",
        agent_model="agent-model",
        reviewer_model="reviewer-model",
        voter_models=["voter-1", "voter-2", "voter-3"],
        db_path=str(tmp_path / "hg.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "tool_cache"),
        tool_mode="cached",
    )
    listings = ListingIndex(settings.listings_path)
    memory = MemoryStore(settings.db_path, ttl_days=settings.memory_ttl_days)
    toolbox = ToolBox(
        settings,
        listings,
        memory,
        search_fn=lambda query, *, region="in-en": [
            SearchResult(
                title="Infosys wins cloud deal",
                url="https://example.com/infy-deal",
                snippet="Infosys Limited provides enterprise IT services.",
            )
        ],
        fetch_fn=lambda url: ArticleResult(
            url=url,
            ok=True,
            title="Infosys deal",
            text="Infosys Limited signed a multi-year cloud contract.",
        ),
    )

    fake_llm = FakeLLMClient(
        [
            # 1. Extraction
            LLMResponse(
                content=json.dumps(
                    {
                        "primary_company_mention": "Infosys",
                        "mention_kind": "company",
                        "other_mentions": [],
                        "topic": "cloud contract win",
                        "sentiment_hint": "positive",
                        "extraction_confidence": 0.95,
                    }
                )
            ),
            # 2. Resolver: lookup_listing
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="lookup_listing",
                        arguments={"query": "Infosys"},
                    )
                ]
            ),
            # 3. Resolver: search_web
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tc-2",
                        name="search_web",
                        arguments={"query": "Infosys Limited IT services"},
                    )
                ]
            ),
            # 4. Resolver: submit_verdict
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tc-3",
                        name="submit_verdict",
                        arguments={
                            "outcome": "resolved",
                            "company_name": "Infosys Limited",
                            "ticker": "INFY",
                            "exchange": "NSE",
                            "link_verified": True,
                            "confidence": 0.92,
                            "rationale": "Infosys Limited (NSE: INFY) provides IT services matching the cloud contract headline.",
                            "evidence_urls": ["https://example.com/infy-deal"],
                        },
                    )
                ]
            ),
            # 5. Independent reviewer
            LLMResponse(
                content=json.dumps(
                    {"verdict": "pass", "issues": [], "fix": ""}
                )
            ),
            # 6-8. Three-model sentiment vote
            LLMResponse(content=json.dumps({"label": "positive"})),
            LLMResponse(content=json.dumps({"label": "positive"})),
            LLMResponse(content=json.dumps({"label": "positive"})),
        ]
    )
    monkeypatch.setattr(pipeline, "LLMClient", lambda **_kw: fake_llm)

    headline = make_headline(
        "Infosys wins major cloud transformation contract",
        summary="Infosys Limited signed a multi-year enterprise cloud deal.",
    )
    decision = pipeline.process_headline(
        headline=headline,
        settings=settings,
        toolbox=toolbox,
        memory=memory,
    )

    assert decision.status == "signal"
    assert decision.paper_action == "BUY"
    assert decision.verdict is not None
    assert decision.verdict.ticker == "INFY"
    assert decision.verdict.exchange == "NSE"
    assert [tc.tool for tc in decision.tool_calls] == [
        "lookup_listing",
        "search_web",
    ]
    remembered = memory.lookup("Infosys Limited")
    assert len(remembered) == 1
    assert remembered[0].ticker == "INFY"
