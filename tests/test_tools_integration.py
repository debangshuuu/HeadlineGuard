"""Tests for tool integration, MemoryStore, ToolCache, and registry.ToolBox."""

from datetime import datetime, timezone
from pathlib import Path

from headlineguard.agent.pipeline import _create_memory, _create_toolbox
from headlineguard.config import Settings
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
