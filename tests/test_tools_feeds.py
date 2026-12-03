"""Tests for headlineguard.tools.feeds and config/feeds.yaml."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from headlineguard.tools.feeds import (
    FeedSource,
    fetch_feed,
    fetch_feeds,
    load_feeds_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_RESOLVER = lambda _host: ["93.184.216.34"]  # noqa: E731

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Market News</title>
    <item>
      <title>Infosys wins $500M deal</title>
      <link>https://example.com/news/1</link>
      <description>&lt;p&gt;Infosys signed a &lt;b&gt;five-year&lt;/b&gt; IT contract.&lt;/p&gt;</description>
      <pubDate>Wed, 02 Dec 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Infosys wins $500M deal</title>
      <link>https://example.com/news/1</link>
      <description>Duplicate item should be skipped.</description>
    </item>
    <item>
      <title>Maruti Suzuki monthly sales rise</title>
      <link>https://example.com/news/2</link>
      <description>Domestic sales grew 8% YoY.</description>
    </item>
  </channel>
</rss>
"""


class _FakeResponse:
    def __init__(self, text="", status_code=200, headers=None, error=None):
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error


def test_load_repo_feeds_config():
    sources = load_feeds_config(REPO_ROOT / "config" / "feeds.yaml")
    assert len(sources) >= 3
    assert all(isinstance(s, FeedSource) and s.url.startswith("https://") for s in sources)


def test_load_feeds_config_validates_missing_and_malformed(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_feeds_config(tmp_path / "missing.yaml")

    bad = tmp_path / "bad.yaml"
    bad.write_text("not_feeds: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="feeds"):
        load_feeds_config(bad)


def test_fetch_feed_parses_cleans_deduplicates_and_limits():
    headlines = fetch_feed(
        "https://example.com/rss.xml",
        source="Example News",
        limit=5,
        http_get=lambda _url, **_kw: _FakeResponse(text=SAMPLE_RSS),
        host_resolver=PUBLIC_RESOLVER,
    )

    assert len(headlines) == 2
    first = headlines[0]
    assert first.title == "Infosys wins $500M deal"
    assert first.summary == "Infosys signed a five-year IT contract."
    assert first.link == "https://example.com/news/1"
    assert first.source == "Example News"
    assert first.published == datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)

    limited = fetch_feed(
        "https://example.com/rss.xml",
        limit=1,
        http_get=lambda _url, **_kw: _FakeResponse(text=SAMPLE_RSS),
        host_resolver=PUBLIC_RESOLVER,
    )
    assert len(limited) == 1


def test_fetch_feed_blocks_private_destination_before_http():
    called = False

    def fake_get(_url, **_kw):
        nonlocal called
        called = True
        return _FakeResponse(text=SAMPLE_RSS)

    with pytest.raises(ValueError, match="Blocked non-public destination"):
        fetch_feed("http://127.0.0.1/rss.xml", http_get=fake_get)
    assert called is False


def test_fetch_feeds_skips_disabled_handles_errors_and_deduplicates(tmp_path):
    cfg = tmp_path / "feeds.yaml"
    cfg.write_text(
        """
feeds:
  - name: Disabled Feed
    url: https://disabled.example.com/rss.xml
    enabled: false
  - name: Broken Feed
    url: https://broken.example.com/rss.xml
    enabled: true
  - name: Working Feed 1
    url: https://good1.example.com/rss.xml
    enabled: true
  - name: Working Feed 2
    url: https://good2.example.com/rss.xml
    enabled: true
""",
        encoding="utf-8",
    )

    def fake_get(url, **_kw):
        if "broken" in url:
            raise RuntimeError("connection error")
        return _FakeResponse(text=SAMPLE_RSS)

    items = fetch_feeds(
        cfg,
        limit_per_feed=10,
        http_get=fake_get,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert [item.title for item in items] == [
        "Infosys wins $500M deal",
        "Maruti Suzuki monthly sales rise",
    ]
    assert items[0].source == "Working Feed 1"


def test_fetch_feed_resolves_relative_entry_links_after_redirect():
    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Markets</title>
  <entry>
    <title>Reliance expands retail</title>
    <link href="/markets/story"/>
    <summary>Retail expansion update.</summary>
  </entry>
</feed>
"""

    def fake_get(url, **_kw):
        if url == "https://example.com/old-feed.xml":
            return _FakeResponse(
                status_code=301,
                headers={"Location": "https://news.example.com/feed.xml"},
            )
        return _FakeResponse(text=atom_xml)

    headlines = fetch_feed(
        "https://example.com/old-feed.xml",
        http_get=fake_get,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert len(headlines) == 1
    assert headlines[0].link == "https://news.example.com/markets/story"
