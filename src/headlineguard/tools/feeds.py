"""RSS and Atom news feed ingestion for HeadlineGuard."""

from __future__ import annotations

import html as html_lib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import feedparser
import yaml

from headlineguard.models import Headline, make_headline
from headlineguard.tools.article import (
    HostResolver,
    HttpGet,
    _default_http_get,
    _pin_host_ips,
    _read_limited_html,
    _resolve_and_validate_public_url,
)

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5
_DEFAULT_MAX_BYTES = 2_000_000
_DEFAULT_HEADERS = {"User-Agent": "HeadlineGuard/0.1"}


@dataclass(frozen=True)
class FeedSource:
    """A configured RSS/Atom feed source."""

    name: str
    url: str
    enabled: bool = True


def _clean_html_text(raw: str | None) -> str | None:
    if not raw:
        return None
    stripped = _TAG_RE.sub(" ", html_lib.unescape(raw))
    collapsed = " ".join(stripped.split())
    return collapsed or None


def _parse_published(entry: Any) -> datetime | None:
    parsed = getattr(entry, "published_parsed", None) or getattr(
        entry, "updated_parsed", None
    )
    if parsed is None:
        return None
    try:
        return datetime(*parsed[:6], tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def load_feeds_config(feeds_path: str | Path = "config/feeds.yaml") -> list[FeedSource]:
    """Load and validate configured RSS feeds from YAML."""
    path = Path(feeds_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feeds config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, dict) or not isinstance(data.get("feeds"), list):
        raise ValueError(f"Feeds config {path} must contain a 'feeds' list")

    sources: list[FeedSource] = []
    for item in data["feeds"]:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid feed entry in {path}: expected mapping")
        name = str(item.get("name") or "").strip()
        url = str(item.get("url") or "").strip()
        enabled = bool(item.get("enabled", True))
        if not name or not url:
            raise ValueError(f"Feed entry in {path} must define 'name' and 'url'")
        sources.append(FeedSource(name=name, url=url, enabled=enabled))

    return sources


def _fetch_feed_xml(
    url: str,
    *,
    timeout_s: float,
    max_bytes: int,
    http_get: HttpGet | None,
    host_resolver: HostResolver | None,
) -> tuple[str, str]:
    """Fetch RSS/Atom XML from a vetted public URL and return ``(xml, final_url)``."""
    cleaned_url = url.strip()
    getter = http_get if http_get is not None else _default_http_get
    current_url = cleaned_url
    response: Any = None

    for _ in range(_MAX_REDIRECTS + 1):
        error, hostname, vetted_ips = _resolve_and_validate_public_url(
            current_url,
            resolver=host_resolver,
            timeout_s=timeout_s,
        )
        if error is not None or hostname is None:
            raise ValueError(error or "Invalid HTTP/HTTPS URL")

        with _pin_host_ips(hostname, vetted_ips):
            response = getter(
                current_url,
                timeout=timeout_s,
                headers=_DEFAULT_HEADERS,
                allow_redirects=False,
                stream=True,
            )

        status_code = getattr(response, "status_code", 200)
        headers = getattr(response, "headers", {}) or {}
        location = headers.get("Location") or headers.get("location")
        if status_code in _REDIRECT_STATUSES and location:
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                close_fn()
            current_url = urljoin(current_url, str(location).strip())
            continue
        break
    else:
        raise ValueError("Too many redirects")

    try:
        response.raise_for_status()
        return _read_limited_html(response, max_bytes), current_url
    finally:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            close_fn()


def fetch_feed(
    url: str,
    *,
    source: str = "rss",
    limit: int = 20,
    timeout_s: float = 10.0,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    http_get: HttpGet | None = None,
    host_resolver: HostResolver | None = None,
) -> list[Headline]:
    """Fetch and parse an RSS/Atom feed URL into deduplicated ``Headline`` items."""
    if limit <= 0:
        return []

    xml_text, final_url = _fetch_feed_xml(
        url,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        http_get=http_get,
        host_resolver=host_resolver,
    )
    if not xml_text.strip():
        return []

    parsed = feedparser.parse(xml_text)
    headlines: list[Headline] = []
    seen_ids: set[str] = set()

    for entry in getattr(parsed, "entries", []) or []:
        title = " ".join(
            html_lib.unescape(str(entry.get("title") or "")).split()
        )
        if not title:
            continue

        raw_link = str(entry.get("link") or "").strip()
        link = urljoin(final_url, raw_link) if raw_link else None
        summary = _clean_html_text(entry.get("summary") or entry.get("description"))
        published = _parse_published(entry)

        headline = make_headline(
            title=title,
            summary=summary,
            link=link,
            source=source,
            published=published,
        )
        if headline.id in seen_ids:
            continue
        seen_ids.add(headline.id)
        headlines.append(headline)
        if len(headlines) >= limit:
            break

    return headlines


def fetch_feeds(
    feeds_path: str | Path = "config/feeds.yaml",
    *,
    limit_per_feed: int = 10,
    timeout_s: float = 10.0,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    http_get: HttpGet | None = None,
    host_resolver: HostResolver | None = None,
) -> list[Headline]:
    """Fetch all enabled feeds in ``feeds_path``, deduplicating across sources."""
    sources = load_feeds_config(feeds_path)
    headlines: list[Headline] = []
    seen_ids: set[str] = set()

    for feed in sources:
        if not feed.enabled:
            continue
        try:
            items = fetch_feed(
                feed.url,
                source=feed.name,
                limit=limit_per_feed,
                timeout_s=timeout_s,
                max_bytes=max_bytes,
                http_get=http_get,
                host_resolver=host_resolver,
            )
        except Exception as exc:
            logger.warning("Failed to fetch feed %s (%s): %s", feed.name, feed.url, exc)
            continue

        for item in items:
            if item.id in seen_ids:
                continue
            seen_ids.add(item.id)
            headlines.append(item)

    return headlines
