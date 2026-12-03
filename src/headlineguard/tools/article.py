"""Article retrieval and text extraction using requests and trafilatura."""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import requests
import trafilatura

from headlineguard.models import ArticleResult

HttpGet = Callable[..., Any]

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_DEFAULT_HEADERS = {"User-Agent": "HeadlineGuard/0.1"}


def _extract_html_title(raw_html: str) -> str:
    match = _TITLE_RE.search(raw_html)
    if not match:
        return ""
    return " ".join(html_lib.unescape(match.group(1)).split())


def fetch_article(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_chars: int = 8000,
    http_get: HttpGet | None = None,
) -> ArticleResult:
    """Fetch ``url`` and extract its title and main article text."""
    cleaned_url = url.strip()
    parsed = urlparse(cleaned_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            error="Invalid HTTP/HTTPS URL",
        )

    getter = http_get if http_get is not None else requests.get
    try:
        response = getter(
            cleaned_url,
            timeout=timeout_s,
            headers=_DEFAULT_HEADERS,
        )
        response.raise_for_status()
        raw_html = response.text or ""
    except Exception as exc:
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            error=str(exc) or type(exc).__name__,
        )

    if not raw_html.strip():
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            error="Empty response body",
        )

    doc = trafilatura.bare_extraction(raw_html, url=cleaned_url)
    title = ""
    text = ""
    if doc is not None:
        title = (getattr(doc, "title", None) or "").strip()
        text = (getattr(doc, "text", None) or "").strip()

    if not title:
        title = _extract_html_title(raw_html)

    if not text:
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            title=title,
            error="No article text extracted",
        )

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip()

    return ArticleResult(
        url=cleaned_url,
        ok=True,
        title=title,
        text=text,
    )
