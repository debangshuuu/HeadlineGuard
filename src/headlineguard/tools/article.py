"""Article retrieval and text extraction using requests and trafilatura."""

from __future__ import annotations

import html as html_lib
import ipaddress
import re
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
import trafilatura

from headlineguard.models import ArticleResult

HttpGet = Callable[..., Any]
HostResolver = Callable[[str], list[str]]

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_DEFAULT_HEADERS = {"User-Agent": "HeadlineGuard/0.1"}
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5


def _extract_html_title(raw_html: str) -> str:
    match = _TITLE_RE.search(raw_html)
    if not match:
        return ""
    return " ".join(html_lib.unescape(match.group(1)).split())


def _is_public_ip(raw_ip: str) -> bool:
    """Return True only if ``raw_ip`` is a globally routable public IP address."""
    try:
        ip = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _default_host_resolver(hostname: str) -> list[str]:
    """Resolve ``hostname`` to a list of IP address strings."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos if info[4]]


def _validate_public_url(
    url: str,
    *,
    resolver: HostResolver | None = None,
) -> str | None:
    """Validate that ``url`` is HTTP/HTTPS and resolves only to public IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Invalid HTTP/HTTPS URL"

    hostname = parsed.hostname
    if not hostname:
        return "Invalid HTTP/HTTPS URL"

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        resolve = resolver if resolver is not None else _default_host_resolver
        try:
            ips = resolve(hostname)
        except OSError as exc:
            return f"Could not resolve host '{hostname}': {exc}"
        if not ips:
            return f"Could not resolve host '{hostname}'"
    else:
        ips = [hostname]

    for ip in ips:
        if not _is_public_ip(ip):
            return f"Blocked non-public destination: {hostname}"

    return None


def fetch_article(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_chars: int = 8000,
    http_get: HttpGet | None = None,
    host_resolver: HostResolver | None = None,
) -> ArticleResult:
    """Fetch ``url`` from a public destination and extract its title and text."""
    cleaned_url = url.strip()
    getter = http_get if http_get is not None else requests.get

    current_url = cleaned_url
    response: Any = None
    for _ in range(_MAX_REDIRECTS + 1):
        error = _validate_public_url(current_url, resolver=host_resolver)
        if error is not None:
            return ArticleResult(url=cleaned_url, ok=False, error=error)

        try:
            response = getter(
                current_url,
                timeout=timeout_s,
                headers=_DEFAULT_HEADERS,
                allow_redirects=False,
            )
        except Exception as exc:
            return ArticleResult(
                url=cleaned_url,
                ok=False,
                error=str(exc) or type(exc).__name__,
            )

        status_code = getattr(response, "status_code", 200)
        headers = getattr(response, "headers", {}) or {}
        location = headers.get("Location") or headers.get("location")
        if status_code in _REDIRECT_STATUSES and location:
            current_url = urljoin(current_url, str(location).strip())
            continue
        break
    else:
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            error="Too many redirects",
        )

    try:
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

    doc = trafilatura.bare_extraction(raw_html, url=current_url)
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
