"""Article retrieval and text extraction using requests and trafilatura."""

from __future__ import annotations

import html as html_lib
import ipaddress
import re
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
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
_DEFAULT_MAX_BYTES = 1_000_000
_CHUNK_SIZE = 65_536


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


def _default_host_resolver(hostname: str, *, timeout_s: float = 10.0) -> list[str]:
    """Resolve ``hostname`` to IP strings within ``timeout_s`` seconds."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(socket.getaddrinfo, hostname, None, 0, socket.SOCK_STREAM)
    try:
        infos = future.result(timeout=timeout_s)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"DNS resolution timed out after {timeout_s}s") from exc
    finally:
        # Do not wait for a stuck getaddrinfo() call to finish on shutdown.
        executor.shutdown(wait=False, cancel_futures=True)
    return [str(info[4][0]) for info in infos if info[4]]


def _validate_public_url(
    url: str,
    *,
    resolver: HostResolver | None = None,
    timeout_s: float = 10.0,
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
        try:
            ips = (
                resolver(hostname)
                if resolver is not None
                else _default_host_resolver(hostname, timeout_s=timeout_s)
            )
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


def _read_limited_html(response: Any, max_bytes: int) -> str:
    """Read and decode ``response`` up to ``max_bytes``, raising ValueError if larger."""
    headers = getattr(response, "headers", {}) or {}
    content_length = headers.get("Content-Length") or headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise ValueError(f"Response body exceeds {max_bytes} bytes")
        except ValueError as exc:
            if "exceeds" in str(exc):
                raise

    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        chunks: list[bytes] = []
        total = 0
        for chunk in iter_content(chunk_size=_CHUNK_SIZE):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Response body exceeds {max_bytes} bytes")
            chunks.append(chunk)
        encoding = getattr(response, "encoding", None) or "utf-8"
        return b"".join(chunks).decode(encoding, errors="replace")

    raw_text = getattr(response, "text", "") or ""
    if len(raw_text.encode("utf-8")) > max_bytes:
        raise ValueError(f"Response body exceeds {max_bytes} bytes")
    return raw_text


def fetch_article(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_chars: int = 8000,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    http_get: HttpGet | None = None,
    host_resolver: HostResolver | None = None,
) -> ArticleResult:
    """Fetch ``url`` from a public destination and extract its title and text."""
    cleaned_url = url.strip()
    getter = http_get if http_get is not None else requests.get

    current_url = cleaned_url
    response: Any = None
    for _ in range(_MAX_REDIRECTS + 1):
        error = _validate_public_url(
            current_url,
            resolver=host_resolver,
            timeout_s=timeout_s,
        )
        if error is not None:
            return ArticleResult(url=cleaned_url, ok=False, error=error)

        try:
            response = getter(
                current_url,
                timeout=timeout_s,
                headers=_DEFAULT_HEADERS,
                allow_redirects=False,
                stream=True,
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
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                close_fn()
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
        raw_html = _read_limited_html(response, max_bytes)
    except Exception as exc:
        return ArticleResult(
            url=cleaned_url,
            ok=False,
            error=str(exc) or type(exc).__name__,
        )
    finally:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            close_fn()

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
