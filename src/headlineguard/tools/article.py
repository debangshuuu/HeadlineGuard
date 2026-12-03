"""Article retrieval and text extraction using requests and trafilatura."""

from __future__ import annotations

import html as html_lib
import ipaddress
import re
import socket
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
import trafilatura
import urllib3.util.connection as urllib3_conn

from headlineguard.models import ArticleResult

HttpGet = Callable[..., Any]
HostResolver = Callable[[str], list[str]]

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_DEFAULT_HEADERS = {"User-Agent": "HeadlineGuard/0.1"}
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5
_DEFAULT_MAX_BYTES = 1_000_000
_CHUNK_SIZE = 65_536

_DNS_MAX_WORKERS = 4
_DNS_EXECUTOR = ThreadPoolExecutor(
    max_workers=_DNS_MAX_WORKERS,
    thread_name_prefix="hg-dns",
)
_DNS_SEMAPHORE = threading.BoundedSemaphore(_DNS_MAX_WORKERS)

_PINNED_HOSTS = threading.local()
_ORIG_CREATE_CONNECTION = urllib3_conn.create_connection
_PATCH_LOCK = threading.Lock()
_PATCH_INSTALLED = False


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


def _run_getaddrinfo_and_release(hostname: str) -> list[str]:
    """Run ``socket.getaddrinfo`` and release the semaphore slot when it finishes."""
    try:
        infos = socket.getaddrinfo(hostname, None, 0, socket.SOCK_STREAM)
        return [str(info[4][0]) for info in infos if info[4]]
    finally:
        _DNS_SEMAPHORE.release()


def _default_host_resolver(hostname: str, *, timeout_s: float = 10.0) -> list[str]:
    """Resolve ``hostname`` to IP strings using a bounded worker pool and deadline."""
    if not _DNS_SEMAPHORE.acquire(timeout=timeout_s):
        raise TimeoutError("DNS resolver busy: too many stalled lookups")

    try:
        future = _DNS_EXECUTOR.submit(_run_getaddrinfo_and_release, hostname)
    except Exception:
        _DNS_SEMAPHORE.release()
        raise

    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeoutError as exc:
        raise TimeoutError(f"DNS resolution timed out after {timeout_s}s") from exc


def _canonical_hostname(hostname: str) -> str:
    """Return the canonical lowercase ASCII (IDNA/Punycode) hostname."""
    cleaned = hostname.strip().rstrip(".")
    if not cleaned:
        return ""
    try:
        return cleaned.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return cleaned.lower()


def _resolve_and_validate_public_url(
    url: str,
    *,
    resolver: HostResolver | None = None,
    timeout_s: float = 10.0,
) -> tuple[str | None, str | None, list[str]]:
    """Validate ``url`` is HTTP/HTTPS and return ``(error, hostname, vetted_ips)``."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Invalid HTTP/HTTPS URL", None, []

    raw_hostname = parsed.hostname
    if not raw_hostname:
        return "Invalid HTTP/HTTPS URL", None, []

    try:
        ipaddress.ip_address(raw_hostname)
    except ValueError:
        canonical_host = _canonical_hostname(raw_hostname)
        if not canonical_host:
            return "Invalid HTTP/HTTPS URL", None, []
        try:
            ips = (
                resolver(canonical_host)
                if resolver is not None
                else _default_host_resolver(canonical_host, timeout_s=timeout_s)
            )
        except OSError as exc:
            return f"Could not resolve host '{canonical_host}': {exc}", canonical_host, []
        if not ips:
            return f"Could not resolve host '{canonical_host}'", canonical_host, []
    else:
        canonical_host = raw_hostname
        ips = [raw_hostname]

    for ip in ips:
        if not _is_public_ip(ip):
            return f"Blocked non-public destination: {canonical_host}", canonical_host, []

    return None, canonical_host, ips


def _connect_to_vetted_ips(
    vetted_ips: list[str],
    port: int,
    timeout: Any,
    source_address: tuple[str, int] | None,
    socket_options: Any,
) -> socket.socket:
    """Open a TCP socket directly to one of ``vetted_ips`` without re-resolving DNS."""
    last_err: OSError | None = None
    for ip_str in vetted_ips:
        ip_obj = ipaddress.ip_address(ip_str)
        family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            if socket_options:
                for opt in socket_options:
                    sock.setsockopt(*opt)
            if isinstance(timeout, (int, float)):
                sock.settimeout(timeout)
            if source_address is not None:
                sock.bind(source_address)
            sock.connect((ip_str, port))
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError("No vetted IP addresses available")


def _pinned_create_connection(
    address: tuple[str, int],
    timeout: Any = urllib3_conn._DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
    socket_options: Any = None,
) -> socket.socket:
    host, port = address
    mapping: dict[str, list[str]] | None = getattr(_PINNED_HOSTS, "mapping", None)
    if mapping is not None:
        canonical_host = _canonical_hostname(host)
        vetted_ips = mapping.get(canonical_host)
        if vetted_ips is None:
            raise OSError(
                f"Blocked unvetted connection target during active fetch: {host}"
            )
        return _connect_to_vetted_ips(
            vetted_ips, port, timeout, source_address, socket_options
        )
    return _ORIG_CREATE_CONNECTION(
        address,
        timeout=timeout,
        source_address=source_address,
        socket_options=socket_options,
    )


def _ensure_pinned_connection_hook() -> None:
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return
    with _PATCH_LOCK:
        if not _PATCH_INSTALLED:
            urllib3_conn.create_connection = _pinned_create_connection
            _PATCH_INSTALLED = True


@contextmanager
def _pin_host_ips(hostname: str, vetted_ips: list[str]) -> Iterator[None]:
    """Bind canonical ``hostname`` to ``vetted_ips`` on the current thread for urllib3."""
    _ensure_pinned_connection_hook()
    prev = getattr(_PINNED_HOSTS, "mapping", None)
    canonical_host = _canonical_hostname(hostname)
    _PINNED_HOSTS.mapping = {canonical_host: list(vetted_ips)}
    try:
        yield
    finally:
        _PINNED_HOSTS.mapping = prev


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


def _default_http_get(url: str, **kwargs: Any) -> requests.Response:
    """Issue a GET request without reading proxy settings from the environment."""
    with requests.Session() as session:
        session.trust_env = False
        return session.get(url, **kwargs)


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
            return ArticleResult(
                url=cleaned_url,
                ok=False,
                error=error or "Invalid HTTP/HTTPS URL",
            )

        try:
            with _pin_host_ips(hostname, vetted_ips):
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
