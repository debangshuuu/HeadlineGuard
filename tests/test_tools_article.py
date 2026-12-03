"""Tests for headlineguard.tools.article."""

import socket
import threading
import time

import pytest
import requests

from headlineguard.tools.article import (
    _DNS_MAX_WORKERS,
    _pin_host_ips,
    _pinned_create_connection,
    fetch_article,
)

PUBLIC_RESOLVER = lambda _host: ["93.184.216.34"]  # noqa: E731


class _FakeResponse:
    def __init__(self, text="", status_code=200, headers=None, status_error=None):
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error is not None:
            raise self._status_error


def test_fetch_article_extracts_title_and_text():
    html = """
    <html>
      <head><title>Parle Agro expands beverage line</title></head>
      <body>
        <article>
          <p>Parle Agro Private Limited announced a new campaign for Frooti and Appy.</p>
          <p>The company is privately held and not listed on Indian stock exchanges.</p>
        </article>
      </body>
    </html>
    """
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _FakeResponse(text=html)

    result = fetch_article(
        "  https://example.com/news/parle  ",
        timeout_s=5.0,
        http_get=fake_get,
        host_resolver=PUBLIC_RESOLVER,
    )

    assert len(calls) == 1
    assert calls[0][0] == "https://example.com/news/parle"
    assert calls[0][1]["timeout"] == 5.0
    assert calls[0][1]["allow_redirects"] is False
    assert result.ok is True
    assert result.url == "https://example.com/news/parle"
    assert result.title == "Parle Agro expands beverage line"
    assert "Frooti" in result.text
    assert result.error is None


def test_fetch_article_truncates_to_max_chars():
    long_body = " ".join(["HeadlineGuard"] * 100)
    html = f"<html><head><title>Long</title></head><body><article><p>{long_body}</p></article></body></html>"

    result = fetch_article(
        "https://example.com/long",
        max_chars=50,
        http_get=lambda _url, **_kw: _FakeResponse(text=html),
        host_resolver=PUBLIC_RESOLVER,
    )

    assert result.ok is True
    assert len(result.text) <= 50


def test_fetch_article_rejects_invalid_urls_without_http_call():
    called = False

    def fake_get(_url, **_kw):
        nonlocal called
        called = True
        return _FakeResponse(text="")

    for bad_url in ("", "not-a-url", "ftp://example.com/file"):
        result = fetch_article(bad_url, http_get=fake_get, host_resolver=PUBLIC_RESOLVER)
        assert result.ok is False
        assert "Invalid HTTP/HTTPS URL" in (result.error or "")

    assert called is False


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1/admin",
        "http://10.0.0.1/internal",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/status",
        "http://[::1]/secret",
    ],
)
def test_fetch_article_blocks_private_ip_destinations_before_request(blocked_url):
    called = False

    def fake_get(_url, **_kw):
        nonlocal called
        called = True
        return _FakeResponse(text="should not be fetched")

    result = fetch_article(blocked_url, http_get=fake_get)
    assert called is False
    assert result.ok is False
    assert "Blocked non-public destination" in (result.error or "")


def test_fetch_article_blocks_dns_resolving_to_private_ip_before_request():
    called = False

    def fake_get(_url, **_kw):
        nonlocal called
        called = True
        return _FakeResponse(text="should not be fetched")

    result = fetch_article(
        "https://internal.example.com/report",
        http_get=fake_get,
        host_resolver=lambda _host: ["127.0.0.1"],
    )
    assert called is False
    assert result.ok is False
    assert "Blocked non-public destination" in (result.error or "")


def test_fetch_article_checks_redirect_hops_and_blocks_private_target():
    calls = []

    def fake_get(url, **_kw):
        calls.append(url)
        return _FakeResponse(
            status_code=302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )

    result = fetch_article(
        "https://example.com/redirect",
        http_get=fake_get,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert calls == ["https://example.com/redirect"]
    assert result.ok is False
    assert "Blocked non-public destination" in (result.error or "")


def test_fetch_article_follows_public_redirect():
    calls = []
    html = "<html><head><title>Final</title></head><body><article><p>Final article body.</p></article></body></html>"

    def fake_get(url, **_kw):
        calls.append(url)
        if url == "https://example.com/start":
            return _FakeResponse(
                status_code=301,
                headers={"Location": "https://news.example.com/final"},
            )
        return _FakeResponse(text=html)

    result = fetch_article(
        "https://example.com/start",
        http_get=fake_get,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert calls == ["https://example.com/start", "https://news.example.com/final"]
    assert result.ok is True
    assert result.title == "Final"


def test_fetch_article_handles_http_and_network_errors():
    http_err = requests.HTTPError("404 Not Found")
    r1 = fetch_article(
        "https://example.com/404",
        http_get=lambda _url, **_kw: _FakeResponse(status_error=http_err),
        host_resolver=PUBLIC_RESOLVER,
    )
    assert r1.ok is False
    assert "404 Not Found" in (r1.error or "")

    def raise_timeout(_url, **_kw):
        raise requests.Timeout("timed out")

    r2 = fetch_article(
        "https://example.com/slow",
        http_get=raise_timeout,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert r2.ok is False
    assert "timed out" in (r2.error or "")


def test_fetch_article_handles_empty_or_unextractable_html():
    empty = fetch_article(
        "https://example.com/empty",
        http_get=lambda _url, **_kw: _FakeResponse(text="   "),
        host_resolver=PUBLIC_RESOLVER,
    )
    assert empty.ok is False
    assert empty.error == "Empty response body"

    no_text = fetch_article(
        "https://example.com/js-only",
        http_get=lambda _url, **_kw: _FakeResponse(
            text="<html><head><title>App</title></head><body></body></html>"
        ),
        host_resolver=PUBLIC_RESOLVER,
    )
    assert no_text.ok is False
    assert no_text.title == "App"
    assert no_text.error == "No article text extracted"


def test_fetch_article_rejects_oversized_response_before_extraction(monkeypatch):
    def fail_if_extracted(*_args, **_kwargs):
        raise AssertionError("trafilatura.bare_extraction should not be called")

    monkeypatch.setattr("trafilatura.bare_extraction", fail_if_extracted)

    class _StreamingResponse:
        status_code = 200
        encoding = "utf-8"

        def __init__(self, chunks, headers=None):
            self._chunks = chunks
            self.headers = headers or {}
            self.chunks_read = 0
            self.closed = False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            for chunk in self._chunks:
                self.chunks_read += 1
                yield chunk

        def close(self):
            self.closed = True

    header_too_big = _StreamingResponse(
        [b"<html></html>"], headers={"Content-Length": "2048"}
    )
    r_header = fetch_article(
        "https://example.com/huge-header",
        max_bytes=100,
        http_get=lambda _url, **_kw: header_too_big,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert r_header.ok is False
    assert "exceeds 100 bytes" in (r_header.error or "")
    assert header_too_big.chunks_read == 0
    assert header_too_big.closed is True

    stream_too_big = _StreamingResponse([b"a" * 60, b"b" * 60, b"c" * 60])
    r_stream = fetch_article(
        "https://example.com/huge-stream",
        max_bytes=100,
        http_get=lambda _url, **_kw: stream_too_big,
        host_resolver=PUBLIC_RESOLVER,
    )
    assert r_stream.ok is False
    assert "exceeds 100 bytes" in (r_stream.error or "")
    assert stream_too_big.chunks_read == 2
    assert stream_too_big.closed is True


def test_fetch_article_times_out_on_slow_dns(monkeypatch):
    release = threading.Event()
    called_http = False

    def slow_getaddrinfo(*_args, **_kwargs):
        release.wait(timeout=2.0)
        return []

    def fake_get(_url, **_kw):
        nonlocal called_http
        called_http = True
        return _FakeResponse(text="<html></html>")

    monkeypatch.setattr("socket.getaddrinfo", slow_getaddrinfo)
    try:
        result = fetch_article(
            "https://slow-dns.example.com/news",
            timeout_s=0.05,
            http_get=fake_get,
        )
    finally:
        release.set()

    assert called_http is False
    assert result.ok is False
    assert "DNS resolution timed out" in (result.error or "")


def test_fetch_article_pins_vetted_ip_against_dns_rebinding(monkeypatch):
    getaddrinfo_calls = 0
    connected_addresses = []
    captured_request = bytearray()

    def rebinding_getaddrinfo(host, *_args, **_kwargs):
        nonlocal getaddrinfo_calls
        getaddrinfo_calls += 1
        ip = "93.184.216.34" if getaddrinfo_calls == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 0))]

    client_sock, server_sock = socket.socketpair()
    body = (
        b"<html><head><title>Pinned</title></head>"
        b"<body><article><p>Connected using vetted IP.</p></article></body></html>"
    )
    http_response = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        + f"Content-Length: {len(body)}\r\n".encode("ascii")
        + b"Connection: close\r\n\r\n"
        + body
    )

    def serve_once():
        with server_sock:
            server_sock.settimeout(2.0)
            while b"\r\n\r\n" not in captured_request:
                chunk = server_sock.recv(4096)
                if not chunk:
                    break
                captured_request.extend(chunk)
            server_sock.sendall(http_response)

    server_thread = threading.Thread(target=serve_once, daemon=True)
    server_thread.start()

    class _PinnedFakeSocket:
        def __init__(self, *_args, **_kwargs):
            self._sock = client_sock

        def setsockopt(self, *_args, **_kwargs):
            return None

        def connect(self, address):
            connected_addresses.append(address)

        def __getattr__(self, name):
            return getattr(self._sock, name)

    monkeypatch.setattr("socket.getaddrinfo", rebinding_getaddrinfo)
    monkeypatch.setattr("socket.socket", _PinnedFakeSocket)

    result = fetch_article("http://rebind.example.com/story", timeout_s=2.0)
    server_thread.join(timeout=2.0)

    assert getaddrinfo_calls == 1
    assert connected_addresses == [("93.184.216.34", 80)]
    assert b"Host: rebind.example.com" in bytes(captured_request)
    assert result.ok is True
    assert result.title == "Pinned"


def test_fetch_article_ignores_environment_proxies(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9999")

    connected_addresses = []
    client_sock, server_sock = socket.socketpair()
    body = (
        b"<html><head><title>Direct</title></head>"
        b"<body><article><p>Bypassed env proxy.</p></article></body></html>"
    )
    http_response = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        + f"Content-Length: {len(body)}\r\n".encode("ascii")
        + b"Connection: close\r\n\r\n"
        + body
    )

    def serve_once():
        with server_sock:
            server_sock.settimeout(2.0)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = server_sock.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            server_sock.sendall(http_response)

    server_thread = threading.Thread(target=serve_once, daemon=True)
    server_thread.start()

    class _DirectFakeSocket:
        def __init__(self, *_args, **_kwargs):
            self._sock = client_sock

        def setsockopt(self, *_args, **_kwargs):
            return None

        def connect(self, address):
            connected_addresses.append(address)

        def __getattr__(self, name):
            return getattr(self._sock, name)

    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 0))
        ],
    )
    monkeypatch.setattr("socket.socket", _DirectFakeSocket)

    result = fetch_article("http://direct.example.com/story", timeout_s=2.0)
    server_thread.join(timeout=2.0)

    assert connected_addresses == [("93.184.216.34", 80)]
    assert result.ok is True
    assert result.title == "Direct"


def test_fetch_article_pins_idna_hostname_to_vetted_ip(monkeypatch):
    resolved_hosts = []
    connected_addresses = []
    captured_request = bytearray()

    def idna_getaddrinfo(host, *_args, **_kwargs):
        resolved_hosts.append(host)
        ip = "93.184.216.34" if len(resolved_hosts) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 0))]

    client_sock, server_sock = socket.socketpair()
    body = (
        b"<html><head><title>IDNA Pinned</title></head>"
        b"<body><article><p>Connected to vetted IDNA IP.</p></article></body></html>"
    )
    http_response = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        + f"Content-Length: {len(body)}\r\n".encode("ascii")
        + b"Connection: close\r\n\r\n"
        + body
    )

    def serve_once():
        with server_sock:
            server_sock.settimeout(2.0)
            while b"\r\n\r\n" not in captured_request:
                chunk = server_sock.recv(4096)
                if not chunk:
                    break
                captured_request.extend(chunk)
            server_sock.sendall(http_response)

    server_thread = threading.Thread(target=serve_once, daemon=True)
    server_thread.start()

    class _IdnaFakeSocket:
        def __init__(self, *_args, **_kwargs):
            self._sock = client_sock

        def setsockopt(self, *_args, **_kwargs):
            return None

        def connect(self, address):
            connected_addresses.append(address)

        def __getattr__(self, name):
            return getattr(self._sock, name)

    monkeypatch.setattr("socket.getaddrinfo", idna_getaddrinfo)
    monkeypatch.setattr("socket.socket", _IdnaFakeSocket)

    result = fetch_article("http://bücher.example.com/story", timeout_s=2.0)
    server_thread.join(timeout=2.0)

    assert resolved_hosts == ["xn--bcher-kva.example.com"]
    assert connected_addresses == [("93.184.216.34", 80)]
    assert b"Host: xn--bcher-kva.example.com" in bytes(captured_request)
    assert result.ok is True
    assert result.title == "IDNA Pinned"


def test_pinned_connection_fails_closed_on_unvetted_host(monkeypatch):
    def fail_if_orig_called(*_args, **_kwargs):
        raise AssertionError("Should not fall back to unvetted connection")

    monkeypatch.setattr(
        "headlineguard.tools.article._ORIG_CREATE_CONNECTION",
        fail_if_orig_called,
    )

    with _pin_host_ips("allowed.example.com", ["93.184.216.34"]):
        with pytest.raises(OSError, match="Blocked unvetted connection target"):
            _pinned_create_connection(("other.example.com", 80))


def test_repeated_slow_dns_lookups_stay_bounded(monkeypatch):
    release = threading.Event()
    lock = threading.Lock()
    started = 0
    finished = 0

    def slow_getaddrinfo(*_args, **_kwargs):
        nonlocal started, finished
        with lock:
            started += 1
        release.wait(timeout=2.0)
        with lock:
            finished += 1
        return []

    monkeypatch.setattr("socket.getaddrinfo", slow_getaddrinfo)
    try:
        results = [
            fetch_article(
                f"https://slow-{i}.example.com/news",
                timeout_s=0.02,
                http_get=lambda _url, **_kw: _FakeResponse(text=""),
            )
            for i in range(12)
        ]
        assert all(not r.ok for r in results)
        assert all("DNS" in (r.error or "") for r in results)
        assert started <= _DNS_MAX_WORKERS
    finally:
        release.set()
        deadline = time.monotonic() + 2.0
        while finished < started and time.monotonic() < deadline:
            time.sleep(0.01)
