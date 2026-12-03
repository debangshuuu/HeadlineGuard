"""Tests for headlineguard.tools.article."""

import requests

from headlineguard.tools.article import fetch_article


class _FakeResponse:
    def __init__(self, text="", status_error=None):
        self.text = text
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

    result = fetch_article("  https://example.com/news/parle  ", timeout_s=5.0, http_get=fake_get)

    assert len(calls) == 1
    assert calls[0][0] == "https://example.com/news/parle"
    assert calls[0][1]["timeout"] == 5.0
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
        result = fetch_article(bad_url, http_get=fake_get)
        assert result.ok is False
        assert "Invalid HTTP/HTTPS URL" in (result.error or "")

    assert called is False


def test_fetch_article_handles_http_and_network_errors():
    http_err = requests.HTTPError("404 Not Found")
    r1 = fetch_article(
        "https://example.com/404",
        http_get=lambda _url, **_kw: _FakeResponse(status_error=http_err),
    )
    assert r1.ok is False
    assert "404 Not Found" in (r1.error or "")

    def raise_timeout(_url, **_kw):
        raise requests.Timeout("timed out")

    r2 = fetch_article("https://example.com/slow", http_get=raise_timeout)
    assert r2.ok is False
    assert "timed out" in (r2.error or "")


def test_fetch_article_handles_empty_or_unextractable_html():
    empty = fetch_article(
        "https://example.com/empty",
        http_get=lambda _url, **_kw: _FakeResponse(text="   "),
    )
    assert empty.ok is False
    assert empty.error == "Empty response body"

    no_text = fetch_article(
        "https://example.com/js-only",
        http_get=lambda _url, **_kw: _FakeResponse(text="<html><head><title>App</title></head><body></body></html>"),
    )
    assert no_text.ok is False
    assert no_text.title == "App"
    assert no_text.error == "No article text extracted"
