"""ToolBox interface and OpenAI-compatible tool schemas for HeadlineGuard."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping
from typing import Any

from headlineguard.models import ToolCallRecord

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "lookup_listing",
            "description": (
                "Search NSE and BSE company listings by company name or ticker symbol."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Company name or stock symbol to look up.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_lookup",
            "description": (
                "Look up previously verified company facts in local entity memory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Company or entity name to check in memory.",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web to verify what a company does or confirm a business link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Web search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_article",
            "description": (
                "Fetch and extract the main text of a news article or webpage by URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP or HTTPS URL of the article to fetch.",
                    }
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
)

_REQUIRED_STRING_ARG: dict[str, str] = {
    "lookup_listing": "query",
    "memory_lookup": "name",
    "search_web": "query",
    "fetch_article": "url",
}


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return a deep copy of the OpenAI function-calling schemas for all tools."""
    return copy.deepcopy(list(_TOOL_SCHEMAS))


def _summarize_result(name: str, payload: dict[str, Any]) -> str:
    """Build a short human-readable summary for a ToolCallRecord."""
    if "error" in payload:
        return f"error: {payload['error']}"
    if name == "lookup_listing" and isinstance(payload.get("matches"), list):
        return f"{len(payload['matches'])} match(es)"
    if name == "memory_lookup" and isinstance(payload.get("facts"), list):
        return f"{len(payload['facts'])} fact(s)"
    if name == "search_web" and isinstance(payload.get("results"), list):
        return f"{len(payload['results'])} result(s)"
    if name == "fetch_article":
        ok = payload.get("ok", True)
        return "fetched" if ok else f"error: {payload.get('error', 'fetch failed')}"
    return "ok"


class ToolBox:
    """Dispatches resolver tool calls, validates arguments, and records timing."""

    def __init__(self, handlers: Mapping[str, ToolHandler] | None = None) -> None:
        self._handlers: dict[str, ToolHandler] = dict(handlers or {})

    def register(self, name: str, handler: ToolHandler) -> None:
        """Register or replace the handler for ``name``."""
        if name not in _REQUIRED_STRING_ARG:
            raise ValueError(f"Unknown tool: {name}")
        self._handlers[name] = handler

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas compatible with ``ResolverToolBox``."""
        return get_tool_schemas()

    def call(
        self,
        name: str,
        args: dict[str, Any] | None,
        step: int,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        """Execute ``name`` with ``args`` and return ``(payload, ToolCallRecord)``."""
        start = time.perf_counter()
        safe_args = dict(args) if isinstance(args, dict) else {}

        error = self._validate_call(name, args)
        if error is not None:
            payload: dict[str, Any] = {"error": error}
            return self._finish(name, safe_args, step, start, payload, ok=False)

        handler = self._handlers[name]
        try:
            raw_result = handler(safe_args)
        except Exception as exc:
            payload = {"error": str(exc) or type(exc).__name__}
            return self._finish(name, safe_args, step, start, payload, ok=False)

        if not isinstance(raw_result, dict):
            payload = {"error": f"Tool {name} returned non-dict result"}
            return self._finish(name, safe_args, step, start, payload, ok=False)

        result = dict(raw_result)
        cache_hit = bool(result.pop("_cache_hit", False))
        ok = not bool(result.get("error")) and result.get("ok", True) is not False
        return self._finish(
            name, safe_args, step, start, result, ok=ok, cache_hit=cache_hit
        )

    def _validate_call(self, name: str, args: Any) -> str | None:
        if name not in _REQUIRED_STRING_ARG:
            return f"Unknown tool: {name}"
        if name not in self._handlers:
            return f"Tool {name} is not configured"
        if not isinstance(args, dict):
            return f"Tool {name} arguments must be a JSON object"
        req_key = _REQUIRED_STRING_ARG[name]
        extra_keys = sorted(key for key in args if key != req_key)
        if extra_keys:
            return f"Tool {name} got unexpected argument(s): {', '.join(extra_keys)}"
        value = args.get(req_key)
        if not isinstance(value, str) or not value.strip():
            return f"Tool {name} requires a non-empty string '{req_key}'"
        return None

    def _finish(
        self,
        name: str,
        args: dict[str, Any],
        step: int,
        start: float,
        payload: dict[str, Any],
        *,
        ok: bool,
        cache_hit: bool = False,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        duration_ms = max(0, int((time.perf_counter() - start) * 1000))
        record = ToolCallRecord(
            step=step,
            tool=name,
            args=args,
            ok=ok,
            result_summary=_summarize_result(name, payload),
            duration_ms=duration_ms,
            cache_hit=cache_hit,
        )
        return payload, record
