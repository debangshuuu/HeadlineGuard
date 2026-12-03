"""Production ToolBox registry wiring all tools, memory, and disk caching."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from headlineguard.config import Settings
from headlineguard.models import Headline, ToolCallRecord
from headlineguard.tools.article import fetch_article
from headlineguard.tools.cache import ToolCache
from headlineguard.tools.listings import ListingIndex
from headlineguard.tools.memory import MemoryStore
from headlineguard.tools.search import search_web
from headlineguard.tools.toolbox import ToolBox as BaseToolBox

logger = logging.getLogger(__name__)


class ToolBox:
    """Wires listings, entity memory, web search, article fetch, and caching."""

    def __init__(
        self,
        settings: Settings,
        listings: ListingIndex,
        memory: MemoryStore,
        *,
        cache: ToolCache | None = None,
        search_fn: Callable[..., list[Any]] | None = None,
        fetch_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings
        self.listings = listings
        self.memory = memory
        self.cache = cache if cache is not None else ToolCache(settings.cache_dir)
        self._search_fn = search_fn if search_fn is not None else search_web
        self._fetch_fn = fetch_fn if fetch_fn is not None else fetch_article
        self._dispatcher = BaseToolBox(
            {
                "lookup_listing": self._handle_lookup_listing,
                "memory_lookup": self._handle_memory_lookup,
                "search_web": self._handle_search_web,
                "fetch_article": self._handle_fetch_article,
            }
        )

    def begin_run(self, headline: Headline) -> None:
        """Hook called by the pipeline before investigating a headline."""
        _ = headline

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool schemas."""
        return self._dispatcher.schemas()

    def call(
        self,
        name: str,
        args: dict[str, Any] | None,
        step: int,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        """Dispatch a tool call and return ``(payload, ToolCallRecord)``."""
        return self._dispatcher.call(name, args, step)

    def _handle_lookup_listing(self, args: dict[str, Any]) -> dict[str, Any]:
        matches = self.listings.search(args["query"])
        return {"matches": [match.model_dump(mode="json") for match in matches]}

    def _handle_memory_lookup(self, args: dict[str, Any]) -> dict[str, Any]:
        facts = self.memory.lookup(args["name"])
        return {"facts": [fact.model_dump(mode="json") for fact in facts]}

    def _call_cached(
        self,
        tool_name: str,
        cache_args: dict[str, Any],
        live_fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        mode = self.settings.tool_mode

        if mode in ("cached", "offline"):
            cached = self.cache.get(tool_name, cache_args)
            if cached is not None:
                result = dict(cached)
                result["_cache_hit"] = True
                return result
            if mode == "offline":
                return {"error": f"Offline cache miss for {tool_name}"}

        payload = live_fn()
        # Cache persistence is best-effort so a disk error never discards a valid tool result.
        if not payload.get("error") and payload.get("ok", True) is not False:
            try:
                self.cache.set(tool_name, cache_args, payload)
            except OSError as exc:
                logger.warning("Failed to write tool cache for %s: %s", tool_name, exc)
        return payload

    def _handle_search_web(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args["query"]
        cache_args = {"query": query, "region": self.settings.search_region}

        def run_live() -> dict[str, Any]:
            results = self._search_fn(query, region=self.settings.search_region)
            return {"results": [item.model_dump(mode="json") for item in results]}

        return self._call_cached("search_web", cache_args, run_live)

    def _handle_fetch_article(self, args: dict[str, Any]) -> dict[str, Any]:
        url = args["url"]
        cache_args = {"url": url}

        def run_live() -> dict[str, Any]:
            article = self._fetch_fn(url)
            return article.model_dump(mode="json")

        return self._call_cached("fetch_article", cache_args, run_live)
