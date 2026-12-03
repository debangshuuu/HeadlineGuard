"""Disk-backed JSON cache for external tool responses."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class ToolCache:
    """Deterministic file cache storing one JSON file per ``(tool, args)`` call."""

    def __init__(self, cache_dir: str | Path = "data/tool_cache") -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, tool: str, args: dict[str, Any]) -> Path:
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(f"{tool}:{canonical}".encode("utf-8")).hexdigest()
        return self.cache_dir / tool / f"{digest}.json"

    def get(self, tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """Return cached payload for ``(tool, args)`` or ``None`` on cache miss."""
        path = self._entry_path(tool, args)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def set(self, tool: str, args: dict[str, Any], payload: dict[str, Any]) -> Path:
        """Persist ``payload`` for ``(tool, args)`` atomically and return its path."""
        path = self._entry_path(tool, args)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)

        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_", suffix=".json", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path
