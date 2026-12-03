"""High-level MemoryStore adapter for the agent pipeline and ToolBox."""

from __future__ import annotations

from pathlib import Path

from headlineguard.models import EntityFact
from headlineguard.storage.db import init_db
from headlineguard.storage.memory import lookup_entity_facts, save_entity_fact


class MemoryStore:
    """SQLite-backed entity memory store with automatic schema initialization."""

    def __init__(self, db_path: str | Path, *, ttl_days: int = 30) -> None:
        self.db_path = Path(db_path)
        self.ttl_days = ttl_days
        init_db(self.db_path)

    def lookup(self, name: str, *, include_stale: bool = False) -> list[EntityFact]:
        """Look up cached facts for ``name`` within ``self.ttl_days``."""
        return lookup_entity_facts(
            self.db_path,
            name,
            ttl_days=self.ttl_days,
            include_stale=include_stale,
        )

    def remember(
        self,
        fact: EntityFact,
        *,
        entity_name: str | None = None,
        source_decision_id: int | None = None,
    ) -> int:
        """Persist ``fact`` in entity memory under ``entity_name`` or ``fact.company_name``."""
        key = (entity_name or fact.company_name).strip()
        return save_entity_fact(
            self.db_path,
            key,
            fact,
            source_decision_id=source_decision_id,
        )
