"""Company exchange listing search and fuzzy matching."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rapidfuzz import fuzz

from headlineguard.models import ListingMatch

_CORP_SUFFIXES = frozenset(
    {
        "co",
        "company",
        "corp",
        "corporation",
        "inc",
        "incorporated",
        "limited",
        "llp",
        "ltd",
        "plc",
        "private",
        "pvt",
    }
)

_REQUIRED_COLUMNS = ("symbol", "company_name", "exchange")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")
_EXCHANGE_PRIORITY = {"NSE": 0, "BSE": 1}


@dataclass(frozen=True)
class _IndexedListing:
    symbol: str
    company_name: str
    exchange: Literal["NSE", "BSE"]
    isin: str | None
    clean_name: str
    normalized_name: str


def _clean_text(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for comparison."""
    text = text.lower().replace("&", " and ")
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_company_name(name: str) -> str:
    """Normalize a company name by removing punctuation and corporate suffixes."""
    cleaned = _clean_text(name)
    if not cleaned:
        return ""
    tokens = [tok for tok in cleaned.split(" ") if tok not in _CORP_SUFFIXES]
    return " ".join(tokens) if tokens else cleaned


class ListingIndex:
    """In-memory index over NSE/BSE company listings for fast fuzzy lookup."""

    def __init__(self, source: str | Path | list[_IndexedListing]) -> None:
        if isinstance(source, (str, Path)):
            self._rows = self._load_rows(Path(source))
        else:
            self._rows = list(source)

        self._by_symbol: dict[str, list[_IndexedListing]] = {}
        for row in self._rows:
            self._by_symbol.setdefault(row.symbol, []).append(row)
        for symbol_rows in self._by_symbol.values():
            symbol_rows.sort(key=lambda r: _EXCHANGE_PRIORITY[r.exchange])

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> ListingIndex:
        """Load listings from a CSV with symbol, company_name, exchange[, isin]."""
        return cls(cls._load_rows(Path(csv_path)))

    @staticmethod
    def _load_rows(path: Path) -> list[_IndexedListing]:
        if not path.is_file():
            raise FileNotFoundError(f"Listings file not found: {path}")

        rows: list[_IndexedListing] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = [col for col in _REQUIRED_COLUMNS if col not in fieldnames]
            if missing:
                raise ValueError(
                    f"Listings CSV {path} is missing required column(s): "
                    f"{', '.join(missing)}"
                )

            for raw in reader:
                symbol = (raw.get("symbol") or "").strip().upper()
                company_name = (raw.get("company_name") or "").strip()
                exchange = (raw.get("exchange") or "").strip().upper()
                isin = (raw.get("isin") or "").strip().upper() or None

                if not symbol or not company_name or exchange not in _EXCHANGE_PRIORITY:
                    continue

                rows.append(
                    _IndexedListing(
                        symbol=symbol,
                        company_name=company_name,
                        exchange=exchange,  # type: ignore[arg-type]
                        isin=isin,
                        clean_name=_clean_text(company_name),
                        normalized_name=normalize_company_name(company_name),
                    )
                )
        return rows

    def _find_row(
        self,
        ticker: str,
        exchange: str | None = None,
    ) -> _IndexedListing | None:
        rows = self._by_symbol.get(ticker.strip().upper())
        if not rows:
            return None
        if exchange is None:
            return rows[0]
        target_exchange = exchange.strip().upper()
        for row in rows:
            if row.exchange == target_exchange:
                return row
        return None

    def exists(self, ticker: str) -> bool:
        """Return True if ``ticker`` exists in the listing index."""
        return ticker.strip().upper() in self._by_symbol

    def get(
        self,
        ticker: str,
        exchange: str | None = None,
    ) -> ListingMatch | None:
        """Return the ``ListingMatch`` for ``ticker`` (and optional ``exchange``)."""
        row = self._find_row(ticker, exchange)
        if row is None:
            return None
        return ListingMatch(
            symbol=row.symbol,
            company_name=row.company_name,
            exchange=row.exchange,
            isin=row.isin,
            score=100.0,
        )

    def name_matches(
        self,
        ticker: str,
        company_name: str,
        exchange: str | None = None,
    ) -> bool:
        """Return True if ``company_name`` matches the same listing record as ``get()``."""
        row = self._find_row(ticker, exchange)
        if row is None:
            return False
        query_clean = _clean_text(company_name)
        query_norm = normalize_company_name(company_name)
        if not query_clean:
            return False
        if query_clean == row.clean_name:
            return True
        if query_norm and query_norm == row.normalized_name:
            return True
        return bool(query_norm and fuzz.WRatio(query_norm, row.normalized_name) >= 85.0)

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        min_score: float = 55.0,
    ) -> list[ListingMatch]:
        """Find matching listed companies by symbol, exact name, or fuzzy match."""
        if limit <= 0:
            return []

        raw_query = query.strip()
        if not raw_query:
            return []

        query_upper = raw_query.upper()
        query_clean = _clean_text(raw_query)
        query_norm = normalize_company_name(raw_query)
        if not query_clean:
            return []

        scored: list[tuple[float, int, str, _IndexedListing]] = []
        for row in self._rows:
            score = _score_listing(row, query_upper, query_clean, query_norm)
            if score >= min_score:
                scored.append(
                    (score, _EXCHANGE_PRIORITY[row.exchange], row.symbol, row)
                )

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        matches: list[ListingMatch] = []
        seen: set[tuple[str, str]] = set()
        for score, _, _, row in scored:
            key = (row.symbol, row.exchange)
            if key in seen:
                continue
            seen.add(key)
            matches.append(
                ListingMatch(
                    symbol=row.symbol,
                    company_name=row.company_name,
                    exchange=row.exchange,
                    isin=row.isin,
                    score=round(min(score, 100.0), 2),
                )
            )
            if len(matches) >= limit:
                break

        return matches


def _score_listing(
    row: _IndexedListing,
    query_upper: str,
    query_clean: str,
    query_norm: str,
) -> float:
    """Compute a 0..100 match score for a single listing row."""
    if query_upper == row.symbol:
        return 100.0
    if query_clean == row.clean_name:
        return 100.0
    if query_norm and query_norm == row.normalized_name:
        return 98.0

    # Blend WRatio and token_set_ratio so partial brand/short-name queries
    # ("Parle", "Infosys") match without letting tiny overlaps dominate.
    w_score = fuzz.WRatio(query_norm, row.normalized_name)
    token_score = fuzz.token_set_ratio(query_norm, row.normalized_name)
    return max(w_score, token_score * 0.92)


_INDEX_CACHE: dict[tuple[Path, int, int], ListingIndex] = {}


def lookup_listing(
    query: str,
    listings_path: str | Path = "data/listings.csv",
    *,
    limit: int = 5,
    min_score: float = 55.0,
) -> list[ListingMatch]:
    """Search the CSV listings file for companies matching ``query``."""
    path = Path(listings_path).resolve()
    stat = path.stat()
    cache_key = (path, stat.st_mtime_ns, stat.st_size)

    index = _INDEX_CACHE.get(cache_key)
    if index is None:
        index = ListingIndex.from_csv(path)
        _INDEX_CACHE[cache_key] = index

    return index.search(query, limit=limit, min_score=min_score)
