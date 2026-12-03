"""Build data/listings.csv from data/listings_seed.csv and optional extra CSVs."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

REQUIRED_COLUMNS = ("symbol", "company_name", "exchange")
VALID_EXCHANGES = frozenset({"NSE", "BSE"})

DEFAULT_SEED_PATH = Path("data/listings_seed.csv")
DEFAULT_OUTPUT_PATH = Path("data/listings.csv")


def _read_listings_csv(path: Path) -> list[tuple[str, str, str, str]]:
    """Read and validate listing rows from a CSV file."""
    if not path.is_file():
        raise FileNotFoundError(f"Listings CSV not found: {path}")

    rows: list[tuple[str, str, str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"Listings CSV {path} is missing required column(s): "
                f"{', '.join(missing)}"
            )

        for raw in reader:
            symbol = (raw.get("symbol") or "").strip().upper()
            company_name = (raw.get("company_name") or "").strip()
            exchange = (raw.get("exchange") or "").strip().upper()
            isin = (raw.get("isin") or "").strip().upper()

            if not symbol or not company_name or exchange not in VALID_EXCHANGES:
                continue

            rows.append((symbol, company_name, exchange, isin))
    return rows


def build_listings(
    seed_path: str | Path = DEFAULT_SEED_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    extra_paths: Sequence[str | Path] = (),
) -> int:
    """Merge, deduplicate, sort, and write the normalized listings CSV."""
    merged: dict[tuple[str, str], tuple[str, str, str, str]] = {}

    for source_path in (Path(seed_path), *(Path(p) for p in extra_paths)):
        for symbol, company_name, exchange, isin in _read_listings_csv(source_path):
            key = (symbol, exchange)
            existing = merged.get(key)
            # Keep the first entry unless a later entry fills in a missing ISIN.
            if existing is None or (not existing[3] and isin):
                merged[key] = (symbol, company_name, exchange, isin)

    sorted_rows = sorted(
        merged.values(),
        key=lambda row: (row[1].lower(), row[2], row[0]),
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "company_name", "exchange", "isin"])
        writer.writerows(sorted_rows)

    return len(sorted_rows)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building data/listings.csv."""
    parser = argparse.ArgumentParser(
        description="Build normalized NSE/BSE listings CSV from seed data."
    )
    parser.add_argument("--seed", default=str(DEFAULT_SEED_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--extra", nargs="*", default=())
    args = parser.parse_args(argv)

    count = build_listings(args.seed, args.output, extra_paths=args.extra)
    print(f"Wrote {count} listings to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
