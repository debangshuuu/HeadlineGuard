"""Tests for scripts/build_listings.py and the generated listings dataset."""

import csv
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_listings.py"

_spec = importlib.util.spec_from_file_location("build_listings", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

build_listings = _module.build_listings
main = _module.main


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_build_listings_normalizes_deduplicates_and_sorts(tmp_path):
    seed = _write_csv(
        tmp_path / "seed.csv",
        ["symbol", "company_name", "exchange", "isin"],
        [
            ["infy", "Infosys Limited", "nse", ""],
            ["RELIANCE", "Reliance Industries Limited", "NSE", "INE002A01018"],
            ["BAD", "Bad Exchange", "NASDAQ", ""],
        ],
    )
    extra = _write_csv(
        tmp_path / "extra.csv",
        ["symbol", "company_name", "exchange", "isin"],
        [
            ["INFY", "Infosys Limited", "NSE", "INE009A01021"],
            ["TCS", "Tata Consultancy Services Limited", "NSE", "INE467B01029"],
        ],
    )
    out = tmp_path / "out" / "listings.csv"

    count = build_listings(seed, out, extra_paths=[extra])
    assert count == 3

    with out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [r["symbol"] for r in rows] == ["INFY", "RELIANCE", "TCS"]
    assert rows[0]["isin"] == "INE009A01021"
    assert rows[0]["exchange"] == "NSE"


def test_build_listings_rejects_missing_headers(tmp_path):
    bad = _write_csv(
        tmp_path / "bad.csv",
        ["ticker", "name"],
        [["INFY", "Infosys Limited"]],
    )
    with pytest.raises(ValueError, match="exchange"):
        build_listings(bad, tmp_path / "out.csv")


def test_build_listings_missing_seed_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_listings(tmp_path / "missing.csv", tmp_path / "out.csv")


def test_build_listings_cli_runs(tmp_path):
    seed = _write_csv(
        tmp_path / "seed.csv",
        ["symbol", "company_name", "exchange", "isin"],
        [["INFY", "Infosys Limited", "NSE", "INE009A01021"]],
    )
    out = tmp_path / "listings.csv"
    assert main(["--seed", str(seed), "--output", str(out)]) == 0
    assert out.is_file()


def test_repo_listings_csv_covers_eval_sets():
    listings_path = REPO_ROOT / "data" / "listings.csv"
    assert listings_path.is_file()

    with listings_path.open("r", encoding="utf-8", newline="") as handle:
        listings = list(csv.DictReader(handle))

    assert len(listings) >= 50
    symbols = {row["symbol"] for row in listings}

    expected_tickers: set[str] = set()
    for dataset in ("dev_set.csv", "golden_set.csv"):
        with (REPO_ROOT / "data" / dataset).open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                ticker = (row.get("expected_ticker") or "").strip()
                if ticker:
                    expected_tickers.add(ticker)

    assert expected_tickers <= symbols
