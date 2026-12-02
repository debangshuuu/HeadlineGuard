"""Tests for headlineguard.tools.listings."""

import csv

import pytest

from headlineguard.tools.listings import (
    ListingIndex,
    lookup_listing,
    normalize_company_name,
)

SAMPLE_ROWS = [
    ("RELIANCE", "Reliance Industries Limited", "NSE", "INE002A01018"),
    ("RELIANCE", "Reliance Industries Limited", "BSE", "INE002A01018"),
    ("INFY", "Infosys Limited", "NSE", "INE009A01021"),
    ("MARUTI", "Maruti Suzuki India Limited", "NSE", "INE585B01010"),
    ("LT", "Larsen & Toubro Limited", "NSE", "INE018A01030"),
    ("PARLEIND", "Parle Industries Limited", "BSE", "INE272G01014"),
    ("TCS", "Tata Consultancy Services Limited", "NSE", "INE467B01029"),
    ("TATAMOTORS", "Tata Motors Limited", "NSE", "INE155A01022"),
]


@pytest.fixture
def listings_csv(tmp_path):
    path = tmp_path / "listings.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "company_name", "exchange", "isin"])
        writer.writerows(SAMPLE_ROWS)
    return path


def test_normalize_company_name_strips_suffixes_and_punctuation():
    assert normalize_company_name("Maruti Suzuki India Limited") == "maruti suzuki"
    assert normalize_company_name("Larsen & Toubro Ltd.") == "larsen and toubro"
    assert normalize_company_name("Parle Agro Private Limited") == "parle agro"


def test_lookup_by_exact_symbol_prefers_nse_over_bse(listings_csv):
    matches = lookup_listing("reliance", listings_path=listings_csv)
    assert len(matches) >= 2
    assert matches[0].symbol == "RELIANCE"
    assert matches[0].exchange == "NSE"
    assert matches[0].score == 100.0
    assert matches[1].exchange == "BSE"


def test_lookup_by_company_name_without_suffixes(listings_csv):
    matches = lookup_listing("Maruti Suzuki", listings_path=listings_csv)
    assert matches[0].symbol == "MARUTI"
    assert matches[0].company_name == "Maruti Suzuki India Limited"
    assert matches[0].score >= 98.0


def test_lookup_handles_ampersand_and_fuzzy_typos(listings_csv):
    lt_matches = lookup_listing("Larsen and Toubro", listings_path=listings_csv)
    assert lt_matches[0].symbol == "LT"

    typo_matches = lookup_listing("Relince Industres", listings_path=listings_csv)
    assert typo_matches[0].symbol == "RELIANCE"
    assert typo_matches[0].score >= 70.0


def test_lookup_finds_partial_brand_collision_candidates(listings_csv):
    matches = lookup_listing("Parle", listings_path=listings_csv)
    assert matches[0].symbol == "PARLEIND"
    assert matches[0].company_name == "Parle Industries Limited"


def test_lookup_returns_empty_for_blank_or_unrelated_queries(listings_csv):
    assert lookup_listing("   ", listings_path=listings_csv) == []
    assert lookup_listing("Reliance", listings_path=listings_csv, limit=0) == []
    assert lookup_listing("Xyzqwert Nonexistent", listings_path=listings_csv) == []


def test_lookup_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        lookup_listing("Infosys", listings_path=tmp_path / "missing.csv")


def test_listing_index_deduplicates_and_respects_limit(tmp_path):
    path = tmp_path / "dups.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "company_name", "exchange", "isin"])
        writer.writerow(["INFY", "Infosys Limited", "NSE", "INE009A01021"])
        writer.writerow(["INFY", "Infosys Limited", "NSE", "INE009A01021"])
        writer.writerow(["TCS", "Tata Consultancy Services Limited", "NSE", ""])
        writer.writerow(["INVALID", "Bad Exchange", "NASDAQ", ""])

    index = ListingIndex.from_csv(path)
    matches = index.search("Infosys", limit=1)
    assert len(matches) == 1
    assert matches[0].symbol == "INFY"
