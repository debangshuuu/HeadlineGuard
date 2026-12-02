import pytest

from headlineguard.evaluation.baseline import keyword_baseline


@pytest.mark.parametrize(
    "headline, summary, expected",
    [
        (
            "A favorable review praises the film",
            None,
            "positive",
        ),
        (
            "Company cuts jobs after losses widen",
            None,
            "negative",
        ),
        (
            "Profit rises while guidance is cut",
            "Revenue increased, but costs also rose.",
            "mixed",
        ),
        (
            "RBI keeps the repo rate unchanged",
            None,
            "neutral",
        ),
        (
            "Markets remain volatile amid uncertainty",
            None,
            "unclear",
        ),
    ],
)
def test_keyword_baseline_classifies_headline_tone(
    headline,
    summary,
    expected,
):
    assert keyword_baseline(headline, summary) == expected


def test_summary_is_used_when_headline_has_no_sentiment_keyword():
    assert keyword_baseline(
        "Company announces a new plan",
        "The project received excellent reviews.",
    ) == "positive"


@pytest.mark.parametrize("headline", [None, "", "   "])
def test_missing_or_blank_text_returns_unclear(headline):
    assert keyword_baseline(headline) == "unclear"


def test_matching_is_case_insensitive_and_word_based():
    assert keyword_baseline("Shares RISE after results") == "positive"
    assert keyword_baseline("The company supplies new equipment") == "unclear"
