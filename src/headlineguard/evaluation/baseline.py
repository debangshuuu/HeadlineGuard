"""Simple keyword baseline for headline-tone evaluation."""

import re

from headlineguard.models import Sentiment


_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)

_POSITIVE_WORDS = {
    "beat",
    "beats",
    "boost",
    "boosted",
    "boosts",
    "exceed",
    "exceeded",
    "excellent",
    "favorable",
    "gain",
    "gained",
    "gains",
    "grew",
    "growth",
    "higher",
    "improve",
    "improved",
    "improves",
    "increase",
    "increased",
    "increases",
    "positive",
    "rallied",
    "rallies",
    "rally",
    "rise",
    "rises",
    "rose",
    "strong",
    "stronger",
    "surge",
    "surged",
    "surges",
    "up",
    "win",
    "wins",
    "won",
}

_NEGATIVE_WORDS = {
    "breach",
    "breaches",
    "breached",
    "cut",
    "cuts",
    "decline",
    "declined",
    "declines",
    "delay",
    "delayed",
    "delays",
    "down",
    "drop",
    "dropped",
    "drops",
    "fall",
    "falls",
    "fell",
    "fraud",
    "layoff",
    "layoffs",
    "lower",
    "loss",
    "losses",
    "miss",
    "missed",
    "misses",
    "negative",
    "penalty",
    "poor",
    "reduce",
    "reduced",
    "reduces",
    "slump",
    "slumped",
    "slumps",
    "weak",
    "weaker",
}

_NEUTRAL_WORDS = {
    "maintain",
    "maintained",
    "maintains",
    "stable",
    "steady",
    "unchanged",
}


def keyword_baseline(
    headline: str | None,
    summary: str | None = None,
) -> Sentiment:
    """Classify headline tone using a small, deterministic word list.

    The summary is included because the golden set's target is the tone of
    the headline and summary together. When no known sentiment terms appear,
    the baseline returns ``unclear`` rather than guessing neutral.
    """

    text = " ".join(
        value
        for value in (headline, summary)
        if isinstance(value, str)
    ).casefold()
    words = set(_WORD_RE.findall(text))

    has_positive = bool(words & _POSITIVE_WORDS)
    has_negative = bool(words & _NEGATIVE_WORDS)

    if has_positive and has_negative:
        return "mixed"
    if has_positive:
        return "positive"
    if has_negative:
        return "negative"
    if words & _NEUTRAL_WORDS:
        return "neutral"
    return "unclear"
