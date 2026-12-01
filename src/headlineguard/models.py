
from datetime import datetime
from hashlib import sha1
from typing import Literal

from pydantic import BaseModel, Field


# Allowed values used throughout the application

Outcome = Literal[
    "resolved",
    "unlisted",
    "ambiguous",
    "not_a_company",
    "unresolved",
]

Sentiment = Literal[
    "positive",
    "negative",
    "neutral",
    "mixed",
    "unclear",
]

Status = Literal["signal", "held"]


# Input and extraction models

class Headline(BaseModel):
    """A news headline received by the agent."""

    id: str
    title: str
    summary: str | None = None
    link: str | None = None
    source: str = "manual"
    published: datetime | None = None


class Extraction(BaseModel):
    """Information extracted from a headline by the LLM."""

    primary_company_mention: str | None
    mention_kind: Literal[
        "company", "brand", "person", "product", "other"
    ] = "company"
    other_mentions: list[str] = Field(default_factory=list)
    topic: str
    sentiment_hint: Sentiment = "unclear"
    extraction_confidence: float = Field(ge=0, le=1)


# Agent execution models

class ToolCallRecord(BaseModel):
    """A record of an individual tool execution."""

    step: int
    tool: str
    args: dict
    ok: bool
    result_summary: str
    duration_ms: int
    cache_hit: bool = False


class Verdict(BaseModel):
    """The agent's proposed company resolution."""

    outcome: Outcome
    company_name: str | None = None
    ticker: str | None = None
    exchange: Literal["NSE", "BSE"] | None = None
    link_verified: bool = False
    confidence: float = Field(ge=0, le=1)
    rationale: str
    evidence_urls: list[str] = Field(default_factory=list)


# Verification models

class Review(BaseModel):
    """The independent reviewer's assessment."""

    verdict: Literal["pass", "fail"]
    issues: list[str] = Field(default_factory=list)
    fix: str = ""


class VoteItem(BaseModel):
    """A sentiment classification from one model."""

    model: str
    label: Sentiment | None = None
    error: str | None = None


class VoteResult(BaseModel):
    """The combined sentiment voting result."""

    label: Sentiment | None
    agree: int
    total: int
    votes: list[VoteItem]
    needs_review: bool


class HumanReview(BaseModel):
    """A human annotation on a held decision."""

    action: Literal["approve", "reject"]
    note: str = ""
    at: datetime


# Final output model

class Decision(BaseModel):
    """The complete result of processing a headline."""

    id: str
    run_id: str
    headline: Headline

    extraction: Extraction | None = None
    verdict: Verdict | None = None
    review: Review | None = None
    review_rounds: int = 0
    vote: VoteResult | None = None

    status: Status
    reason_code: str
    reason_text: str
    paper_action: Literal["BUY", "SELL"] | None = None

    tool_calls: list[ToolCallRecord] = Field(
        default_factory=list
    )

    llm_turns: int = 0
    latency_ms: int = 0
    created_at: datetime

    config: dict = Field(default_factory=dict)
    human_review: HumanReview | None = None


class Event(BaseModel):
    """An execution update emitted to the user interface."""

    type: str
    data: dict = Field(default_factory=dict)


# External tool models

class ListingMatch(BaseModel):
    """A potential stock exchange listing match."""

    symbol: str
    company_name: str
    exchange: Literal["NSE", "BSE"]
    isin: str | None = None
    score: float = Field(ge=0, le=100)


class SearchResult(BaseModel):
    """An individual web search result."""

    title: str
    url: str
    snippet: str


class ArticleResult(BaseModel):
    """The result of attempting to retrieve an article."""

    url: str
    ok: bool
    title: str = ""
    text: str = ""
    error: str | None = None


class EntityFact(BaseModel):
    """A previously verified fact about a company."""

    company_name: str
    listed: bool
    ticker: str | None = None
    exchange: Literal["NSE", "BSE"] | None = None
    business_summary: str
    evidence_urls: list[str] = Field(default_factory=list)
    verified_at: datetime


# Helper functions

def make_headline(
    title: str,
    summary: str | None = None,
    link: str | None = None,
    source: str = "manual",
    published: datetime | None = None,
) -> Headline:
    """Create a headline with a deterministic identifier."""

    raw = title + (link or "")
    headline_id = sha1(raw.encode("utf-8")).hexdigest()[:12]

    return Headline(
        id=headline_id,
        title=title,
        summary=summary,
        link=link,
        source=source,
        published=published,
    )
