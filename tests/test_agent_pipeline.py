
import json

from unittest.mock import Mock

import pytest

from headlineguard.agent import pipeline
from headlineguard.llm import (
    LLMError,
    LLMResponse,
)
from headlineguard.models import (
    ListingMatch,
    Review,
    VoteItem,
    VoteResult,
)
from tests.fakes import FakeLLMClient
from tests.test_agent_resolver import (
    make_context,
    lookup_response,
    make_response,
    make_tool_call,
    verdict_response,
)
from tests.test_agent_revisions import (
    search_response,
    unresolved_response,
)


@pytest.fixture
def context(monkeypatch):
    """Prepare a complete offline pipeline environment."""

    base = make_context()

    toolbox = base["toolbox"]

    memory = Mock()
    memory.lookup.return_value = []

    toolbox.memory = memory

    listings = Mock()

    listings.exists.return_value = True
    listings.name_matches.return_value = True

    listings.get.return_value = ListingMatch(
        symbol="EXAMPLE",
        company_name="Example Technologies",
        exchange="NSE",
        score=100,
    )

    toolbox.listings = listings

    reviewer = Mock(
        return_value=Review(verdict="pass")
    )

    voting = Mock(
        return_value=VoteResult(
            label="positive",
            agree=2,
            total=3,
            votes=[
                VoteItem(
                    model="voter-a",
                    label="positive",
                ),
                VoteItem(
                    model="voter-b",
                    label="positive",
                ),
                VoteItem(
                    model="voter-c",
                    label="negative",
                ),
            ],
            needs_review=False,
        )
    )

    real_reviewer = pipeline._review_verdict
    real_voting = pipeline.vote_sentiment

    monkeypatch.setattr(
        pipeline,
        "_review_verdict",
        reviewer,
    )

    monkeypatch.setattr(
        pipeline,
        "vote_sentiment",
        voting,
    )

    def install_llm(responses):
        fake = FakeLLMClient(responses)

        monkeypatch.setattr(
            pipeline,
            "LLMClient",
            lambda **kwargs: fake,
        )

        return fake

    def extraction_response(**updates):
        data = base["extraction"].model_dump(
            mode="json"
        )

        data.update(updates)

        return LLMResponse(
            content=json.dumps(data)
        )

    return {
        "headline": base["headline"],
        "settings": base["settings"],
        "toolbox": toolbox,
        "memory": memory,
        "listings": listings,
        "reviewer": reviewer,
        "voting": voting,
        "real_reviewer": real_reviewer,
        "real_voting": real_voting,
        "install_llm": install_llm,
        "extraction_response": extraction_response,
    }


def run_pipeline(context, **kwargs):
    return pipeline.process_headline(
        headline=context["headline"],
        settings=context["settings"],
        toolbox=context["toolbox"],
        memory=context["memory"],
        **kwargs,
    )


def install_successful_run(context):
    return context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
    ])


def install_evidence_run(context):
    return context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        search_response(),
        verdict_response(
            evidence_urls=[
                "https://example.com/news"
            ]
        ),
    ])

def test_complete_successful_pipeline(context):
    install_successful_run(context)

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"

    assert decision.extraction is not None
    assert decision.verdict is not None
    assert decision.review is not None
    assert decision.vote is not None

    assert decision.verdict.ticker == "EXAMPLE"
    assert decision.review_rounds == 1
    assert decision.llm_turns == 2
    assert len(decision.tool_calls) == 1

    context["toolbox"].begin_run.assert_called_once_with(
        context["headline"]
    )


def test_no_primary_entity_stops_pipeline(context):
    context["install_llm"]([
        context["extraction_response"](
            primary_company_mention=None
        )
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "NO_COMPANY"
    assert decision.paper_action is None

    context["toolbox"].begin_run.assert_not_called()
    context["memory"].lookup.assert_not_called()
    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()


def test_extraction_error_is_held(context):
    context["install_llm"]([
        LLMResponse(content="not valid JSON"),
        LLMResponse(content="still not valid JSON"),
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "EXTRACTION_ERROR"
    assert decision.paper_action is None


def test_agent_error_is_held(context):
    context["install_llm"]([
        context["extraction_response"](),
        LLMError("Simulated provider failure"),
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "AGENT_ERROR"
    assert decision.paper_action is None

    assert decision.extraction is not None


def test_reviewer_error_is_held(context):
    install_successful_run(context)

    context["reviewer"].side_effect = RuntimeError(
        "Reviewer unavailable"
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "REVIEWER_ERROR"
    assert decision.paper_action is None

    context["voting"].assert_not_called()


def test_failed_review_then_successful_revision(context):
    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
        search_response(),
        verdict_response(
            call_id="revised-verdict",
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    context["reviewer"].side_effect = [
        Review(
            verdict="fail",
            issues=["More evidence needed"],
            fix="Search for supporting evidence",
        ),
        Review(verdict="pass"),
    ]

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"
    assert decision.review_rounds == 2
    assert decision.llm_turns == 4

    assert len(decision.tool_calls) == 2

    assert decision.verdict.evidence_urls == [
        "https://example.com/news"
    ]

    context["toolbox"].begin_run.assert_called_once()


def test_repeated_review_failure_is_held(context):
    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
        verdict_response("revision-1"),
        verdict_response("revision-2"),
    ])

    context["reviewer"].return_value = Review(
        verdict="fail",
        issues=["Unsupported relationship"],
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "REVIEW_FAILED"
    assert decision.paper_action is None

    assert decision.review_rounds == 3
    assert context["reviewer"].call_count == 3

    context["voting"].assert_not_called()
    context["memory"].remember.assert_not_called()


def test_ambiguous_entity_skips_review_and_voting(context):
    context["install_llm"]([
        context["extraction_response"](),
        make_response(
            make_tool_call(
                "submit_verdict",
                {
                    "outcome": "ambiguous",
                    "confidence": 0.4,
                    "rationale": "Several plausible entities",
                },
                "ambiguous-verdict",
            )
        ),
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "AMBIGUOUS_ENTITY"

    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()

def test_reviewer_disabled_configuration(context):
    install_successful_run(context)

    decision = run_pipeline(
        context,
        use_reviewer=False,
    )

    assert decision.status == "held"
    assert decision.reason_code == "REVIEWER_DISABLED"
    assert decision.paper_action is None

    assert decision.review is None
    assert decision.review_rounds == 0
    assert decision.config["use_reviewer"] is False

    # Sentiment remains available for evaluation.
    assert decision.vote is not None

    context["voting"].assert_called_once()
    context["reviewer"].assert_not_called()
    context["memory"].remember.assert_not_called()

def test_single_voter_configuration(
    context,
    monkeypatch,
):
    fake = install_successful_run(context)

    single_voting = Mock(
        return_value=VoteResult(
            label="positive",
            agree=1,
            total=1,
            votes=[
                VoteItem(
                    model="voter-a",
                    label="positive",
                )
            ],
            needs_review=False,
        )
    )

    monkeypatch.setattr(
        pipeline,
        "_single_vote",
        single_voting,
    )

    decision = run_pipeline(
        context,
        use_voting=False,
    )

    assert decision.status == "signal"
    assert decision.config["use_voting"] is False

    single_voting.assert_called_once_with(
        context["headline"],
        context["settings"],
        fake,
    )

    context["voting"].assert_not_called()

def test_exchange_mismatch_prevents_signal(context):
    install_successful_run(context)

    context["listings"].get.return_value = ListingMatch(
        symbol="EXAMPLE",
        company_name="Example Technologies",
        exchange="BSE",
        score=100,
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "TICKER_MISMATCH"
    assert decision.paper_action is None

    context["voting"].assert_not_called()


def test_verified_fact_is_remembered(context):
    install_evidence_run(context)

    decision = run_pipeline(context)

    assert decision.status == "signal"

    context["memory"].remember.assert_called_once()

    fact = context["memory"].remember.call_args.args[0]

    assert fact.company_name == "Example Technologies"
    assert fact.listed is True
    assert fact.ticker == "EXAMPLE"

    assert fact.evidence_urls == [
        "https://example.com/news"
    ]


def test_missing_evidence_prevents_memory_write(context):
    install_successful_run(context)

    run_pipeline(context)

    context["memory"].remember.assert_not_called()


def test_unreviewed_fact_is_not_remembered(context):
    install_evidence_run(context)

    run_pipeline(
        context,
        use_reviewer=False,
    )

    context["memory"].remember.assert_not_called()


def test_neutral_sentiment_is_held(context):
    install_successful_run(context)

    context["voting"].return_value = VoteResult(
        label="neutral",
        agree=3,
        total=3,
        votes=[
            VoteItem(model="a", label="neutral"),
            VoteItem(model="b", label="neutral"),
            VoteItem(model="c", label="neutral"),
        ],
        needs_review=False,
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "NON_DIRECTIONAL"
    assert decision.paper_action is None


def test_pipeline_emits_complete_event_sequence(context):
    install_successful_run(context)

    events = []

    run_pipeline(
        context,
        on_event=events.append,
    )

    assert [
        event.type
        for event in events
    ] == [
        "extraction",
        "tool_call",
        "tool_result",
        "verdict",
        "review",
        "vote",
        "decision",
    ]


def test_failing_event_callback_does_not_crash(context):
    install_successful_run(context)

    def broken_callback(event):
        raise RuntimeError("UI unavailable")

    decision = run_pipeline(
        context,
        on_event=broken_callback,
    )

    assert decision.status == "signal"


def test_configuration_does_not_expose_api_key(context):
    install_successful_run(context)

    context["settings"].openrouter_api_key = (
        "fake-secret-for-test"
    )

    decision = run_pipeline(context)

    assert "openrouter_api_key" not in decision.config

    assert (
        "fake-secret-for-test"
        not in decision.model_dump_json()
    )


def test_memory_failure_is_held(context):
    install_evidence_run(context)

    context["memory"].remember.side_effect = RuntimeError(
        "Database unavailable"
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "AGENT_ERROR"
    assert decision.paper_action is None


def test_decision_metadata(context):
    install_successful_run(context)

    decision = run_pipeline(context)

    assert decision.id == (
        f"{context['headline'].id}-{decision.run_id}"
    )

    assert len(decision.run_id) == 8
    assert decision.latency_ms >= 0
    assert decision.created_at.utcoffset() is not None

def configure_verification_models(context):
    context["settings"] = (
        context["settings"].model_copy(
            update={
                "reviewer_model": "test/reviewer",
                "voter_models": [
                    "provider-a/model",
                    "provider-b/model",
                    "provider-c/model",
                ],
            }
        )
    )


def reviewer_pass_response():
    return LLMResponse(
        content=json.dumps({
            "verdict": "pass",
            "issues": [],
            "fix": "",
        })
    )


def sentiment_response(label):
    return LLMResponse(
        content=json.dumps({
            "label": label,
        })
    )

def test_pipeline_uses_actual_reviewer(
    context,
    monkeypatch,
):
    configure_verification_models(context)

    monkeypatch.setattr(
        pipeline,
        "_review_verdict",
        context["real_reviewer"],
    )

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        search_response(),
        verdict_response(
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
        reviewer_pass_response(),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"

    assert decision.review is not None
    assert decision.review.verdict == "pass"
    assert decision.review_rounds == 1

    assert len(fake.calls) == 5

    assert fake.calls[4]["model"] == (
        "test/reviewer"
    )

    context["reviewer"].assert_not_called()

def test_pipeline_uses_actual_voting(
    context,
    monkeypatch,
):
    configure_verification_models(context)

    monkeypatch.setattr(
        pipeline,
        "vote_sentiment",
        context["real_voting"],
    )

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
        sentiment_response("positive"),
        sentiment_response("positive"),
        sentiment_response("negative"),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"

    assert decision.vote is not None
    assert decision.vote.label == "positive"
    assert decision.vote.agree == 2
    assert decision.vote.total == 3
    assert decision.vote.needs_review is False

    assert [
        call["model"]
        for call in fake.calls[3:]
    ] == context["settings"].voter_models

    context["voting"].assert_not_called()

def test_pipeline_uses_actual_single_voter(context):
    configure_verification_models(context)

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
        sentiment_response("positive"),
    ])

    decision = run_pipeline(
        context,
        use_voting=False,
    )

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"

    assert decision.vote is not None
    assert decision.vote.total == 1
    assert decision.vote.agree == 1
    assert decision.vote.label == "positive"

    assert len(decision.vote.votes) == 1

    assert len(fake.calls) == 4

    assert fake.calls[3]["model"] == (
        context["settings"].voter_models[0]
    )

    context["voting"].assert_not_called()

def test_pipeline_integrates_actual_verification(
    context,
    monkeypatch,
):
    configure_verification_models(context)

    monkeypatch.setattr(
        pipeline,
        "_review_verdict",
        context["real_reviewer"],
    )

    monkeypatch.setattr(
        pipeline,
        "vote_sentiment",
        context["real_voting"],
    )

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        search_response(),
        verdict_response(
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
        reviewer_pass_response(),
        sentiment_response("positive"),
        sentiment_response("positive"),
        sentiment_response("negative"),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.reason_code == "SIGNAL_OK"

    assert decision.review.verdict == "pass"
    assert decision.vote.agree == 2
    assert decision.vote.total == 3

    assert decision.review_rounds == 1
    assert decision.llm_turns == 3

    assert len(decision.tool_calls) == 2
    assert len(fake.calls) == 8

    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()

    context["memory"].remember.assert_called_once()

def test_actual_reviewer_triggers_evidence_revision(
    context,
    monkeypatch,
):
    configure_verification_models(context)

    monkeypatch.setattr(
        pipeline,
        "_review_verdict",
        context["real_reviewer"],
    )

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
        search_response(),
        verdict_response(
            call_id="revised-verdict",
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
        reviewer_pass_response(),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"

    assert decision.review_rounds == 2
    assert decision.review.verdict == "pass"

    assert decision.verdict.evidence_urls == [
        "https://example.com/news"
    ]

    assert decision.llm_turns == 4
    assert len(decision.tool_calls) == 2

    assert len(fake.calls) == 6

    assert "reviewer rejected" in (
        fake.calls[3]["messages"][-1]["content"]
    )

    context["reviewer"].assert_not_called()

def test_pipeline_reports_turn_limit_exhaustion(
    context,
):
    context["settings"] = (
        context["settings"].model_copy(
            update={
                "max_agent_turns": 2,
                "max_tool_calls": 4,
            }
        )
    )

    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        LLMResponse(
            content="Additional investigation required."
        ),
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "TURN_LIMIT_EXHAUSTED"
    assert decision.paper_action is None

    assert decision.llm_turns == 2
    assert len(decision.tool_calls) == 1

    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()


def test_pipeline_reports_tool_budget_exhaustion(
    context,
):
    context["settings"] = (
        context["settings"].model_copy(
            update={
                "max_agent_turns": 4,
                "max_tool_calls": 1,
            }
        )
    )

    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        unresolved_response(),
    ])

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "TOOL_BUDGET_EXHAUSTED"
    assert decision.paper_action is None

    assert decision.llm_turns == 2
    assert len(decision.tool_calls) == 1

    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()
