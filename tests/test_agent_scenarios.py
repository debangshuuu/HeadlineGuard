import pytest

from headlineguard.config import Settings
from headlineguard.llm import LLMError, LLMResponse
from headlineguard.models import (
    Decision,
    EntityFact,
    Review,
    VoteItem,
    VoteResult,
)
from datetime import datetime, timezone

from tests.test_agent_pipeline import (
    context,
    run_pipeline,
    install_successful_run,
    install_evidence_run,
)

from tests.test_agent_resolver import (
    lookup_response,
    make_response,
    make_tool_call,
    make_tool_result,
    verdict_response,
)

from tests.test_agent_revisions import (
    search_response,
    unresolved_response,
)


def assert_safe_hold(decision, reason_code):
    """Verify the invariant shared by all held decisions."""

    assert decision.status == "held"
    assert decision.reason_code == reason_code
    assert decision.paper_action is None
    assert decision.reason_text

def test_name_collision_requires_investigation(context):
    """An unrelated listed company must not be accepted."""

    def execute(name, args, step):
        if name == "lookup_listing":
            result = {
                "matches": [
                    {
                        "company_name": "Example Industries",
                        "symbol": "EXIND",
                        "exchange": "NSE",
                    }
                ]
            }

        elif name == "search_web":
            result = {
                "results": [
                    {
                        "title": "Example Foods ownership",
                        "url": "https://example.com/ownership",
                        "snippet": (
                            "Example Foods and Example "
                            "Industries are unrelated."
                        ),
                    }
                ]
            }

        else:
            result = {
                "url": "https://example.com/ownership",
                "text": (
                    "The fictional product belongs to "
                    "Example Foods, an unlisted company."
                ),
            }

        return make_tool_result(
            name,
            args,
            step,
            result,
        )

    context["toolbox"].call.side_effect = execute

    fake = context["install_llm"]([
        context["extraction_response"](
            primary_company_mention="Example",
            mention_kind="brand",
        ),
        make_response(
            make_tool_call(
                "lookup_listing",
                {"query": "Example"},
                "lookup-1",
            )
        ),
        make_response(
            make_tool_call(
                "search_web",
                {"query": "Example brand ownership"},
                "search-1",
            )
        ),
        make_response(
            make_tool_call(
                "fetch_article",
                {
                    "url": (
                        "https://example.com/ownership"
                    )
                },
                "fetch-1",
            )
        ),
        make_response(
            make_tool_call(
                "submit_verdict",
                {
                    "outcome": "unlisted",
                    "company_name": "Example Foods",
                    "link_verified": True,
                    "confidence": 0.95,
                    "rationale": (
                        "The ownership article identifies "
                        "an unrelated unlisted company."
                    ),
                    "evidence_urls": [
                        "https://example.com/ownership"
                    ],
                },
                "verdict-1",
            )
        ),
    ])

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "UNLISTED_COMPANY",
    )

    assert decision.verdict.company_name == (
        "Example Foods"
    )

    assert [
        record.tool
        for record in decision.tool_calls
    ] == [
        "lookup_listing",
        "search_web",
        "fetch_article",
    ]

    assert decision.llm_turns == 4

    assert "unrelated" in (
        fake.calls[3]["messages"][-1]["content"]
        or ""
    ).lower() or (
        "Example Foods"
        in fake.calls[3]["messages"][-1]["content"]
    )

    context["voting"].assert_not_called()

def test_pipeline_recovers_from_tool_error(context):
    original_execute = (
        context["toolbox"].call.side_effect
    )

    def execute(name, args, step):
        if name == "memory_lookup":
            return make_tool_result(
                name,
                args,
                step,
                {"error": "Simulated tool failure"},
                ok=False,
            )

        return original_execute(
            name,
            args,
            step,
        )

    context["toolbox"].call.side_effect = execute

    context["install_llm"]([
        context["extraction_response"](),
        make_response(
            make_tool_call(
                "memory_lookup",
                {"name": "Example Technologies"},
                "memory-1",
            )
        ),
        lookup_response(),
        verdict_response(),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"

    assert len(decision.tool_calls) == 2

    assert decision.tool_calls[0].ok is False
    assert decision.tool_calls[1].ok is True

    assert decision.llm_turns == 3

def test_pipeline_repairs_malformed_extraction(context):
    fake = context["install_llm"]([
        LLMResponse(
            content="invalid extraction JSON"
        ),
        context["extraction_response"](),
        lookup_response(),
        verdict_response(),
    ])

    decision = run_pipeline(context)

    assert decision.status == "signal"
    assert decision.extraction is not None

    assert len(fake.calls) == 4
    assert decision.llm_turns == 2

def test_pipeline_budget_exhaustion_is_held(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        unresolved_response(),
    ])

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "TOOL_BUDGET_EXHAUSTED",
    )

    assert len(decision.tool_calls) == 1
    assert decision.llm_turns == 2

    assert fake.calls[2]["tool_choice"] == {
        "type": "function",
        "function": {
            "name": "submit_verdict",
        },
    }

    context["reviewer"].assert_not_called()
    context["voting"].assert_not_called()

def test_partial_trace_survives_agent_failure(context):
    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        LLMError("Simulated provider outage"),
    ])

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "AGENT_ERROR",
    )

    assert len(decision.tool_calls) == 1

    assert decision.tool_calls[0].tool == (
        "lookup_listing"
    )

    assert decision.tool_calls[0].ok is True

    assert decision.llm_turns == 1

def test_pipeline_sentiment_disagreement_is_held(context):
    install_successful_run(context)

    context["voting"].return_value = VoteResult(
        label=None,
        agree=1,
        total=3,
        votes=[
            VoteItem(
                model="voter-a",
                label="positive",
            ),
            VoteItem(
                model="voter-b",
                label="negative",
            ),
            VoteItem(
                model="voter-c",
                label="neutral",
            ),
        ],
        needs_review=True,
    )

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "NO_VOTE_MAJORITY",
    )

@pytest.mark.parametrize(
    "agree,total",
    [
        (1, 3),
        (0, 3),
        (4, 3),
        (0, 0),
    ],
)
def test_invalid_vote_counts_are_rejected(
    context,
    agree,
    total,
):
    install_successful_run(context)

    original = context["voting"].return_value

    context["voting"].return_value = (
        original.model_copy(
            update={
                "agree": agree,
                "total": total,
                "needs_review": False,
            }
        )
    )

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "NO_VOTE_MAJORITY",
    )

def test_previous_memory_is_supplied_to_agent(context):
    fact = EntityFact(
        company_name="Example Technologies",
        listed=True,
        ticker="EXAMPLE",
        exchange="NSE",
        business_summary="Fictional technology company.",
        evidence_urls=[
            "https://example.com/company"
        ],
        verified_at=datetime.now(timezone.utc),
    )

    context["memory"].lookup.return_value = [
        fact
    ]

    fake = install_successful_run(context)

    decision = run_pipeline(context)

    assert decision.status == "signal"

    initial_agent_message = (
        fake.calls[1]["messages"][1]["content"]
    )

    assert "Previously verified facts" in (
        initial_agent_message
    )

    assert "Fictional technology company" in (
        initial_agent_message
    )

    context["memory"].lookup.assert_called_once_with(
        "Example Technologies"
    )

def test_low_confidence_prevents_memory_write(context):
    context["install_llm"]([
        context["extraction_response"](),
        lookup_response(),
        search_response(),
        verdict_response(
            confidence=0.5,
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "LOW_CONFIDENCE",
    )

    context["memory"].remember.assert_not_called()
    context["voting"].assert_not_called()

def test_verified_identity_memory_is_independent_of_sentiment(
    context,
):
    install_evidence_run(context)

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

    assert_safe_hold(
        decision,
        "NON_DIRECTIONAL",
    )

    context["memory"].remember.assert_called_once()

def test_missing_listing_prevents_final_signal(context):
    install_successful_run(context)

    context["listings"].exists.return_value = False

    decision = run_pipeline(context)

    assert_safe_hold(
        decision,
        "TICKER_NOT_IN_LISTINGS",
    )

    context["voting"].assert_not_called()
    context["memory"].remember.assert_not_called()

def test_decision_json_roundtrip(context):
    install_successful_run(context)

    original = run_pipeline(context)

    serialized = original.model_dump_json()

    restored = Decision.model_validate_json(
        serialized
    )

    assert restored == original

def test_inconsistent_individual_votes_prevent_signal(
    context,
):
    install_successful_run(context)

    context["voting"].return_value = VoteResult(
        label="positive",
        agree=2,
        total=3,
        votes=[
            VoteItem(
                model="model-a",
                label="negative",
            ),
            VoteItem(
                model="model-b",
                label="negative",
            ),
            VoteItem(
                model="model-c",
                label="negative",
            ),
        ],
        needs_review=False,
    )

    decision = run_pipeline(context)

    assert decision.status == "held"
    assert decision.reason_code == "NO_VOTE_MAJORITY"
    assert decision.paper_action is None

def test_reviewer_disabled_prevents_signal(context):
    install_successful_run(context)

    decision = run_pipeline(
        context,
        use_reviewer=False,
    )

    assert decision.status == "held"
    assert decision.reason_code == "REVIEWER_DISABLED"
    assert decision.paper_action is None
    assert decision.review is None