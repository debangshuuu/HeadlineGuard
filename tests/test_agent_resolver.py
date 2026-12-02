
import json

from unittest.mock import Mock

import pytest

from headlineguard.agent.resolver import (
    resolve,
    submit_verdict_schema,
)
from headlineguard.config import Settings
from headlineguard.llm import (
    LLMResponse,
    ToolCall,
)
from headlineguard.models import (
    Extraction,
    ToolCallRecord,
    Verdict,
    make_headline,
)
from tests.fakes import FakeLLMClient


def make_tool_call(
    name,
    arguments,
    call_id="call-1",
):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=arguments,
    )


def make_response(*calls):
    return LLMResponse(
        tool_calls=list(calls)
    )


def make_verdict(**overrides):
    data = {
        "outcome": "resolved",
        "company_name": "Example Technologies",
        "ticker": "EXAMPLE",
        "exchange": "NSE",
        "link_verified": True,
        "confidence": 0.95,
        "rationale": "Matching company in test fixture.",
        "evidence_urls": [],
    }

    data.update(overrides)

    return Verdict(**data).model_dump(
        mode="json"
    )


def make_unresolved_verdict():
    return Verdict(
        outcome="unresolved",
        confidence=0.2,
        rationale="Insufficient evidence.",
    ).model_dump(mode="json")


def make_tool_result(
    name,
    args,
    step,
    result,
    ok=True,
):
    record = ToolCallRecord(
        step=step,
        tool=name,
        args=args,
        ok=ok,
        result_summary=json.dumps(result),
        duration_ms=1,
    )

    return result, record


def make_context():
    """Create a reusable fictional investigation context."""

    toolbox = Mock()

    toolbox.schemas.return_value = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Test tool: {name}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        parameter: {
                            "type": "string"
                        }
                    },
                    "required": [parameter],
                },
            },
        }
        for name, parameter in [
            ("lookup_listing", "query"),
            ("memory_lookup", "name"),
            ("search_web", "query"),
            ("fetch_article", "url"),
        ]
    ]

    def execute(name, args, step):
        if name == "lookup_listing":
            result = {
                "matches": [
                    {
                        "symbol": "EXAMPLE",
                        "company_name": (
                            "Example Technologies"
                        ),
                        "exchange": "NSE",
                    }
                ]
            }

        elif name == "search_web":
            result = {
                "results": [
                    {
                        "title": "Example Technologies",
                        "url": "https://example.com/news",
                        "snippet": "Fictional test evidence.",
                    }
                ]
            }

        else:
            result = {"results": []}

        return make_tool_result(
            name,
            args,
            step,
            result,
        )

    toolbox.call.side_effect = execute

    return {
        "headline": make_headline(
            "Example Technologies reports strong earnings"
        ),
        "extraction": Extraction(
            primary_company_mention="Example Technologies",
            mention_kind="company",
            topic="Quarterly earnings",
            sentiment_hint="positive",
            extraction_confidence=0.95,
        ),
        "toolbox": toolbox,
        "memory_note": None,
        "settings": Settings(
            _env_file=None,
            agent_model="test/agent",
            max_agent_turns=5,
            max_tool_calls=4,
        ),
    }


@pytest.fixture
def context():
    return make_context()


def lookup_response(call_id="lookup-1"):
    return make_response(
        make_tool_call(
            "lookup_listing",
            {"query": "Example Technologies"},
            call_id,
        )
    )


def verdict_response(
    call_id="verdict-1",
    **overrides,
):
    return make_response(
        make_tool_call(
            "submit_verdict",
            make_verdict(**overrides),
            call_id,
        )
    )

def test_submit_verdict_schema():
    schema = submit_verdict_schema()

    assert schema["type"] == "function"
    assert schema["function"]["name"] == "submit_verdict"

    properties = schema["function"]["parameters"][
        "properties"
    ]

    assert "outcome" in properties
    assert "ticker" in properties
    assert "confidence" in properties


def test_clear_company_resolution(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.verdict.ticker == "EXAMPLE"
    assert result.llm_turns == 2
    assert len(result.tool_calls) == 1
    assert result.budget_exhausted is False

    context["toolbox"].call.assert_called_once_with(
        "lookup_listing",
        {"query": "Example Technologies"},
        1,
    )


def test_model_receives_tool_result(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(),
    ])

    resolve(**context, llm=fake)

    second_turn_messages = fake.calls[1]["messages"]

    tool_message = second_turn_messages[-1]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "lookup-1"
    assert "EXAMPLE" in tool_message["content"]
    assert "untrusted='true'" in tool_message["content"]


def test_model_can_choose_multiple_tools(context):
    fake = FakeLLMClient([
        lookup_response(),
        make_response(
            make_tool_call(
                "search_web",
                {"query": "Example Technologies earnings"},
                "search-1",
            )
        ),
        verdict_response(
            evidence_urls=["https://example.com/news"]
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.llm_turns == 3

    assert [
        record.tool
        for record in result.tool_calls
    ] == [
        "lookup_listing",
        "search_web",
    ]

    assert (
        "https://example.com/news"
        in result.state.observed_urls
    )


def test_duplicate_calls_are_blocked(context):
    fake = FakeLLMClient([
        lookup_response("lookup-1"),
        lookup_response("lookup-2"),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.state.tools_used == 1
    assert context["toolbox"].call.call_count == 1
    assert result.llm_turns == 3

    assert "Duplicate call" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_tool_error_does_not_end_investigation(context):
    def failed_tool(name, args, step):
        return make_tool_result(
            name,
            args,
            step,
            {"error": "Simulated network failure"},
            ok=False,
        )

    context["toolbox"].call.side_effect = failed_tool

    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "search_web",
                {"query": "Example Technologies"},
                "search-1",
            )
        ),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_unresolved_verdict(),
                "verdict-1",
            )
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.llm_turns == 2
    assert result.tool_calls[0].ok is False

    assert "Simulated network failure" in (
        fake.calls[1]["messages"][-1]["content"]
    )


def test_invalid_verdict_can_be_corrected(context):
    fake = FakeLLMClient([
        lookup_response(),
        make_response(
            make_tool_call(
                "submit_verdict",
                {"outcome": "invalid-outcome"},
                "invalid-verdict",
            )
        ),
        verdict_response("corrected-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.llm_turns == 3

    assert "Invalid verdict" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_invented_ticker_is_rejected(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(
            "wrong-verdict",
            ticker="INVENTED",
        ),
        verdict_response("correct-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.ticker == "EXAMPLE"

    assert "Ticker was not returned" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_invented_evidence_url_is_rejected(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(
            "wrong-verdict",
            evidence_urls=[
                "https://example.com/not-observed"
            ],
        ),
        verdict_response("correct-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.evidence_urls == []

    assert "Evidence URL was not observed" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_text_only_response_requests_tool(context):
    fake = FakeLLMClient([
        LLMResponse(
            content="I should investigate this company."
        ),
        lookup_response(),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"

    assert "Call an investigation tool" in (
        fake.calls[1]["messages"][-1]["content"]
    )


def test_unknown_tool_is_not_executed(context):
    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "unknown_function",
                {},
                "unknown-1",
            )
        ),
        lookup_response(),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert context["toolbox"].call.call_count == 1

    assert "Unknown tool" in (
        fake.calls[1]["messages"][-1]["content"]
    )


def test_malformed_tool_arguments_are_rejected(context):
    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "lookup_listing",
                {"_parse_error": "invalid JSON"},
                "invalid-1",
            )
        ),
        lookup_response(),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert context["toolbox"].call.call_count == 1

    assert "Malformed tool arguments" in (
        fake.calls[1]["messages"][-1]["content"]
    )


def test_agent_turn_limit(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_agent_turns=2,
    )

    fake = FakeLLMClient([
        LLMResponse(content="Thinking"),
        LLMResponse(content="Still thinking"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.llm_turns == 2


def test_basic_tool_budget(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=3,
    )

    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "lookup_listing",
                {"query": "Example Technologies"},
                "lookup-1",
            ),
            make_tool_call(
                "search_web",
                {"query": "Example Technologies"},
                "search-1",
            ),
        ),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.state.tools_used == 1
    assert context["toolbox"].call.call_count == 1
    assert result.budget_exhausted is True

    messages = fake.calls[1]["messages"]

    assert any(
        message["role"] == "tool"
        and "Tool budget exhausted" in message["content"]
        for message in messages
    )
    
    assert fake.calls[1]["tool_choice"] == {
        "type": "function",
        "function": {
            "name": "submit_verdict",
        },
    }

    assert [
        schema["function"]["name"]
        for schema in fake.calls[1]["tools"]
    ] == ["submit_verdict"]

def test_tool_events_are_emitted(context):
    events = []

    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(),
    ])

    resolve(
        **context,
        llm=fake,
        on_event=events.append,
    )

    assert [
        event.type
        for event in events
    ] == [
        "tool_call",
        "tool_result",
    ]

    assert events[0].data["step"] == 1
    assert events[0].data["tool"] == "lookup_listing"
    assert events[1].data["ok"] is True


def test_multiple_calls_after_verdict_are_skipped(context):
    fake = FakeLLMClient([
        lookup_response(),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_verdict(),
                "verdict-1",
            ),
            make_tool_call(
                "search_web",
                {"query": "Unnecessary search"},
                "search-1",
            ),
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert context["toolbox"].call.call_count == 1

    assert result.state.messages[-1][
        "tool_call_id"
    ] == "search-1"

    assert "Investigation completed" in (
        result.state.messages[-1]["content"]
    )


def test_unverified_resolved_verdict_is_rejected(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(
            "invalid-verdict",
            link_verified=False,
        ),
        verdict_response("correct-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.link_verified is True

    assert "verified business relationship" in (
        fake.calls[2]["messages"][-1]["content"]
    )

@pytest.mark.parametrize(
    "overrides",
    [
        {"company_name": "Example Industries"},
        {"exchange": "BSE"},
        {"exchange": None},
    ],
)
def test_listing_identity_mismatch_is_rejected(
    context,
    overrides,
):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(
            "invalid-verdict",
            **overrides,
        ),
        verdict_response("correct-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.verdict.company_name == "Example Technologies"
    assert result.verdict.exchange == "NSE"
    assert result.llm_turns == 3

    assert "No observed listing matches" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_company_legal_suffix_is_normalized(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(
            company_name="Example Technologies Ltd."
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.llm_turns == 2

def test_memory_only_verdict_is_rejected(context):
    original_execute = context["toolbox"].call.side_effect

    def execute(name, args, step):
        if name == "memory_lookup":
            return make_tool_result(
                name,
                args,
                step,
                {
                    "facts": [
                        {
                            "company_name": "Example Technologies",
                            "ticker": "EXAMPLE",
                            "exchange": "NSE",
                            "listed": True,
                        }
                    ]
                },
            )

        return original_execute(name, args, step)

    context["toolbox"].call.side_effect = execute

    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "memory_lookup",
                {"name": "Example Technologies"},
                "memory-1",
            )
        ),
        verdict_response("premature-verdict"),
        lookup_response(),
        verdict_response("correct-verdict"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.llm_turns == 4

    assert [
        record.tool
        for record in result.tool_calls
    ] == [
        "memory_lookup",
        "lookup_listing",
    ]

    assert "No observed listing matches" in (
        fake.calls[2]["messages"][-1]["content"]
    )

def use_brand_headline(context):
    context["headline"] = make_headline(
        "ExamplePhone receives excellent reviews"
    )

    context["extraction"] = (
        context["extraction"].model_copy(
            update={
                "primary_company_mention": "ExamplePhone",
                "mention_kind": "product",
            }
        )
    )


def search_brand_response():
    return make_response(
        make_tool_call(
            "search_web",
            {"query": "ExamplePhone manufacturer"},
            "search-brand",
        )
    )


def test_brand_requires_relationship_evidence(context):
    use_brand_headline(context)

    fake = FakeLLMClient([
        lookup_response(),
        verdict_response("unsupported-verdict"),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_unresolved_verdict(),
                "fallback-verdict",
            )
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"

    assert "company relationship requires" in (
        fake.calls[2]["messages"][-1]["content"]
    )


def test_unrelated_external_evidence_is_rejected(context):
    use_brand_headline(context)

    fake = FakeLLMClient([
        lookup_response(),
        search_brand_response(),
        verdict_response(
            "unsupported-verdict",
            evidence_urls=["https://example.com/news"],
        ),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_unresolved_verdict(),
                "fallback-verdict",
            )
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"

    assert "company relationship requires" in (
        fake.calls[3]["messages"][-1]["content"]
    )


def test_brand_with_relationship_evidence_is_resolved(
    context,
):
    use_brand_headline(context)

    original_execute = context["toolbox"].call.side_effect

    def execute(name, args, step):
        if name == "search_web":
            return make_tool_result(
                name,
                args,
                step,
                {
                    "results": [
                        {
                            "title": "ExamplePhone manufacturer",
                            "url": "https://example.com/ownership",
                            "snippet": (
                                "ExamplePhone is manufactured "
                                "by Example Technologies."
                            ),
                        }
                    ]
                },
            )

        return original_execute(name, args, step)

    context["toolbox"].call.side_effect = execute

    fake = FakeLLMClient([
        lookup_response(),
        search_brand_response(),
        verdict_response(
            evidence_urls=[
                "https://example.com/ownership"
            ],
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.verdict.ticker == "EXAMPLE"
    assert result.llm_turns == 3

def use_unlisted_headline(context):
    context["headline"] = make_headline(
        "Example Foods launches new products"
    )

    context["extraction"] = (
        context["extraction"].model_copy(
            update={
                "primary_company_mention": "Example Foods",
                "mention_kind": "company",
            }
        )
    )


def unlisted_verdict_response(
    call_id="unlisted-verdict",
    **overrides,
):
    data = {
        "outcome": "unlisted",
        "company_name": "Example Foods",
        "ticker": None,
        "exchange": None,
        "link_verified": True,
        "confidence": 0.95,
        "evidence_urls": [],
    }

    data.update(overrides)

    return verdict_response(call_id, **data)


def test_missing_listing_is_not_unlisted_proof(context):
    use_unlisted_headline(context)

    def execute(name, args, step):
        return make_tool_result(
            name,
            args,
            step,
            {"matches": []},
        )

    context["toolbox"].call.side_effect = execute

    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "lookup_listing",
                {"query": "Example Foods"},
                "lookup-foods",
            )
        ),
        unlisted_verdict_response(),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_unresolved_verdict(),
                "fallback-verdict",
            )
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"

    assert "affirmative external evidence" in (
        fake.calls[2]["messages"][-1]["content"]
    )


@pytest.mark.parametrize(
    "snippet, expected_outcome",
    [
        (
            "Example Foods is an unlisted company.",
            "unlisted",
        ),
        (
            "Example Foods launches new products.",
            "unresolved",
        ),
        (
            "Other Foods is an unlisted company.",
            "unresolved",
        ),
    ],
)
def test_unlisted_status_requires_supporting_source(
    context,
    snippet,
    expected_outcome,
):
    use_unlisted_headline(context)

    def execute(name, args, step):
        return make_tool_result(
            name,
            args,
            step,
            {
                "results": [
                    {
                        "title": "Company information",
                        "url": "https://example.com/company",
                        "snippet": snippet,
                    }
                ]
            },
        )

    context["toolbox"].call.side_effect = execute

    fake = FakeLLMClient([
        make_response(
            make_tool_call(
                "search_web",
                {"query": "Example Foods listing status"},
                "search-foods",
            )
        ),
        unlisted_verdict_response(
            evidence_urls=[
                "https://example.com/company"
            ],
        ),
        make_response(
            make_tool_call(
                "submit_verdict",
                make_unresolved_verdict(),
                "fallback-verdict",
            )
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == expected_outcome

def test_article_supports_brand_relationship(context):
    use_brand_headline(context)

    original_execute = context["toolbox"].call.side_effect

    def execute(name, args, step):
        if name == "fetch_article":
            return make_tool_result(
                name,
                args,
                step,
                {
                    "ok": True,
                    "title": "Product information",
                    "text": (
                        "ExamplePhone is manufactured "
                        "by Example Technologies."
                    ),
                },
            )

        return original_execute(name, args, step)

    context["toolbox"].call.side_effect = execute

    fake = FakeLLMClient([
        lookup_response(),
        search_brand_response(),
        make_response(
            make_tool_call(
                "fetch_article",
                {"url": "https://example.com/news"},
                "article-1",
            )
        ),
        verdict_response(
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"
    assert result.llm_turns == 4

    assert [
        record.tool
        for record in result.tool_calls
    ] == [
        "lookup_listing",
        "search_web",
        "fetch_article",
    ]
