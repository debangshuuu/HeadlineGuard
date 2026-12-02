import json

from headlineguard.config import Settings
from headlineguard.llm import LLMError, LLMResponse
from headlineguard.models import (
    Headline,
    Review,
    ToolCallRecord,
    Verdict,
)
from headlineguard.verification.reviewer import review_verdict
from tests.fakes import FakeLLMClient


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        reviewer_model="test/independent-reviewer",
    )


def make_verdict() -> Verdict:
    return Verdict(
        outcome="resolved",
        company_name="Infosys Limited",
        ticker="INFY",
        exchange="NSE",
        link_verified=True,
        confidence=0.92,
        rationale="The evidence identifies Infosys and supports the reported contract.",
        evidence_urls=["https://example.com/infosys-contract"],
    )


def make_evidence() -> list[ToolCallRecord]:
    return [
        ToolCallRecord(
            step=1,
            tool="search_company_news",
            args={"query": "Infosys contract"},
            ok=True,
            result_summary=(
                "The source identifies Infosys Limited and reports the contract."
            ),
            duration_ms=120,
        )
    ]


def make_review_response(
    verdict: str,
    issues: list[str] | None = None,
    fix: str = "",
) -> LLMResponse:
    return LLMResponse(
        content=json.dumps({
            "verdict": verdict,
            "issues": issues or [],
            "fix": fix,
        })
    )


def test_supported_proposal_returns_independent_pass():
    headline = Headline(
        id="headline-1",
        title="Infosys wins a major technology contract",
        summary="The company announced the new client agreement.",
    )
    fake = FakeLLMClient([make_review_response("pass")])

    result = review_verdict(
        headline,
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    assert isinstance(result, Review)
    assert result.verdict == "pass"
    assert fake.calls[0]["model"] == "test/independent-reviewer"
    assert fake.calls[0]["json_mode"] is True


def test_reviewer_receives_headline_verdict_and_tool_evidence():
    headline = Headline(
        id="headline-1",
        title="Infosys wins a major technology contract",
        summary="The company announced the new client agreement.",
    )
    fake = FakeLLMClient([make_review_response("pass")])

    review_verdict(
        headline,
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    prompt = fake.calls[0]["messages"][-1]["content"]
    assert headline.title in prompt
    assert headline.summary in prompt
    assert "Infosys Limited" in prompt
    assert "reports the contract" in prompt


def test_reviewer_prompt_includes_only_successful_tool_evidence():
    successful_call = make_evidence()[0]
    failed_call = ToolCallRecord(
        step=2,
        tool="lookup_listing",
        args={"company": "Infosys Limited"},
        ok=False,
        result_summary="FAILED_RESULT_SHOULD_NOT_REACH_REVIEWER",
        duration_ms=30,
    )
    fake = FakeLLMClient([make_review_response("pass")])

    review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        [successful_call, failed_call],
        make_settings(),
        fake,
    )

    prompt = fake.calls[0]["messages"][-1]["content"]
    payload_text = prompt.split(
        "Review this proposed verdict against the supplied headline and evidence:\n",
        1,
    )[1]
    payload = json.loads(payload_text)
    assert len(payload["tool_evidence"]) == 1
    assert payload["tool_evidence"][0]["ok"] is True
    assert "reports the contract" in prompt
    assert "FAILED_RESULT_SHOULD_NOT_REACH_REVIEWER" not in prompt


def test_resolved_proposal_without_evidence_fails_without_llm_call():
    fake = FakeLLMClient([])

    result = review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        tool_calls=[],
        settings=make_settings(),
        llm=fake,
    )

    assert result.verdict == "fail"
    assert result.issues
    assert fake.calls == []


def test_incomplete_resolved_verdict_fails_without_llm_call():
    incomplete = Verdict(
        outcome="resolved",
        company_name="  ",
        ticker=None,
        exchange=None,
        link_verified=True,
        confidence=0.92,
        rationale="Incomplete listing details.",
        evidence_urls=["   "],
    )
    fake = FakeLLMClient([])

    result = review_verdict(
        Headline(id="headline-1", title="Company announces results"),
        incomplete,
        make_evidence(),
        make_settings(),
        fake,
    )

    assert result.verdict == "fail"
    assert fake.calls == []


def test_reviewer_can_flag_unsupported_proposal():
    fake = FakeLLMClient([
        make_review_response(
            "fail",
            issues=["The source does not establish the ticker."],
            fix="Verify the listing using an exchange source.",
        )
    ])

    result = review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    assert result.verdict == "fail"
    assert "ticker" in result.issues[0]
    assert "exchange source" in result.fix


def test_llm_failure_returns_safe_failed_review():
    fake = FakeLLMClient([
        LLMError("provider failed; secret-token-must-not-leak")
    ])

    result = review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    assert result.verdict == "fail"
    assert result.issues == [
        "The independent review could not be completed."
    ]
    assert "secret-token-must-not-leak" not in str(result)


def test_invalid_json_returns_safe_failed_review():
    fake = FakeLLMClient([
        LLMResponse(content="not valid JSON"),
        LLMResponse(content="still not valid JSON"),
    ])

    result = review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    assert result.verdict == "fail"
    assert result.issues == [
        "The independent review could not be completed."
    ]
    assert len(fake.calls) == 2


def test_invalid_review_schema_returns_safe_failed_review():
    fake = FakeLLMClient([
        make_review_response("maybe"),
        make_review_response("maybe"),
    ])

    result = review_verdict(
        Headline(id="headline-1", title="Infosys wins a contract"),
        make_verdict(),
        make_evidence(),
        make_settings(),
        fake,
    )

    assert result.verdict == "fail"
    assert result.issues == [
        "The independent review could not be completed."
    ]
    assert len(fake.calls) == 2
