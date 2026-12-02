import json

from headlineguard.config import Settings
from headlineguard.llm import LLMResponse
from headlineguard.models import make_headline
from headlineguard.verification.voting import vote_sentiment
from tests.fakes import FakeLLMClient


def make_vote_response(label: str) -> LLMResponse:
    return LLMResponse(content=json.dumps({"label": label}))


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        voter_models=["test/model-a", "test/model-b", "test/model-c"],
    )


def test_two_matching_votes_produce_majority():
    headline = make_headline("Company reports higher quarterly revenue")
    fake = FakeLLMClient([
        make_vote_response("positive"),
        make_vote_response("positive"),
        make_vote_response("neutral"),
    ])

    result = vote_sentiment(headline, make_settings(), fake)

    assert result.label == "positive"
    assert result.agree == 2
    assert result.total == 3
    assert result.needs_review is False
    assert [vote.label for vote in result.votes] == [
        "positive", "positive", "neutral"
    ]


def test_model_names_are_used_in_configured_order():
    settings = make_settings()
    fake = FakeLLMClient([
        make_vote_response("negative"),
        make_vote_response("negative"),
        make_vote_response("negative"),
    ])

    vote_sentiment(
        make_headline("Company faces an investigation"),
        settings,
        fake,
    )

    assert [call["model"] for call in fake.calls] == settings.voter_models
    assert all(call["json_mode"] for call in fake.calls)


def test_prompt_targets_headline_tone_and_includes_summary():
    headline = make_headline(
        "A favorable review praises the new film",
        summary="Critics describe the performances as excellent.",
    )
    fake = FakeLLMClient([
        make_vote_response("positive"),
        make_vote_response("positive"),
        make_vote_response("positive"),
    ])

    vote_sentiment(headline, make_settings(), fake)

    system_prompt = fake.calls[0]["messages"][0]["content"]
    user_prompt = fake.calls[0]["messages"][-1]["content"]
    assert "headline_tone" in system_prompt
    assert "overall tone expressed in the news headline and summary" in system_prompt
    assert "business impact" in system_prompt
    assert headline.title in user_prompt
    assert headline.summary in user_prompt
