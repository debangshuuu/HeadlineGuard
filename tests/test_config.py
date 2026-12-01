
import pytest
from pydantic import ValidationError

from headlineguard.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    """Prevent local environment settings affecting tests."""

    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
        monkeypatch.delenv(field.lower(), raising=False)

    monkeypatch.setitem(
        Settings.model_config, "env_file", None
    )

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_default_settings():
    settings = Settings()

    assert settings.max_tool_calls == 6
    assert settings.max_agent_turns == 10
    assert settings.max_revisions == 2
    assert settings.min_confidence == 0.75
    assert settings.tool_mode == "live"


def test_custom_settings():
    settings = Settings(
        max_tool_calls=15,
        min_confidence=0.9,
    )

    assert settings.max_tool_calls == 15
    assert settings.min_confidence == 0.9


def test_environment_variable_override(monkeypatch):
    monkeypatch.setenv("MAX_TOOL_CALLS", "8")

    settings = Settings()

    assert settings.max_tool_calls == 8


def test_env_file_loading(tmp_path):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "MAX_TOOL_CALLS=9\n"
        "MIN_CONFIDENCE=0.85\n"
    )

    settings = Settings(_env_file=env_file)

    assert settings.max_tool_calls == 9
    assert settings.min_confidence == 0.85


def test_invalid_confidence():
    with pytest.raises(ValidationError):
        Settings(min_confidence=1.5)


def test_invalid_tool_budget():
    with pytest.raises(ValidationError):
        Settings(max_tool_calls=0)


def test_invalid_tool_mode():
    with pytest.raises(ValidationError):
        Settings(tool_mode="unknown")


def test_voter_model_parsing(monkeypatch):
    monkeypatch.setenv(
        "VOTER_MODELS",
        "provider1/model-a, provider2/model-b, provider3/model-c",
    )

    settings = Settings()

    assert settings.voter_models == [
        "provider1/model-a",
        "provider2/model-b",
        "provider3/model-c",
    ]


def test_invalid_voter_count():
    with pytest.raises(ValidationError):
        Settings(voter_models=["model-a", "model-b"])


def test_duplicate_voter_models():
    with pytest.raises(ValidationError):
        Settings(
            voter_models=["model-a", "model-a", "model-b"]
        )


def test_missing_live_configuration():
    settings = Settings()

    with pytest.raises(ValueError) as error:
        settings.validate_for_live()

    assert "OPENROUTER_API_KEY" in str(error.value)
    assert "AGENT_MODEL" in str(error.value)
    assert "REVIEWER_MODEL" in str(error.value)
    assert "VOTER_MODELS" in str(error.value)


def test_complete_live_configuration():
    settings = Settings(
        openrouter_api_key="fake-test-key",
        agent_model="provider1/agent",
        reviewer_model="provider2/reviewer",
        voter_models=[
            "provider1/model-a",
            "provider2/model-b",
            "provider3/model-c",
        ],
    )

    settings.validate_for_live()


def test_settings_are_cached():
    first = get_settings()
    second = get_settings()

    assert first is second
