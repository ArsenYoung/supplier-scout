import pytest
from pydantic import SecretStr, ValidationError


def test_log_level_defaults_to_info(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    from app.config import Settings

    assert Settings().log_level == "INFO"


def test_environment_overrides_dotenv_log_level(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LOG_LEVEL=WARNING\nUNRELATED=example\n", encoding="utf-8")
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    from app.config import Settings

    assert Settings().log_level == "WARNING"
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"


def test_invalid_log_level_is_rejected(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")

    from app.config import Settings

    with pytest.raises(ValidationError, match="log_level"):
        Settings()


@pytest.fixture
def tavily_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for variable in ("TAVILY_API_KEY", "TAVILY_TIMEOUT_S", "TAVILY_MAX_RESULTS"):
        monkeypatch.delenv(variable, raising=False)
    return monkeypatch


def test_tavily_defaults_allow_startup_without_key(tavily_environment):
    from app.config import Settings

    settings = Settings()

    assert settings.model_dump(include={
        "tavily_api_key", "tavily_timeout_s", "tavily_max_results"
    }) == {
        "tavily_api_key": None,
        "tavily_timeout_s": 10.0,
        "tavily_max_results": 6,
    }


def test_tavily_settings_read_environment_and_mask_key(tavily_environment):
    from app.config import Settings

    tavily_environment.setenv("TAVILY_API_KEY", "test-tavily-config-key")
    tavily_environment.setenv("TAVILY_TIMEOUT_S", "2.5")
    tavily_environment.setenv("TAVILY_MAX_RESULTS", "20")

    settings = Settings()

    assert settings.model_dump(include={
        "tavily_api_key", "tavily_timeout_s", "tavily_max_results"
    }) == {
        "tavily_api_key": SecretStr("test-tavily-config-key"),
        "tavily_timeout_s": 2.5,
        "tavily_max_results": 20,
    }
    assert "test-tavily-config-key" not in repr(settings)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("TAVILY_TIMEOUT_S", "0"),
        ("TAVILY_TIMEOUT_S", "inf"),
        ("TAVILY_MAX_RESULTS", "0"),
        ("TAVILY_MAX_RESULTS", "21"),
    ],
)
def test_tavily_settings_reject_invalid_limits(tavily_environment, variable, value):
    from app.config import Settings

    tavily_environment.setenv(variable, value)

    with pytest.raises(ValidationError) as error:
        Settings()

    assert error.value.errors()[0]["loc"] == (variable.lower(),)


@pytest.fixture
def gemini_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for variable in (
        "GEMINI_API_KEY", "GEMINI_TIMEOUT_S", "GEMINI_MAX_SOURCE_CHARS", "GEMINI_MAX_OUTPUT_TOKENS",
    ):
        monkeypatch.delenv(variable, raising=False)
    return monkeypatch


def test_gemini_defaults_allow_startup_without_key(gemini_environment):
    from app.config import Settings

    assert Settings().model_dump(include={
        "gemini_api_key", "gemini_timeout_s", "gemini_max_source_chars", "gemini_max_output_tokens",
    }) == {
        "gemini_api_key": None,
        "gemini_timeout_s": 15.0,
        "gemini_max_source_chars": 12_000,
        "gemini_max_output_tokens": 1800,
    }


def test_gemini_settings_read_environment_and_mask_the_key(gemini_environment):
    from app.config import Settings

    gemini_environment.setenv("GEMINI_API_KEY", "test-gemini-config-key")
    gemini_environment.setenv("GEMINI_TIMEOUT_S", "2.5")
    gemini_environment.setenv("GEMINI_MAX_SOURCE_CHARS", "1500")
    gemini_environment.setenv("GEMINI_MAX_OUTPUT_TOKENS", "800")
    settings = Settings()

    assert settings.model_dump(include={
        "gemini_api_key", "gemini_timeout_s", "gemini_max_source_chars", "gemini_max_output_tokens",
    }) == {
        "gemini_api_key": SecretStr("test-gemini-config-key"),
        "gemini_timeout_s": 2.5,
        "gemini_max_source_chars": 1500,
        "gemini_max_output_tokens": 800,
    }
    assert "test-gemini-config-key" not in repr(settings)


@pytest.mark.parametrize(("variable", "value"), [
    ("GEMINI_TIMEOUT_S", "0"), ("GEMINI_TIMEOUT_S", "inf"),
    ("GEMINI_MAX_SOURCE_CHARS", "0"), ("GEMINI_MAX_OUTPUT_TOKENS", "-1"),
])
def test_gemini_settings_reject_invalid_limits(gemini_environment, variable, value):
    from app.config import Settings

    gemini_environment.setenv(variable, value)

    with pytest.raises(ValidationError) as error:
        Settings()

    assert error.value.errors()[0]["loc"] == (variable.lower(),)
