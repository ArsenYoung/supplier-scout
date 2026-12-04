import pytest
from pydantic import ValidationError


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
