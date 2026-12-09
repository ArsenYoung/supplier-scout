from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    tavily_api_key: SecretStr | None = None
    tavily_timeout_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    tavily_max_results: int = Field(default=6, ge=1, le=20)
    gemini_api_key: SecretStr | None = None
    gemini_timeout_s: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    gemini_requests_per_minute: int = Field(default=12, gt=0)
    gemini_max_source_chars: int = Field(default=14_000, gt=0, le=14_000)
    gemini_max_output_tokens: int = Field(default=1800, gt=0)
    search_external_deadline_s: float = Field(default=55.0, gt=0, le=55, allow_inf_nan=False)
    search_max_documents: int = Field(default=6, ge=1, le=6)
    search_extraction_concurrency: int = Field(default=3, ge=1, le=3)
