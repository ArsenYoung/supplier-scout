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
