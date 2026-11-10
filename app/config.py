from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[1] / ".env", extra="ignore")
    mock_mode: bool = True
    internal_token: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    pg_dsn: SecretStr = SecretStr("")
    mapping_file: str = ""
    embedding_model: str = "gemini-embedding-001"
    vector_schema: str = "catalog"
    max_attempts: int = Field(default=3, ge=1, le=4)
    candidate_limit: int = Field(default=20, ge=3, le=100)
    mock_content_ids: list[str] = ["00000000-0000-7000-8000-000000000020"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
