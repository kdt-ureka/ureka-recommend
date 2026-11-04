from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """환경변수 → 설정. 값은 저장소 루트 .env (커밋 안 함) 또는 실행 환경에서 읽는다."""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # true면 Gemini · DB 없이 fixtures/*.json 으로 응답 (프론트 연결 · 개발용)
    mock_mode: bool = True

    gemini_api_key: str = ""
    pg_dsn: str = ""
    llm_model: str = "gemini-3.1-flash-lite"
    embedding_version: str = "001-1024-v1"

    # 로컬 개발에서 프론트(vite)가 직접 부를 때만 필요. 운영에서는 백엔드만 부르므로 비워 둔다.
    cors_origins: list[str] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
