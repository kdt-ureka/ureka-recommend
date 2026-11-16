import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env", extra="ignore", populate_by_name=True
    )
    mock_mode: bool = True
    internal_service_token: SecretStr = Field(default=SecretStr(""), validation_alias="INTERNAL_SERVICE_TOKEN")
    gemini_api_key: SecretStr = SecretStr("")
    pg_dsn: SecretStr = SecretStr("")
    mapping_file: str = ""
    embedding_model: str = "gemini-embedding-001"
    # 해석·생성에 쓰는 Gemini 모델(기술선정문서). 키는 임베딩과 같은 GEMINI_API_KEY
    generation_model: str = "gemini-3.1-flash-lite"
    # 화면 선택지 이름을 받을 content 주소(API-CONTENT-001). 실제 모드에서 필요
    content_base_url: str = ""
    vector_schema: str = "catalog"
    max_attempts: int = Field(default=3, ge=1, le=4)
    retry_base_delay: float = Field(default=0.25, ge=0, le=1.0)
    candidate_limit: int = Field(default=20, ge=3, le=100)
    # 모의 추천 작품 ID(지어낸 값). 3편 응답을 만들 수 있게 3개를 둔다.
    mock_content_ids: list[str] = [
        "00000000-0000-7000-8000-000000000020",
        "00000000-0000-7000-8000-000000000021",
        "00000000-0000-7000-8000-000000000022",
    ]

    legacy_internal_token: SecretStr = Field(
        default=SecretStr(""), validation_alias="INTERNAL_TOKEN", exclude=True, repr=False
    )

    @model_validator(mode="after")
    def use_legacy_internal_token(self) -> "Settings":
        if "internal_service_token" not in self.model_fields_set and "legacy_internal_token" in self.model_fields_set:
            self.internal_service_token = self.legacy_internal_token
            logging.getLogger(__name__).warning("INTERNAL_TOKEN is deprecated; use INTERNAL_SERVICE_TOKEN instead")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
