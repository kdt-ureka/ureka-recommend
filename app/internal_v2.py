"""API 명세서 v2 internal 탭(INT-REC-001, INT-REC-002)의 채팅 → 추천 호출.

채팅 서비스(ureka-chat)의 `docs/recommendation-contract.md`와 같은 모양으로 받고 돌려준다.
지금은 고정 응답(mock)만 있다. 실제 해석·검색·생성은 pipeline.py에 붙인다.
기존 `/internal/recommend`(SSE mock)는 그대로 두고, 이 모듈은 JSON 1회 응답이다.
"""

import hmac
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings, get_settings

router = APIRouter(prefix="/internal/v1", tags=["internal-v1"])

SettingsDep = Annotated[Settings, Depends(get_settings)]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="ignore")

    genre_ids: list[str] = Field(default_factory=list, alias="genreIds")
    ott_provider_ids: list[str] = Field(default_factory=list, alias="ottProviderIds")
    era_ids: list[str] = Field(default_factory=list, alias="eraIds")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class PersonaProfileRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(alias="requestId")
    preferences: Preferences


class PersonaProfileResponse(BaseModel):
    name: str
    description: str
    personaInstructions: str


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(alias="requestId")
    persona_type: Literal["system", "custom"] = Field(alias="personaType")
    persona_instructions: str = Field(default="", alias="personaInstructions")
    preferences: Preferences | None = None
    text: str | None = None
    conditions: dict = Field(default_factory=dict)
    conversation_messages: list[Turn] = Field(default_factory=list, alias="conversationMessages")
    excluded_content_ids: list[str] = Field(default_factory=list, alias="excludedContentIds")
    target_count: int = Field(default=3, alias="targetCount")


class Recommendation(BaseModel):
    contentId: str
    reason: str


class RecommendationResponse(BaseModel):
    responseType: Literal["RECOMMEND", "CHAT"]
    replyText: str
    recommendations: list[Recommendation] | None
    promptVersion: str
    modelVersion: str


def require_internal_token(settings: Settings, token: str) -> None:
    """채팅 서비스가 보내는 X-Internal-Token. 설정이 비어 있으면 모두 거부한다 (EKS NetworkPolicy 확인 전까지 유지)."""
    expected = settings.internal_service_token
    if not expected or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="internal token required")


@router.post("/persona-profiles", response_model=PersonaProfileResponse)
def persona_profile(
    req: PersonaProfileRequest,
    settings: SettingsDep,
    x_internal_token: Annotated[str, Header()] = "",
) -> PersonaProfileResponse:
    require_internal_token(settings, x_internal_token)
    if not settings.mock_mode:
        raise HTTPException(status_code=503, detail="recommendation_pipeline_not_implemented")
    genres = len(req.preferences.genre_ids)
    return PersonaProfileResponse(
        name="나의 페르소나",
        description=f"장르 {genres}개를 좋아하는 페르소나",
        personaInstructions="사용자가 고른 장르를 우선해 추천한다.",
    )


@router.post("/recommendations", response_model=RecommendationResponse)
def recommendations(
    req: RecommendationRequest,
    settings: SettingsDep,
    x_internal_token: Annotated[str, Header()] = "",
) -> RecommendationResponse:
    require_internal_token(settings, x_internal_token)
    if not settings.mock_mode:
        raise HTTPException(status_code=503, detail="recommendation_pipeline_not_implemented")
    # 채팅은 제외 대상이 섞인 응답을 계약 위반으로 처리하므로 제외 목록을 지킨다.
    allowed = [cid for cid in settings.mock_content_ids if cid not in req.excluded_content_ids]
    picks = [Recommendation(contentId=cid, reason="취향에 맞는 작품이라서") for cid in allowed[: req.target_count]]
    return RecommendationResponse(
        responseType="RECOMMEND",
        replyText="이 작품을 추천해요",
        recommendations=picks,
        promptVersion="mock",
        modelVersion="mock",
    )
