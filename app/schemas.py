"""요청 · 응답 모양. frontend/src/api/types.ts 와 같게 유지한다 (둘 다 가정 — API 재협의 후 함께 고친다)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

Evidence = Literal["overview", "tags", "situations", "genres", "runtime", "cast"]
Intent = Literal["recommend", "refine", "clarify", "title_search", "out_of_scope"]
Scenario = Literal["ok-3", "ok-2", "ok-1", "zero", "out-of-scope", "not-movie", "error"]


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


# ---- 요청 (백엔드 → recommender) ----
class Persona(CamelModel):
    otts: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    eras: list[str] = Field(default_factory=list)


class RecommendRequest(CamelModel):
    question: str = Field(min_length=1, max_length=500)
    persona: Persona = Field(default_factory=Persona)
    # 개발용: mock_mode 일 때 어떤 응답을 돌려줄지. 실제 모드에서는 무시한다.
    scenario: Scenario | None = None


# ---- 응답 ----
class Pick(CamelModel):
    movie_id: str
    title: str
    year: int
    poster_url: str | None
    runtime: int | None
    otts: list[str]
    slot: Literal["relevance", "famous"]
    reason: str
    evidence: list[Evidence]


class RecommendResult(CamelModel):
    intent: Intent
    picks: list[Pick] = Field(max_length=3)
    notice: str | None
    suggested_genres: list[str]
    fixed_message: str | None
