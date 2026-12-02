"""후보 작품 모델과 후보 공급 인터페이스 (이슈 #39, #50).

후보 선택·이유·검증·보충(`recommend.py`)은 이 인터페이스로 후보를 받는다. 실제 공급 구현은 content 확장 검색
`rag.search_contents_v2`를 부르는 `app/search_v2.py`의 `SearchV2Source`이며, 아직 실제 요청 경로에는 연결하지 않았다.
가짜 공급 구현은 tests/에만 둔다(가짜 후보가 실제 요청 경로에 섞이지 않게).

필드는 ureka-docs db/erd-v1.1/05 "후보마다 ... 반환한다"의 목록과 v2 정의서 5절을 따른다. 점수와 순서는 함수가
계산한 값을 입력 그대로 받고(정규화·재정렬은 하지 않는다), `filter_evidence`는 후보 모델에서 의미를 해석하지 않고
보존만 한다. 요청과의 대조는 공급자(`search_v2.py`)가 한다.
"""

import re
from datetime import datetime
from typing import Literal, Protocol

from pydantic import Field, field_validator, model_validator

from app.schemas import Evidence, Nonblank, Preferences, StrictModel, canonical_ids

CONTENT_KEY = re.compile(r"^(movie|tv):[0-9]+$")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
Slot = Literal["relevance", "famous"]


class Candidate(StrictModel):
    content_id: str  # HTTP로 나가는 내부 UUID
    content_key: str = Field(
        pattern=CONTENT_KEY.pattern
    )  # 생성 AI와 주고받는 키(movie:12 / tv:336240). 응답에는 쓰지 않는다
    slot: Slot
    media_type: Literal["movie", "tv"]
    tv_kind: Literal["series", "variety", "other"] | None = None  # TV일 때만
    title: Nonblank
    year: int | None = None
    genres: list[Nonblank] = Field(default_factory=list)
    overview: str | None = None
    tags: list[Nonblank] = Field(default_factory=list)
    situations: list[Nonblank] = Field(default_factory=list)
    runtime_minutes: int | None = Field(default=None, gt=0)
    seasons: int | None = Field(default=None, ge=0)
    episodes: int | None = Field(default=None, ge=0)
    rating: Literal["ALL", "12", "15", "19"] | None = None
    otts: list[Nonblank] = Field(default_factory=list)
    cast: list[Nonblank] = Field(default_factory=list)
    crew: Nonblank | None = None  # 영화는 감독, TV는 제작자 1명
    collection_id: int | None = None  # 영화 시리즈(같은 시리즈는 1편만)
    original_language: str | None = None
    vote_count: int | None = Field(default=None, ge=0)
    score: float
    filter_evidence: dict | None = None  # 필터 검증 근거. 3a는 해석하지 않고 보존만 한다

    @field_validator("content_id")
    @classmethod
    def canonical(cls, value: str) -> str:
        canonical_ids([value])
        return value

    @model_validator(mode="after")
    def consistent(self) -> "Candidate":
        # 줄바꿈 같은 제어문자는 overview에서만 허용한다. 프롬프트에 넣을 때는 한 줄로 정리한다(generate.clean).
        strings = [self.title, self.rating or "", *self.genres, *self.tags, *self.situations, *self.otts, *self.cast]
        strings += [self.crew or "", self.original_language or "", self.content_key]
        if any(CONTROL.search(text) for text in strings):
            raise ValueError("control character in candidate field")
        if not self.content_key.startswith(f"{self.media_type}:"):
            raise ValueError("content_key does not match media_type")
        if self.media_type == "movie" and self.tv_kind is not None:
            raise ValueError("tv_kind is for TV only")
        if self.media_type == "tv" and self.collection_id is not None:
            raise ValueError("collection applies to movies only")  # 정본: 같은 collection 제외는 영화만
        return self

    def evidence_available(self) -> set[str]:
        """이 후보에 실제로 있는 근거 필드. 없는 필드는 근거로 쓰지 않는다(02 4절).

        runtime은 영화만 근거가 된다. TV는 러닝타임 데이터가 없는 것으로 보고(사용자 결정, 2026-11-18) 값이 들어와도
        근거로 쓰지 않는다. 시즌·회차는 runtime 근거로 세지 않는다. 응답 전 근거 검증(`select.clean_evidence`)이 쓴다.
        """
        available: set[str] = set()
        if self.overview and self.overview.strip():
            available.add("overview")
        if self.tags:
            available.add("tags")
        if self.situations:
            available.add("situations")
        if self.genres:
            available.add("genres")
        if self.media_type == "movie" and self.runtime_minutes:
            available.add("runtime")
        if self.cast or self.crew:
            available.add("cast")
        return available


EVIDENCE_ORDER: tuple[Evidence, ...] = ("overview", "tags", "situations", "genres", "runtime", "cast")


class SearchSpec(StrictModel):
    """후보 공급자에게 넘기는 검색 요청. 제외 목록은 `conditions.exclusion_ids`로 만든 하나의 목록이다(docs#55).

    `query`는 임베딩에 쓰는 최종 해석 검색 문장(semanticQuery)이다. `filters`는 해석 결과의 필터(camelCase),
    `conditions`는 최종 공개 조건(effectiveConditions)이다. 아래 세 필드는 v2 검색 공급자가 쓴다.
    """

    query: str
    filters: dict
    conditions: dict
    excluded_ids: list[str]
    preferences: Preferences | None = None  # 화면에서 고른 선호(장르·OTT·시대). 장르·시대는 필터가 아니라 취향이다
    # 이번 질문이 장르(시대)를 직접 말했는가. 이어받은 조건이 아니라 "이번 문장"의 명시 여부다(검색 v2 3.2절).
    # 명시했으면 그 취향 항목은 점수에 반영하지 않는다. 값을 정하는 방법은 요청 경로를 연결할 때 확정한다.
    genre_explicit: bool = False
    era_explicit: bool = False
    trace: str = ""  # 요청 식별자(requestId)
    # 이 요청에서 기준 작품·제목 제외(filters의 referenceTitles·excludeTitles)를 검색 함수에 넘기는가(이슈 #80).
    # 거짓이면 두 조건이 남은 요청은 지금처럼 검색하지 않는다. 넘길 때는 섞는 비율도 함께 정한다.
    send_titles: bool = False
    reference_weight: float | None = None


class CandidateSet(StrictModel):
    relevance: list[Candidate]  # 입력 순서가 곧 순위다
    famous: list[Candidate]
    mapping_version: Nonblank | None = None
    policy_version: Nonblank | None = None
    embedding_profile: dict | None = None
    execution: dict[Literal["embedding", "search"], dict] = Field(default_factory=dict)  # 공급 단계의 실행 기록
    # 검색 함수가 돌려준 보존용 값(score_parts, 문서·임베딩 ID·버전, 적용 조건). 내부 검증·추적용이며
    # HTTP 응답과 프롬프트에는 넣지 않는다(recommend()가 응답 metadata를 명시적으로 조립한다).
    search_record: dict | None = None
    # 기준 작품을 넣었는데 하나도 찾지 못해 함수가 검색하지 않은 응답이다(정의서 3.5절). 조건에 맞는 작품이 없는
    # 정상 0건과 다르다: 작품 선택·이유 생성·보충 없이 제목을 확인해 달라는 안내로 끝낸다(공통 스키마 5.1절).
    reference_missing: bool = False

    @model_validator(mode="after")
    def consistent(self) -> "CandidateSet":
        if self.reference_missing and (self.relevance or self.famous):
            raise ValueError("reference_missing carries candidates")
        if any(c.slot != "relevance" for c in self.relevance) or any(c.slot != "famous" for c in self.famous):
            raise ValueError("slot does not match list")
        everyone = [c for c in (*self.relevance, *self.famous)]
        if len({c.content_id for c in everyone}) != len(everyone) or len({c.content_key for c in everyone}) != len(
            everyone
        ):
            raise ValueError("duplicate candidate")
        return self

    def all(self) -> list[Candidate]:
        return [*self.relevance, *self.famous]


class CandidateSource(Protocol):
    """후보를 공급한다. 구현은 `search_v2.py`의 `SearchV2Source`(실제 요청에는 미연결). 마감은 호출한 쪽이 정한다."""

    async def fetch(self, spec: SearchSpec, deadline: datetime) -> CandidateSet: ...
