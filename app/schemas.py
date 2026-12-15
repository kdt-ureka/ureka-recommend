"""recommend-rag-v1 HTTP 계약 (ureka-docs api/recommend-rag-v1_공통스키마.md).

chat도 같은 규칙으로 응답을 검증하므로, 여기서 만든 응답이 이 모델을 통과해야 한다.
"""

import json
import re
import unicodedata
from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from app import condition_notice

Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveInts = Annotated[list[Annotated[int, Field(gt=0)]], Field(max_length=100)]
Names = Annotated[list[Nonblank], Field(max_length=100)]
Source = Literal["FINAL_OVERRIDE", "CURRENT_TEXT", "SCREEN_SELECTION", "PREVIOUS_INTERPRETATION", "POLICY"]
Stage = Literal["interpret", "embedding", "search", "generate", "backfill"]
INTERPRETATION_MAX_BYTES = 32768
EXCLUSION_MAX = 1000
CLICK_MAX = 30  # 클릭 취향 요약의 상한(ureka-docs 클릭 취향 계약 INT-CONTENT-005)
IGNORED_MAX = 200
COMPUTED_AT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")  # UTC, 초 단위, Z로 끝남
# timezone 있는 ISO8601 날짜·시각 문자열(예: 2026-11-16T12:00:12.5+09:00, 2026-11-16T03:00:12Z)
ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,9})?)?(Z|[+-]\d{2}:\d{2})")


def canonical_ids(values: list[str]) -> list[str]:
    """하이픈 있는 소문자 UUID만, 중복 없이 받는다. 바꿔서 받지 않는다."""
    if len(values) != len(set(values)):
        raise ValueError("Duplicate IDs")
    for value in values:
        if str(UUID(value)) != value:
            raise ValueError("Noncanonical UUID")
    return values


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


CountryCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]  # ISO 3166-1 대문자 2자


class Preferences(StrictModel):
    genreIds: list[str] = Field(max_length=100)
    ottProviderIds: list[str] = Field(max_length=100)
    eraIds: list[str] = Field(max_length=100)
    # 선호 국가(ureka-docs#159). 생략은 []와 같다. 형식만 보고, 선택지에 있는지는 chat이 카탈로그로 검사한다.
    # 검색 함수 v3을 부를 때만 preference.country_codes로 넘긴다(이슈 #96). v2는 받기만 한다
    countryCodes: list[CountryCode] = Field(default_factory=list, max_length=100)

    @field_validator("genreIds", "ottProviderIds", "eraIds")
    @classmethod
    def ids(cls, values: list[str]) -> list[str]:
        return canonical_ids(values)

    @field_validator("countryCodes")
    @classmethod
    def unique_countries(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Duplicate country codes")
        return values


class PublicConditions(StrictModel):
    """화면 조건·finalOverrides·effectiveConditions가 함께 쓰는 공개 조건. 누락은 유지, 빈 배열은 해제."""

    genreIds: list[str] = Field(default_factory=list, max_length=100)
    situationIds: list[str] = Field(default_factory=list, max_length=100)
    moodIds: list[str] = Field(default_factory=list, max_length=100)
    minRuntimeMinutes: int | None = Field(default=None, ge=0, le=600)
    maxRuntimeMinutes: int | None = Field(default=None, ge=0, le=600)
    excludeWatched: bool = False

    @field_validator("genreIds", "situationIds", "moodIds")
    @classmethod
    def ids(cls, values: list[str]) -> list[str]:
        return canonical_ids(values)

    @model_validator(mode="after")
    def valid_conditions(self) -> Self:
        if any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError("Explicit null is not a reset")
        if (
            self.minRuntimeMinutes is not None
            and self.maxRuntimeMinutes is not None
            and self.minRuntimeMinutes > self.maxRuntimeMinutes
        ):
            raise ValueError("Invalid range")
        return self


class PersonRef(StrictModel):
    """ID를 아는 인물 한 명(공통 스키마 2절 `person`, 3절 `personRefs`, docs #191 1단계).

    `name`은 content가 돌려준 이름 그대로다. 앞뒤 공백을 지우거나 글자를 정규화(NFC)하지 않는다: DB에 NFC가 아닌
    이름이 있고 검색 함수는 글자를 정규화하지 않아, 바꾸면 그 인물을 찾지 못한다. 그래서 앞뒤에 공백이 있는 이름은
    고쳐 받지 않고 거절한다(`Nonblank`는 공백을 지우므로 쓰지 않는다).
    """

    personId: Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]{0,17}$")]
    name: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    # 감독으로 제안된 인물에만 있다(공통 스키마 2절 "감독 역할 `role`", docs #191 2단계의 첫 적용). 있으면 그 인물이
    # 연출한 영화만 찾는다. 없는 짝은 지금처럼 이름으로 찾는다. 명시 null은 받지 않는다
    role: Literal["DIRECTOR"] = None  # type: ignore[assignment]

    @field_validator("name")
    @classmethod
    def name_as_given(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("Person name has surrounding whitespace")
        return value

    @model_validator(mode="after")
    def role_not_null(self) -> Self:
        if "role" in self.model_fields_set and self.role is None:
            raise ValueError("Null person role")
        return self


class Filters(StrictModel):
    media: Literal["movie", "series", "variety", "tv"] | None = None
    genresAny: PositiveInts | None = None
    genresAll: PositiveInts | None = None
    genresNone: PositiveInts | None = None
    runtimeMin: int | None = Field(default=None, ge=0, le=600)
    runtimeMax: int | None = Field(default=None, ge=0, le=600)
    kidsSafe: bool | None = None
    ratingMax: Literal["ALL", "12", "15", "19"] | None = None
    countries: (
        Annotated[list[Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]], Field(max_length=100)] | None
    ) = None
    languages: (
        Annotated[list[Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")]], Field(max_length=100)] | None
    ) = None
    # 질문에서 뺀 나라·원어(공통 스키마 3절, docs #160). 형식은 countries·languages와 같다. 스위치와 상관없이 받는다
    # (chat이 저장한 해석을 이전 해석으로 돌려보낸다). 만드는 것은 EXCLUSION_FILTERS_ENABLED가 켜졌을 때뿐이다
    countriesNone: (
        Annotated[list[Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]], Field(max_length=100)] | None
    ) = None
    languagesNone: (
        Annotated[list[Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")]], Field(max_length=100)] | None
    ) = None
    releaseYearMin: int | None = Field(default=None, ge=1, le=9999)
    releaseYearMax: int | None = Field(default=None, ge=1, le=9999)
    seasonsMin: int | None = Field(default=None, ge=0)
    seasonsMax: int | None = Field(default=None, ge=0)
    episodesMin: int | None = Field(default=None, ge=0)
    episodesMax: int | None = Field(default=None, ge=0)
    people: Names | None = None
    referenceTitles: Names | None = None
    excludeTitles: Names | None = None
    scopeNote: Literal["episode"] | None = None
    # `people` 가운데 ID를 아는 인물(공통 스키마 3절, docs #191 1단계). recommend만 만들고 chat은 저장했다가 다음
    # 요청의 이전 해석으로 돌려준다. 검색 함수에는 보내지 않는다(1단계의 검색은 이름으로 한다)
    personRefs: Annotated[list[PersonRef], Field(min_length=1, max_length=100)] | None = None

    @model_validator(mode="after")
    def fields_and_ranges(self) -> Self:
        for name in self.model_fields_set:
            value = getattr(self, name)
            if name == "personRefs" and value is not None:
                self._check_person_refs(value)
                continue
            if value is None or (isinstance(value, list) and len(value) != len(set(value))):
                raise ValueError("Null or duplicate filter")
        for stem in ("runtime", "releaseYear", "seasons", "episodes"):
            low, high = getattr(self, stem + "Min"), getattr(self, stem + "Max")
            if low is not None and high is not None and low > high:
                raise ValueError("Invalid filter range")
        return self

    def _check_person_refs(self, refs: list[PersonRef]) -> None:
        """각 이름은 같은 해석의 `people`에 같은 글자로 있어야 하고, ID와 이름은 각각 중복하지 않는다."""
        ids = [ref.personId for ref in refs]
        names = [ref.name for ref in refs]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise ValueError("Duplicate person reference")
        if not set(names) <= set(self.people or []):
            raise ValueError("Person reference without a matching name")


class Interpretation(StrictModel):
    schemaVersion: Literal["interpretation-v1"]
    intent: Literal["recommend", "refine", "clarify", "title_search", "out_of_scope"]
    filters: Filters
    semanticQuery: str = Field(max_length=2000)
    effectiveConditions: PublicConditions
    conditionSources: dict[str, Source]

    @model_validator(mode="after")
    def state(self) -> Self:
        if unicodedata.normalize("NFC", self.semanticQuery) != self.semanticQuery:
            raise ValueError("Noncanonical query")
        if self.intent in {"recommend", "refine"} and not self.semanticQuery.strip():
            raise ValueError("Missing semantic query")
        present = {
            "filters": self.filters.model_dump(exclude_unset=True),
            "effectiveConditions": self.effectiveConditions.model_dump(exclude_unset=True),
        }
        for key in self.conditionSources:
            group, _, field = key.partition(".")
            if group not in present or field not in present[group]:
                raise ValueError("Unknown condition source")
        if self.filters.media in {"series", "variety"} and any(
            name in present[group]
            for group, name in (
                ("filters", "runtimeMin"),
                ("filters", "runtimeMax"),
                ("effectiveConditions", "minRuntimeMinutes"),
                ("effectiveConditions", "maxRuntimeMinutes"),
            )
        ):
            raise ValueError("TV runtime must be removed")
        size = len(json.dumps(self.model_dump(exclude_unset=True), ensure_ascii=False, separators=(",", ":")).encode())
        if size > INTERPRETATION_MAX_BYTES:
            raise ValueError("Interpretation too large")
        return self


class Click(StrictModel):
    contentId: str
    weight: StrictInt = Field(ge=1, le=100)  # 지금 오는 값은 1과 3. 상한은 검색 함수 v3과 같다

    @field_validator("contentId")
    @classmethod
    def canonical_id(cls, value: str) -> str:
        return canonical_ids([value])[0]


class ClickPreference(StrictModel):
    """chat이 content(INT-CONTENT-005)에서 받아 그대로 넘기는 클릭 취향 요약(공통 스키마 2절, 이슈 #91).

    받고 형식만 검사한다. 검색 함수 v3을 부를 때만 그 입력에 넣고(이슈 #96) v2에서는 쓰지 않는다. 회원의 행동 기록이라
    저장하거나 로그·추적에 남기지 않는다(ureka-docs 클릭 취향 계약 "chat의 전달").
    """

    version: Literal["click-pref-v1"]
    clicks: list[Click] = Field(max_length=CLICK_MAX)
    ignoredContentIds: list[str] = Field(max_length=IGNORED_MAX)
    computedAt: str

    @field_validator("ignoredContentIds")
    @classmethod
    def ignored_ids(cls, values: list[str]) -> list[str]:
        return canonical_ids(values)

    @field_validator("computedAt")
    @classmethod
    def utc_seconds(cls, value: str) -> str:
        if not COMPUTED_AT.fullmatch(value):
            raise ValueError("computedAt must be YYYY-MM-DDTHH:MM:SSZ")
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")  # 없는 날짜·시각(2026-02-30 등)은 여기서 거절한다
        return value

    @model_validator(mode="after")
    def summary_rules(self) -> Self:
        clicked = [click.contentId for click in self.clicks]
        if len(clicked) != len(set(clicked)):
            raise ValueError("Duplicate clicked content")
        if set(clicked) & set(self.ignoredContentIds):
            raise ValueError("Content is both clicked and ignored")
        # 두 목록이 모두 빈 요약은 받고 생략과 같게 본다(PR #92 리뷰 합의). chat은 이때 필드를 생략한다
        return self


class RagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contractVersion: Literal["recommend-rag-v1"]
    requestId: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    deadlineAt: datetime
    requestKind: Literal["CHAT", "GENRE"]
    query: str | None = Field(max_length=2000)
    preferences: Preferences
    conditions: PublicConditions
    finalOverrides: PublicConditions
    previousInterpretation: Interpretation | None
    # 선택 필드: 직전 응답이 미지원 조건 안내였을 때만 chat이 보내는 안내 코드(공통 스키마 2절, 5.1절).
    # 생략은 허용하고 명시 null은 허용하지 않는다.
    # 생략하면 기본값(null)이 들어가지만 명시 null은 타입 검사에서 거절한다(OpenAPI에도 null을 싣지 않는다).
    previousConditionNoticeCode: condition_notice.Code = None  # type: ignore[assignment]
    # 선택 필드: 직전 완료 응답이 상한 초과·대상 불명 안내였고 그 앞의 적용된 해석을 복원했을 때만 chat이 보내는
    # JSON true(공통 스키마 2절, 5.1절). 생략은 허용하고 명시 null·false·1·"true"는 거절한다(StrictBool + kind_rules).
    previousChangeNotApplied: StrictBool = None  # type: ignore[assignment]
    excludedContentIds: list[str] = Field(max_length=EXCLUSION_MAX)
    # 선택 필드(docs#55): 시청 이력으로 조건부 제외할 작품. 생략하면 빈 배열이다.
    watchedContentIds: list[str] = Field(default_factory=list, max_length=EXCLUSION_MAX)
    # 선택 필드(ureka-docs#155, 이슈 #91): 채팅 추천의 클릭 취향 요약. 생략은 허용하고 명시 null은 거절한다.
    # 검색 함수 v3 전에는 받기만 하고 쓰지 않는다.
    clickPreference: ClickPreference = None  # type: ignore[assignment]
    # 선택 필드(ureka-docs#191 1단계, 이슈 #114): 체류시간 Agent의 인물 추천에서만 chat이 보내는 정해진 인물 한 명.
    # 첫 요청(이전 해석 없음)의 CHAT에서만 받는다. 생략은 허용하고 명시 null은 거절한다.
    person: PersonRef = None  # type: ignore[assignment]
    targetCount: StrictInt

    @field_validator("deadlineAt", mode="before")
    @classmethod
    def iso_string_required(cls, value: object) -> object:
        # 변환 전에 막는다. 숫자나 숫자 문자열은 datetime이 유닉스 시간으로 바꿔 받아 버린다.
        if not isinstance(value, str) or not ISO_DATETIME.fullmatch(value):
            raise ValueError("deadlineAt must be an ISO8601 string with timezone")
        return value

    @field_validator("deadlineAt")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Timezone required")
        return value

    @field_validator("excludedContentIds", "watchedContentIds")
    @classmethod
    def excluded_ids(cls, values: list[str]) -> list[str]:
        return canonical_ids(values)

    @model_validator(mode="after")
    def kind_rules(self) -> Self:
        if "previousConditionNoticeCode" in self.model_fields_set:
            self._check_notice_code()
        if "previousChangeNotApplied" in self.model_fields_set:
            self._check_change_flag()
        # 두 목록을 합친 수(중복 제거)가 상한을 넘으면 자르지 않고 거절한다. 해석 뒤 최종 값이 false가 될
        # 요청도 거절하는 한계는 계약에서 의도적으로 수용했다(docs#55).
        if len(set(self.excludedContentIds) | set(self.watchedContentIds)) > EXCLUSION_MAX:
            raise ValueError("Too many excluded IDs")
        if self.targetCount != 3:
            raise ValueError("targetCount is fixed to 3")
        if "person" in self.model_fields_set and (
            self.requestKind == "GENRE" or self.previousInterpretation is not None
        ):
            raise ValueError("person is only for the first CHAT request")
        if self.requestKind == "GENRE":
            if "clickPreference" in self.model_fields_set:
                raise ValueError("GENRE has no click preference")
            if self.query is not None:
                raise ValueError("GENRE has no query")
            if len(self.conditions.genreIds) < 3:
                raise ValueError("GENRE needs at least 3 genres")
        else:
            if self.query is None or not self.query.strip():
                raise ValueError("CHAT needs a query")
            self.query = unicodedata.normalize("NFC", self.query).strip()
        return self

    def _check_change_flag(self) -> None:
        """true만, 유효한 recommend/refine 이전 해석(줄거리 찾기 포함)이 있는 CHAT에서만, 안내 코드 없이만."""
        previous = self.previousInterpretation
        if (
            self.previousChangeNotApplied is not True
            or self.requestKind == "GENRE"
            or previous is None
            or not searches(previous)
            or "previousConditionNoticeCode" in self.model_fields_set
        ):
            raise ValueError("Invalid previousChangeNotApplied")

    def _check_notice_code(self) -> None:
        """코드가 있으면 저장된 이전 해석과 맞아야 한다. 해석만으로 안내 여부를 추정하지는 않는다.

        맞는 코드는 둘이다(5.1절 전환): 지금 우선순위로 고른 코드와, 기준 작품·제목 제외를 건너뛰고 고른 코드.
        """
        previous = self.previousInterpretation
        if (
            self.requestKind == "GENRE"
            or previous is None
            or not searches(previous)
            or self.previousConditionNoticeCode not in condition_notice.accepted_codes(previous)
        ):
            raise ValueError("Invalid previousConditionNoticeCode")


def searches(interpretation: "Interpretation") -> bool:
    """검색하는 해석인가: 추천·수정 해석, 또는 줄거리 찾기 해석(검색 문장이 있는 title_search, 공통 스키마 5.2절).

    줄거리 찾기 해석은 `RECOMMEND`·`CONDITION_NOTICE` 응답에 저장되고 다음 요청의 이전 해석으로 온다. 안내 코드
    전달·검증·복원 규칙은 추천·수정 해석과 같게 적용한다. 이 판정은 스위치와 관계없다(꺼진 뒤에 와도 거절하지 않는다).
    제목만 말한 title_search는 OUT_OF_SCOPE로 끝나 검색 문장이 비어 있으므로 여기에 들지 않는다.
    """
    return interpretation.intent in {"recommend", "refine"} or (
        interpretation.intent == "title_search" and bool(interpretation.semanticQuery.strip())
    )


class RecommendationItem(StrictModel):
    """추천 항목은 contentId·reason 두 칸이다. evidence는 계약에서 뺐다(공통 스키마 4.1절, 이슈 #76).

    StrictModel이라 예전 형식이라도 evidence가 있으면 실패한다. chat 쪽은 전환 동안 선택 속성으로 받는다.
    """

    contentId: str
    reason: Nonblank

    @model_validator(mode="after")
    def identity(self) -> Self:
        canonical_ids([self.contentId])
        return self


class PromptVersions(StrictModel):
    interpret: Nonblank | None
    generate: Nonblank | None
    backfill: Nonblank | None


class StageMetrics(StrictModel):
    attempts: int = Field(ge=0, le=4)
    latencyMs: float | None = Field(default=None, ge=0)
    inputTokens: float | None = Field(default=None, ge=0)
    outputTokens: float | None = Field(default=None, ge=0)
    estimatedCostUsd: float | None = Field(default=None, ge=0)


class IgnoredCondition(StrictModel):
    field: Nonblank
    reason: Literal["TV_RUNTIME_UNAVAILABLE"]


class Metadata(StrictModel):
    resultCount: int = Field(ge=0, le=3)
    promptVersions: PromptVersions
    modelVersion: Nonblank
    mappingVersion: Nonblank | None
    policyVersion: Nonblank | None
    embeddingProfile: dict | None
    mock: bool
    execution: dict[Stage, StageMetrics]
    ignoredConditions: list[IgnoredCondition]


class RagResponse(StrictModel):
    contractVersion: Literal["recommend-rag-v1"]
    responseType: Literal["RECOMMEND", "CLARIFY", "OUT_OF_SCOPE", "CONDITION_NOTICE"]
    recommendations: list[RecommendationItem] | None = Field(max_length=3)
    notice: Nonblank | None
    messageCode: (
        Literal[
            "M1",
            "M3",
            "M5",
            "TITLE_SEARCH_UNAVAILABLE",
            condition_notice.Code,
            "CONDITION_LIMIT_EXCEEDED",
            "CONDITION_TARGET_UNSPECIFIED",
        ]
        | None
    )
    aiGenerated: bool
    shortage: bool
    suggestedGenres: list[str] = Field(max_length=100)
    interpretation: Interpretation
    metadata: Metadata

    @model_validator(mode="after")
    def branch(self) -> Self:
        canonical_ids(self.suggestedGenres)
        kind, intent = self.responseType, self.interpretation.intent
        # CONDITION_NOTICE는 notice가 null이고 chat이 코드별 고정 문구 뒤에 정책 안내를 덧붙인다(5.1절)
        if kind != "CONDITION_NOTICE" and self.metadata.ignoredConditions and not self.notice:
            raise ValueError("Ignored runtime requires a policy notice")
        if kind == "RECOMMEND":
            # 줄거리 찾기 결과는 intent=title_search로 남긴다(5.2절). 검색 문장이 있어야 한다
            if self.recommendations is None or not searches(self.interpretation):
                raise ValueError("Invalid recommendation branch")
            count = len(self.recommendations)
            canonical_ids([item.contentId for item in self.recommendations])
            if self.shortage != (count < 3) or self.metadata.resultCount != count:
                raise ValueError("Result count mismatch")
            if count < 3 and self.notice is None:
                raise ValueError("Shortage notice required")
            if (
                (count == 0 and self.messageCode != "M1")
                or (count > 0 and self.messageCode not in {None, "M5"})
                or (self.messageCode == "M5" and self.aiGenerated)
            ):
                raise ValueError("Invalid recommendation message")
            return self
        if self.recommendations is not None or self.shortage or self.suggestedGenres or self.metadata.resultCount:
            raise ValueError("Nonrecommendation carries cards")
        if any(
            value is not None
            for value in (
                self.metadata.mappingVersion,
                self.metadata.policyVersion,
                self.metadata.embeddingProfile,
                self.metadata.promptVersions.generate,
                self.metadata.promptVersions.backfill,
            )
        ):
            raise ValueError("Nonsearch response carries search versions")
        if kind == "CONDITION_NOTICE" and self.messageCode in condition_notice.CHANGE_CODES:
            # 상한 초과·대상 불명: 이번 변경을 적용하지 않은 안내. 해석이 요청의 이전 해석과 같은지는 요청을 아는
            # pipeline.checked_change_notice가 따로 확인한다(5.1절: 네 코드의 "최우선 코드" 검사와 별도 분기).
            if (
                not searches(self.interpretation)
                or self.notice is not None
                or self.aiGenerated
                or self.metadata.ignoredConditions
                or set(self.metadata.execution) != {"interpret"}
            ):
                raise ValueError("Invalid change notice")
            return self
        if kind == "CONDITION_NOTICE":
            # 코드는 최종 조건에서 우선순위로 고른 첫 코드(①) 또는 기준 작품·제목 제외를 건너뛰고 고른 코드(②)다.
            # 이 모델은 요청이 어느 쪽을 골랐는지 모른다. 고른 쪽과 같은지는 pipeline.checked가 확인한다(5.1절).
            # 검색하지 않았으므로 실행한 interpret만 둔다.
            if (
                not searches(self.interpretation)
                or self.notice is not None
                or self.aiGenerated
                or self.messageCode not in condition_notice.PRIORITY
                or self.messageCode not in condition_notice.accepted_codes(self.interpretation)
                or set(self.metadata.execution) != {"interpret"}
            ):
                raise ValueError("Invalid condition notice")
            return self
        if kind == "CLARIFY":
            if intent != "clarify" or not self.notice or self.messageCode is not None or not self.aiGenerated:
                raise ValueError("Invalid clarification")
        elif (
            self.notice is not None
            or self.aiGenerated
            or (intent, self.messageCode) not in {("out_of_scope", "M3"), ("title_search", "TITLE_SEARCH_UNAVAILABLE")}
        ):
            raise ValueError("Invalid out-of-scope response")
        return self


class ErrorInfo(BaseModel):
    code: str
    message: str
    details: list[dict[str, str]]


class ErrorEnvelope(BaseModel):
    error: ErrorInfo
    meta: dict[str, str]
