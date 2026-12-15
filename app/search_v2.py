"""content 확장 검색 `rag.search_contents_v2`·`v3`의 후보 공급자 (이슈 #50, v3 선택은 #96).

정본: ureka-docs `db/erd-v1.1/17_검색함수_v2_인터페이스_정의서.md`(입력 3절, 점수 4절, 반환 5절, 오류 6절).
v3(`18_검색함수_v3_인터페이스_정의서.md`)은 취향 입력·취향 값·metadata의 `preference_basis`만 다르다. 다른 부분은
이 모듈이 맡고(`Contract`로 고른다), v3에서만 쓰는 부분은 `search_v3.py`에 있다. 어느 함수를 부를지는 설정
`SEARCH_FUNCTION`(기본 v2)이 정한다.
이 모듈은 요청 경로에 연결하지 않는다(실제 모드 추천은 계속 503). 연결은 실제 데이터·준비 확인이 끝난 뒤 2단계에서 한다.

원칙
- 입력은 조건을 조용히 버리거나 잘라 보내지 않는다. 계약에 맞지 않으면 임베딩·DB를 부르기 전에 503으로 끝낸다.
- 응답은 일부만 쓰지 않는다. 계약·요청과 어긋나는 값이 하나라도 있으면 전체를 503으로 끝낸다.
- 정상 0건은 오류가 아니라 빈 후보 묶음이다.

지원하지 않는 것(필요해지면 결과 근거 검사와 함께 추가한다)
- 최상위 `release_date_ranges`(시대를 필수 필터로 쓰는 조건). 취향 가산점의 `preference.release_date_ranges`는 지원한다.
- 기준 작품·제목 제외·특정 회차 조건(해석 단계가 안내로 끝낸다), TV의 러닝타임 조건.
"""

import json
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from fastapi import FastAPI
from pydantic import ValidationError

from app.candidates import Candidate, CandidateSet, SearchSpec
from app.config import Settings
from app.database import search_v2, search_v3
from app.embedding import embed, remaining
from app.errors import SearchError
from app.mapping import PROFILE, era_kind, load_rules
from app.schemas import Filters, PublicConditions, canonical_ids

logger = logging.getLogger(__name__)

CONTRACT_VERSION = "rag-search-v2"
POLICY_VERSION = "rag-rerank-v2"  # 로컬 매핑 파일의 policyVersion(v1)은 쓰지 않는다. v2 호출은 이 값을 명시한다
RELEVANCE_LIMIT = 10  # 제품이 쓰는 값(정의서 3절). v1의 candidate_limit 설정과 별개다
FAMOUS_LIMIT = 5
SPEC_MAX_BYTES = 65536  # p_spec 전체. DB 기준은 octet_length(p_spec::text)라 최종 판정은 DB가 한다
GENRE_ID_MAX = 999_999_999
# 점수 합·부분 점수 범위·취향 값 비교에 쓰는 구현값이다(정의서에 수치가 없다). 순서 비교에는 쓰지 않는다.
# 정규화 분모 하한(1e-12·1e-9)과 무관하다.
TOLERANCE = 1e-9

# 해석 결과 Filters(camelCase) → 검색 함수 filters(snake_case). 정의서 3.1절의 17개 키다.
FILTER_FIELDS = {
    "media": "media",
    "genresAny": "genres_any",
    "genresAll": "genres_all",
    "genresNone": "genres_none",
    "runtimeMin": "runtime_min",
    "runtimeMax": "runtime_max",
    "ratingMax": "rating_max",
    "kidsSafe": "kids_safe",
    "countries": "countries",
    "languages": "languages",
    "releaseYearMin": "release_year_min",
    "releaseYearMax": "release_year_max",
    "seasonsMin": "seasons_min",
    "seasonsMax": "seasons_max",
    "episodesMin": "episodes_min",
    "episodesMax": "episodes_max",
    "people": "people",
}
# v3에만 있는 제외 조건(v3 정의서 3.3·3.4절, 이슈 #90). v2 함수는 모른다(UNSUPPORTED_FILTER). 준비 점검의 필수 이름
# (readiness.REQUIRED_CAPABILITIES는 FILTER_FIELDS로 만든다)에 넣지 않으려고 따로 둔다. 그 환경의 함수가 이름을
# 알린 칸만 retrieval이 넘기고(`exclusions_sendable`), 아니면 해석에만 남는다(공통 스키마 3절의 알려진 한계)
EXCLUSION_FIELDS = {"countriesNone": "countries_none", "languagesNone": "languages_none"}
EXCLUSION_FILTERS = tuple(EXCLUSION_FIELDS.values())
# 검색 조건 이름으로 그대로 옮기지 않는 칸. `personRefs`는 `people` 가운데 ID를 아는 인물의 짝이다(공통 스키마 3절,
# docs #191). 역할이 없는 짝은 검색에 보내지 않고 `people`의 이름으로 찾는다(1단계). 감독 역할이 있는 짝만
# `build_filters`가 `person_credits`로 바꿔 보낸다(v3 정의서 3.5절)
CARRIED_ONLY_FIELDS = ("personRefs",)
# 인물 ID 조건(v3 정의서 3.5절, docs #191). v3 함수만 알고, 그 환경의 함수가 이름을 알린 때만 쓴다
# (retrieval.credits_supported). 제외 조건과 달리 못 보내는 환경에서는 빼고 검색하지 않고 503으로 끝낸다
PERSON_CREDITS = "person_credits"
CREDIT_ROLES = {"DIRECTOR": "director"}  # 해석의 역할 → 검색 함수의 역할
PERSON_ID_FORMAT = re.compile(r"[1-9][0-9]{0,17}")
# v2가 받지 않는 조건. 값이 남아 있으면 검색하지 않는다(조건을 임의로 빼지 않는다).
# 정상 경로에서는 해석 단계가 먼저 거른다.
UNSUPPORTED_FIELDS = ("referenceTitles", "excludeTitles", "scopeNote")
# 기준 작품과 제목 제외(정의서 3.5절). 요청이 넘기기로 했을 때만(SearchSpec.send_titles) filters 밖의
# 맨 위 입력으로 보낸다.
TITLE_FIELDS = ("referenceTitles", "excludeTitles")
TITLE_INPUTS = ("reference_titles", "reference_weight", "exclude_titles")
TITLE_CAPABILITIES = frozenset({"reference_titles", "exclude_titles"})  # 함수가 지원하면 capabilities.filters에 있다
REFERENCE_TITLES_MAX = 3
EXCLUDE_TITLES_MAX = 100
TITLE_MAX_LENGTH = 200
WHITESPACE = re.compile(r"\s+")
INT_RANGES = {  # (하한, 상한). 정의서 3.3절과 V19의 정수 조건 범위
    "runtime_min": (0, 600),
    "runtime_max": (0, 600),
    "release_year_min": (1, 9999),
    "release_year_max": (1, 9999),
    "seasons_min": (0, 100),
    "seasons_max": (0, 100),
    "episodes_min": (0, 10000),
    "episodes_max": (0, 10000),
}
RANGE_PAIRS = (
    ("runtime_min", "runtime_max"),
    ("release_year_min", "release_year_max"),
    ("seasons_min", "seasons_max"),
    ("episodes_min", "episodes_max"),
)
GENRE_FILTERS = ("genres_any", "genres_all", "genres_none")
# 빈 배열이면 조건이 없는 것으로 보고 생략한다
LIST_FILTERS = (*GENRE_FILTERS, "countries", "languages", "people", *EXCLUSION_FILTERS)
MEDIA_VALUES = ("movie", "tv", "series", "variety")
UUID_FORMAT = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
DATE_FORMAT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
COUNTRY_FORMAT = re.compile(r"[A-Z]{2}")
LANGUAGE_FORMAT = re.compile(r"[a-z]{2}")
# (제외 조건, 짝인 포함 조건, 코드 형식). 같은 코드가 양쪽에 있으면 함수가 거절한다(v3 정의서 3.3절)
EXCLUSION_PAIRS = (("countries_none", "countries", COUNTRY_FORMAT), ("languages_none", "languages", LANGUAGE_FORMAT))
SNAKE_FILTERS = frozenset(FILTER_FIELDS.values()) | frozenset(EXCLUSION_FILTERS)
TV_MEDIA = ("tv", "series", "variety")
RATING_RANK = {"ALL": 0, "12": 1, "15": 2, "19": 3}
ROW_KEYS = frozenset(
    {
        "content_id", "content_key", "slot", "media_type", "tv_kind", "title", "year", "genres", "overview", "tags",
        "situations", "runtime_minutes", "seasons", "episodes", "rating", "otts", "cast", "crew", "collection_id",
        "original_language", "vote_count", "score", "score_parts", "filter_evidence", "document_id",
        "document_version", "embedding_id", "embedding_version",
    }
)  # fmt: skip
PRESERVED = ("score_parts", "document_id", "document_version", "embedding_id", "embedding_version")
CANDIDATE_FIELDS = tuple(ROW_KEYS - set(PRESERVED))
TOP_KEYS = ("contract_version", "status", "relevance", "famous", "metadata")
METADATA_KEYS = ("result_count", "semantic_pool_size", "mapping_version", "policy_version", "embedding_profile",
                 "capabilities")  # fmt: skip


@dataclass(frozen=True)
class Contract:
    """검색 함수 한 버전의 호출 계약: 함수 번호, 요청·응답의 contract_version, 보낼 정책 이름."""

    version: int
    contract_version: str
    policy_version: str


V2 = Contract(2, CONTRACT_VERSION, POLICY_VERSION)


def contract_for(settings: Settings) -> Contract:
    """설정이 고른 검색 함수의 계약. 실제 추천과 준비 점검이 같은 값을 쓴다(이슈 #96)."""
    if settings.search_function == "v3":
        from app.search_v3 import CONTRACT_VERSION as V3_VERSION  # search_v3이 이 모듈을 가져오므로 여기서 가져온다

        return Contract(3, V3_VERSION, settings.search_policy_v3)
    return V2


def contract_of(body: dict) -> Contract:
    """이미 검사를 통과한 요청(p_spec)이 어느 계약인지. 응답 검사는 보낸 요청과 같은 계약으로 한다."""
    if body["contract_version"] == CONTRACT_VERSION:
        return V2
    return Contract(3, body["contract_version"], body["policy_version"])


async def call_function(settings: Settings, vector: list[float], body: dict, deadline: datetime) -> dict:
    """요청의 계약에 맞는 검색 함수를 부른다."""
    function = search_v2 if contract_of(body).version == 2 else search_v3
    return await function(settings, vector, body, deadline)


def violation(reason: str) -> SearchError:
    """어댑터와 DB 사이의 계약 불일치. 사용자 입력이나 후보 값을 로그에 남기지 않고 고정 사유 코드만 남긴다."""
    logger.error("Search v2 contract violation: %s", reason)
    return SearchError(503, "COMMON_SERVICE_UNAVAILABLE")


def is_int(value: object) -> bool:
    return type(value) is int


def is_number(value: object) -> bool:
    if type(value) is float:
        return math.isfinite(value)
    return (
        type(value) is int and abs(value) < 10**9
    )  # 점수·부분 점수로 쓸 수 있는 크기만 받는다(큰 정수는 float 변환에서 넘친다)


# ---------------------------------------------------------------- 입력 조립


def build_filters(spec: SearchSpec) -> dict:
    """검색 전 조건을 만든다. 빈 목록 조건과 kids_safe=false만 생략하고 0인 경계값은 보존한다.

    조건을 없애는 일은 하지 않는다: 명시한 null·자료형이 틀린 값·모르는 키는 거절한다. 값 검사는 `validate_body`가
    최종 spec 전체에 대해 한 번 더 한다.
    """
    source = spec.filters
    try:  # 해석 결과와 최종 공개 조건의 원래 모델 규칙(명시 null 불가·자료형·형식·범위)으로 먼저 검사한다
        Filters.model_validate(source)
        PublicConditions.model_validate(spec.conditions)
    except ValidationError:
        raise violation("SOURCE_INVALID") from None
    if any(value is None for value in source.values()):
        raise violation("NULL_FILTER")  # 명시한 null은 해제가 아니다
    for name in UNSUPPORTED_FIELDS:
        if spec.send_titles and name in TITLE_FIELDS:
            continue  # 맨 위 입력으로 따로 보낸다(build_titles). filters에는 넣지 않는다
        value = source.get(name)
        if value is not None and value != []:
            raise violation("UNSUPPORTED_CONDITION_PRESENT")
    unknown = (
        set(source) - set(FILTER_FIELDS) - set(EXCLUSION_FIELDS) - set(UNSUPPORTED_FIELDS) - set(CARRIED_ONLY_FIELDS)
    )
    if unknown:
        raise violation("UNKNOWN_FILTER_KEY")

    conditions = spec.conditions
    runtime_filters = {key: source.get(key) for key in ("runtimeMin", "runtimeMax")}
    runtime_conditions = {key: conditions.get(key) for key in ("minRuntimeMinutes", "maxRuntimeMinutes")}
    if any(v is not None and not is_int(v) for v in runtime_conditions.values()):
        raise violation("RUNTIME_CONDITION_TYPE")
    if runtime_filters["runtimeMin"] != runtime_conditions["minRuntimeMinutes"] or (
        runtime_filters["runtimeMax"] != runtime_conditions["maxRuntimeMinutes"]
    ):
        raise violation("RUNTIME_PATHS_DIFFER")  # 두 시간 경로가 다르면 어느 쪽이 최종인지 알 수 없다
    media = source.get("media")
    if media in TV_MEDIA and any(
        value is not None for value in (*runtime_filters.values(), *runtime_conditions.values())
    ):
        # tv는 러닝타임 데이터가 없어 안내로 끝낼 대상이고, series·variety는 해석 단계가 시간을 없앴어야 한다.
        # 여기서 시간을 몰래 버리지 않고 임베딩·DB 전에 막는다(0도 시간 조건이다).
        raise violation("TV_RUNTIME_PRESENT")

    filters: dict = {}
    for camel, snake in {**FILTER_FIELDS, **EXCLUSION_FIELDS}.items():
        if camel not in source:
            continue
        value = source[camel]
        if snake in LIST_FILTERS and value == []:
            continue  # 빈 목록은 조건이 없는 것이다(함수는 빈 배열을 거절하므로 보내지 않는다)
        if snake == "kids_safe" and value is False:
            continue  # false는 조건을 적용하지 않은 것이다(보내지 않는다)
        filters[snake] = value
    return with_person_credits(filters, source.get("personRefs") or [])


def name_key(name: str) -> str:
    """검색 함수가 인물 이름을 견주는 모양: 띄어쓰기를 지우고 소문자로. 글자 정규화(NFC)는 하지 않는다."""
    return WHITESPACE.sub("", name).lower()


def directed(refs: list) -> list[dict]:
    """감독 역할이 있는 짝(공통 스키마 2절 "감독 역할 `role`")."""
    return [ref for ref in refs if isinstance(ref, dict) and ref.get("role") in CREDIT_ROLES]


def with_person_credits(filters: dict, refs: list) -> dict:
    """감독으로 지정된 인물을 이름 조건에서 빼고 인물 ID 조건으로 보낸다(v3 정의서 3.5절).

    이름도 함께 보내면 함수가 이름으로도 찾아, 그 인물이 출연만 한 작품과 이름이 같은 다른 사람의 작품이 통과한다.
    이름을 빼고 남는 이름이 없으면 `people`을 생략한다(함수는 빈 배열을 거절한다). 역할이 없는 짝은 손대지 않는다.
    해석의 `people`은 그대로 둔다: 검색 입력에서만 뺀다.
    """
    credited = directed(refs)
    if not credited:
        return filters
    # 함수는 이름을 띄어쓰기와 대소문자를 무시하고 견준다(V31의 `lower(regexp_replace(name, '\s', '', 'g'))`).
    # 같은 기준으로 빼야 표기만 다른 감독 이름("봉 준호")이 이름 조건으로 남아 함께 검색되지 않는다
    names = {name_key(ref["name"]) for ref in credited}
    rest = [name for name in filters.get("people", []) if name_key(name) not in names]
    out = {key: value for key, value in filters.items() if key != "people"}
    if rest:
        out["people"] = rest
    out[PERSON_CREDITS] = [{"person_id": ref["personId"], "role": CREDIT_ROLES[ref["role"]]} for ref in credited]
    return out


def titles_sendable(filters: dict) -> bool:
    """해석의 제목 조건을 자르거나 빼지 않고 그대로 보낼 수 있는가(정의서 3.3절의 상한, 3.5절).

    기준 제목이 4개 이상이거나 제목 하나가 200자를 넘으면(띄어쓰기뿐이어도) 보낼 수 없다. 그런 요청은 두 조건을
    모두 넘기지 않고 미지원 조건 안내로 끝낸다(공통 스키마 5.1절 "보낼 수 없는 제목").
    """
    reference, exclude = filters.get("referenceTitles") or [], filters.get("excludeTitles") or []
    return (
        len(reference) <= REFERENCE_TITLES_MAX
        and len(exclude) <= EXCLUDE_TITLES_MAX
        and all(valid_title(title) for title in (*reference, *exclude))
    )


def valid_title(title: object) -> bool:
    return isinstance(title, str) and len(title) <= TITLE_MAX_LENGTH and bool(WHITESPACE.sub("", title))


def valid_credits(value: object) -> bool:
    """인물 ID 조건의 형식(v3 정의서 3.5절): 1~100개, `{person_id, role?}`, 같은 ID는 한 번만."""
    if not isinstance(value, list) or not 1 <= len(value) <= 100:
        return False
    for item in value:
        if not isinstance(item, dict) or not {"person_id"} <= set(item) <= {"person_id", "role"}:
            return False
        if not isinstance(item["person_id"], str) or not PERSON_ID_FORMAT.fullmatch(item["person_id"]):
            return False
        if "role" in item and item["role"] not in CREDIT_ROLES.values():
            return False
    ids = [item["person_id"] for item in value]
    return len(set(ids)) == len(ids)


def title_key(title: str) -> str:
    """검색 함수가 돌려준 제목 원문을 요청 제목과 대조하는 꼴: 빈칸(U+0020)만 없앤다.

    검색 함수의 규칙(정의서 3.5절: 띄어쓰기를 없애고 소문자로 맞춘다)보다 좁다. 이 꼴이 같으면 DB가 어떤 로캘로
    소문자를 만들어도 같은 제목이다. 대소문자(로캘에 따라 영문 I도 다르게 바뀐다)와 다른 공백 문자는 Python과 DB의
    변환이 다를 수 있어 여기서 판정하지 않는다. 바른 응답을 503으로 거절하지 않기 위해서다. 그런 제목의 제외는
    함수가 알려 준 ID 대조와 함수의 시험이 맡는다.
    """
    return title.replace(" ", "")


def build_titles(spec: SearchSpec) -> dict:
    """기준 작품·제목 제외의 맨 위 입력. 넘기지 않는 요청과 제목 조건이 없는 요청은 아무 키도 더하지 않는다."""
    if not spec.send_titles:
        return {}
    extra: dict = {}
    # 해석 결과의 제목 목록은 중복이 없다(Filters 모델이 거절한다). 순서는 해석의 순서 그대로 보낸다
    reference = list(spec.filters.get("referenceTitles") or [])
    exclude = list(spec.filters.get("excludeTitles") or [])
    if reference:
        extra["reference_titles"] = reference
        # 함수에 기본값이 없어 항상 함께 보낸다. 비율이 없거나 0~1 밖이면 validate_body가 보내기 전에 끝낸다
        extra["reference_weight"] = spec.reference_weight
    if exclude:
        extra["exclude_titles"] = exclude
    return extra


def unique(values: list) -> bool:
    """원소가 모두 같은 종류의 단순 값일 때 중복이 없는지 본다(unhashable 값은 먼저 거른 뒤 부른다)."""
    return len(set(values)) == len(values)


def valid_ints(values: object, limit: int, lo: int = 1, hi: int = GENRE_ID_MAX, minimum: int = 0) -> bool:
    return (
        isinstance(values, list)
        and minimum <= len(values) <= limit
        and all(is_int(x) and lo <= x <= hi for x in values)
        and unique(values)
    )


def valid_strings(values: object, limit: int, pattern: re.Pattern | None = None, max_length: int | None = None) -> bool:
    def ok(x: object) -> bool:
        if not isinstance(x, str) or not x:
            return False
        if pattern is not None:
            return bool(pattern.fullmatch(x))
        return max_length is None or len(x) <= max_length

    return isinstance(values, list) and 1 <= len(values) <= limit and all(ok(x) for x in values) and unique(values)


def valid_uuids(values: object, limit: int, minimum: int = 0) -> bool:
    return (
        isinstance(values, list)
        and minimum <= len(values) <= limit
        and all(isinstance(x, str) and UUID_FORMAT.fullmatch(x) for x in values)
        and len({x.lower() for x in values}) == len(values)
    )


def valid_date_range(era: object) -> bool:
    if not isinstance(era, dict) or set(era) != {"from", "to"}:
        return False
    if not all(isinstance(era[k], str) and DATE_FORMAT.fullmatch(era[k]) for k in ("from", "to")):
        return False
    try:
        return date.fromisoformat(era["from"]) <= date.fromisoformat(era["to"])
    except ValueError:
        return False


GROUP_KEYS = frozenset({"group_option_id", "selected_option_ids", "media_types", "must_genre_ids", "any_genre_ids"})
CONTENT_TYPES = frozenset({"MOVIE", "ANIMATION", "VARIETY", "FACTUAL"})
# 유형 조건(`content_types`)을 쓰는지가 계약으로 정해진 매핑 버전(정의서 3.4절). 여기 없는 버전은 매핑 파일을 따른다
CONTENT_TYPES_BY_VERSION = {"genre-map-v1": False, "genre-map-v2": True}


def valid_content_types(values: object) -> bool:
    """유형 조건 값(정의서 3.4절): 네 값 가운데 하나 이상, 중복 없음."""
    return valid_strings(values, 4) and set(values) <= CONTENT_TYPES


def content_types_agree(version: object, present: list[bool]) -> bool:
    """유형 조건이 있고 없음이 매핑 버전과 맞는지. 한 요청·한 파일 안에서는 모두 있거나 모두 없어야 한다."""
    expected = CONTENT_TYPES_BY_VERSION.get(version) if isinstance(version, str) else None
    return len(set(present)) <= 1 and (expected is None or all(x is expected for x in present))


def group_valid(group: object) -> bool:
    """필수 그룹 하나가 v2 입력 계약(정의서 3절)에 맞는지. 유형 조건은 `genre-map-v2`부터 있다(3.4절)."""
    return (
        isinstance(group, dict)
        and set(group) - {"content_types"} == GROUP_KEYS
        and ("content_types" not in group or valid_content_types(group["content_types"]))
        and valid_uuids([group["group_option_id"]], 1, 1)
        and valid_uuids(group["selected_option_ids"], 100, 1)
        and valid_strings(group["media_types"], 2)
        and set(group["media_types"]) <= {"movie", "tv"}
        and valid_ints(group["must_genre_ids"], 50)
        and valid_ints(group["any_genre_ids"], 50, minimum=1)
    )


def validate_body(body: dict, contract: Contract = V2) -> None:
    """최종 p_spec이 입력 계약(v2 정의서 3절·V19, v3 정의서 3절·V28)에 맞는지 본다. 조립 경로와 무관하게 전체를 본다.

    contract는 설정이 고른 계약이다. 버전·정책 이름이 그것과 다르면 보내지 않는다. 취향 입력만 v2와 v3이 다르다.

    맞지 않으면 임베딩·DB를 부르지 않고 끝낸다(DB의 `INVALID_SEARCH_INPUT`을 기다리지 않는다).
    """
    required = {
        "contract_version", "mapping_version", "policy_version", "embedding_profile", "filter_groups", "filters",
        "ott_provider_ids", "excluded_content_ids", "preference", "region", "offer_type", "relevance_limit",
        "famous_limit",
    }  # fmt: skip
    if not isinstance(body, dict) or not required <= set(body) or set(body) - required - set(TITLE_INPUTS):
        # 최상위 release_date_ranges(시대를 필수 필터로 쓰는 조건)는 이 어댑터가 지원하지 않는다. 결과의 날짜
        # 근거 검사가 없어서 보내면 정상 후보도 503이 된다. 필요해질 때 근거 검사와 함께 추가한다(이슈 #50 후속)
        raise violation("BODY_KEYS")
    if (
        body["contract_version"] != contract.contract_version
        or body["policy_version"] != contract.policy_version
        or body["embedding_profile"] != PROFILE
        or body["region"] != "KR"
        or body["offer_type"] != "flatrate"
    ):
        raise violation("BODY_CONSTANTS")
    if not (is_int(body["relevance_limit"]) and 1 <= body["relevance_limit"] <= 100) or not (
        is_int(body["famous_limit"]) and 0 <= body["famous_limit"] <= 100
    ):
        raise violation("LIMIT_RANGE")
    version = body["mapping_version"]
    if not isinstance(version, str) or not version.strip() or len(version) > 100:
        raise violation("VERSION_LENGTH")
    f = body["filters"]
    if not isinstance(f, dict) or set(f) - SNAKE_FILTERS - {PERSON_CREDITS}:
        raise violation("FILTER_KEYS")
    if "media" in f and f["media"] not in MEDIA_VALUES:
        raise violation("MEDIA_VALUE")
    for key in GENRE_FILTERS:
        if key in f and not valid_ints(f[key], 100, minimum=1):
            raise violation("GENRE_FILTER")
    for key, (lo, hi) in INT_RANGES.items():
        if key in f and not (is_int(f[key]) and lo <= f[key] <= hi):
            raise violation("INT_FILTER_RANGE")
    for low, high in RANGE_PAIRS:
        if low in f and high in f and f[low] > f[high]:
            raise violation("RANGE_ORDER")
    if "rating_max" in f and not (isinstance(f["rating_max"], str) and f["rating_max"] in RATING_RANK):
        raise violation("RATING_VALUE")
    if "kids_safe" in f and f["kids_safe"] is not True:
        raise violation("KIDS_SAFE_VALUE")
    if "countries" in f and not valid_strings(f["countries"], 100, COUNTRY_FORMAT):
        raise violation("COUNTRY_FILTER")
    if "languages" in f and not valid_strings(f["languages"], 100, LANGUAGE_FORMAT):
        raise violation("LANGUAGE_FILTER")
    if "people" in f and not valid_strings(f["people"], 100, max_length=100):
        raise violation("PEOPLE_FILTER")
    if contract.version != 3 and any(key in f for key in EXCLUSION_FILTERS):
        raise violation("EXCLUSION_ON_V2")  # v2 함수는 제외 조건을 모른다. 넘길지는 retrieval이 정한다
    if PERSON_CREDITS in f:
        if contract.version != 3:
            raise violation("PERSON_CREDITS_ON_V2")  # v2 함수는 인물 ID 조건을 모른다. 빼고 검색하지 않는다
        if not valid_credits(f[PERSON_CREDITS]):
            raise violation("PERSON_CREDITS_FILTER")
    for excluded, included, form in EXCLUSION_PAIRS:
        if excluded not in f:
            continue
        if not valid_strings(f[excluded], 100, form):
            raise violation("EXCLUSION_FILTER")
        if set(f[excluded]) & set(f.get(included) or []):
            raise violation("EXCLUSION_OVERLAP")  # 함수가 거절하는 해석이다. 부르기 전에 끝낸다(3.3절)

    groups = body["filter_groups"]
    if not isinstance(groups, list) or len(groups) > 20:
        raise violation("GROUPS")
    if not all(group_valid(group) for group in groups):
        raise violation("GROUP_VALUE")
    if not content_types_agree(version, ["content_types" in group for group in groups]):
        raise violation("GROUP_CONTENT_TYPES")  # v1 요청에 유형 조건이 있거나 v2 요청에 없으면 DB가 거절한다

    if not valid_uuids(body["ott_provider_ids"], 100) or not valid_uuids(body["excluded_content_ids"], 1000):
        raise violation("ID_LISTS")
    pref = body["preference"]
    if contract.version == 3:
        from app.search_v3 import preference_valid

        if not preference_valid(pref):
            raise violation("PREFERENCE_VALUE_SHAPE")
    elif (
        not isinstance(pref, dict)
        or set(pref) != {"genre_ids", "release_date_ranges", "genre_enabled", "era_enabled"}
        or not valid_ints(pref["genre_ids"], 100)
        or not isinstance(pref["release_date_ranges"], list)
        or len(pref["release_date_ranges"]) > 100
        or not all(valid_date_range(era) for era in pref["release_date_ranges"])
        or type(pref["genre_enabled"]) is not bool
        or type(pref["era_enabled"]) is not bool
    ):
        raise violation("PREFERENCE_VALUE_SHAPE")
    # 기준 작품과 제목 제외(정의서 3.5절). 있을 때만 검사하고, 없는 요청은 위의 키 집합 그대로다
    if ("reference_titles" in body) != ("reference_weight" in body):
        raise violation("REFERENCE_PAIR")  # 제목과 비율은 함께 넣거나 함께 생략한다
    if "reference_titles" in body:
        weight = body["reference_weight"]
        if (
            not valid_strings(body["reference_titles"], REFERENCE_TITLES_MAX)
            or not all(valid_title(title) for title in body["reference_titles"])
            or type(weight) not in (int, float)
            or not math.isfinite(weight)
            or not 0 <= weight <= 1
        ):
            raise violation("REFERENCE_VALUE")
    if "exclude_titles" in body and (
        not valid_strings(body["exclude_titles"], EXCLUDE_TITLES_MAX)
        or not all(valid_title(title) for title in body["exclude_titles"])
    ):
        raise violation("EXCLUDE_TITLES_VALUE")


GENRE_ENTRY_KEYS = frozenset({"groupOptionId", "selectedOptionId", "mediaTypes", "mustGenreIds", "anyGenreIds"})


def genre_entry_valid(entry: object) -> bool:
    """장르 항목 하나의 형식. 묶을 때 하나로 합쳐져 가려지는 중복 번호·중복 매체도 여기서 거른다.

    `contentTypes`(유형 조건)는 있을 수도 없을 수도 있다. 매핑 버전과 맞는지는 `validate_mapping`이 파일 전체로 본다.
    """
    return (
        isinstance(entry, dict)
        and set(entry) - {"contentTypes"} == GENRE_ENTRY_KEYS
        and ("contentTypes" not in entry or valid_content_types(entry["contentTypes"]))
        and valid_uuids([entry["groupOptionId"]], 1, 1)
        and valid_uuids([entry["selectedOptionId"]], 1, 1)
        and valid_strings(entry["mediaTypes"], 2)
        and set(entry["mediaTypes"]) <= {"movie", "tv"}
        and valid_ints(entry["mustGenreIds"], 50)
        and valid_ints(entry["anyGenreIds"], 50, minimum=1)
    )


def canonical(values: object) -> bool:
    """요청 스키마(`canonical_ids`)와 같은 표기(하이픈 있는 소문자 UUID, 중복 없음)인지."""
    try:
        canonical_ids(values)
    except (TypeError, ValueError, AttributeError):
        return False
    return isinstance(values, list)


def one_spelling(values: set[str]) -> bool:
    """대소문자만 다른 같은 UUID가 섞여 있지 않은지."""
    return len({x.lower() for x in values}) == len(values)


def validate_mapping(rules: dict) -> None:
    """시작할 때 매핑의 장르 전체와 OTT 목록을 실제 요청과 같은 방식으로 검사한다(`load_rules`가 부른다).

    readyz 점검 입력에는 장르가 없어서, 이 검사가 없으면 틀린 장르 항목은 그 장르를 고른 요청에서야 드러난다.
    - 장르 키·활성 OTT ID는 요청이 그대로 비교하는 값이라 요청 스키마와 같은 소문자 표기여야 한다(대문자면 못 고른다).
    - 장르마다 정해진 필드와 형식(`genre_entry_valid`)을 지키고, 그 장르 하나만 고른 요청의 필수 그룹이 v2 입력 계약에
      맞아야 한다. 개수 상한(선택지 100개 등)은 요청 하나의 제한이라 파일 전체에 적용하지 않는다.
    - 유형 조건(`contentTypes`)은 파일 안에서 모두 있거나 모두 없어야 하고, `genre-map-v1`에는 없고 `genre-map-v2`에는
      있어야 한다(정의서 3.4절: 어긋나면 검색이 `MAPPING_VERSION_MISMATCH`로 거절된다).
    - 같은 그룹의 선택지끼리 매체·필수 장르·유형이 같아야 함께 고를 수 있고(`build_groups`가 확인), 같은 그룹 ID를
      대소문자만 다르게 쓰면 한 그룹이 둘로 조립되므로 거절한다. 그룹 안에서 같은 선택지 ID를 대소문자만 다르게 써도
      거절하고, 같은 선택지 ID를 여러 장르가 쓰면 그룹(`groupOptionId`)과 장르 번호(`anyGenreIds`)가 같아야 한다
      (DB 스냅샷은 선택지마다 하나다).
    """
    genres = rules["genres"]
    if not canonical(list(genres)) or not all(genre_entry_valid(e) for e in genres.values()):
        raise violation("MAPPING_GENRE_ENTRY")
    if not content_types_agree(rules["mappingVersion"], ["contentTypes" in entry for entry in genres.values()]):
        raise violation("MAPPING_GENRE_ENTRY")
    if not all(group_valid(group) for identity in genres for group in build_groups([identity], rules)):
        raise violation("MAPPING_GENRE_ENTRY")
    build_groups(list(genres), rules)  # 같은 그룹끼리 합칠 수 없으면 GENRE_MAPPING으로 끝난다
    if not one_spelling({entry["groupOptionId"] for entry in genres.values()}):
        raise violation("MAPPING_GENRE_ENTRY")
    selected: dict[str, set[str]] = {}
    for entry in genres.values():
        selected.setdefault(entry["groupOptionId"], set()).add(entry["selectedOptionId"])
    if not all(one_spelling(spellings) for spellings in selected.values()):
        raise violation("MAPPING_GENRE_ENTRY")  # 함께 고르면 같은 선택지가 두 번 들어가 요청 검증(GROUP_VALUE)에 걸린다
    group_of: dict[str, str] = {}
    for entry in genres.values():
        # DB 스냅샷은 선택지 ID마다 한 줄이라 선택지는 한 그룹에만 속한다.
        # 다른 그룹에 같은 ID가 있으면 검색이 UNKNOWN_OR_INACTIVE_OPTION으로 거절된다
        if (
            group_of.setdefault(entry["selectedOptionId"].lower(), entry["groupOptionId"].lower())
            != entry["groupOptionId"].lower()
        ):
            raise violation("MAPPING_GENRE_ENTRY")
    genres_of: dict[tuple[str, str], set[int]] = {}
    for entry in genres.values():
        key = (entry["groupOptionId"].lower(), entry["selectedOptionId"].lower())
        if genres_of.setdefault(key, set(entry["anyGenreIds"])) != set(entry["anyGenreIds"]):
            # 같은 선택지 ID는 합쳐져 한 번만 DB로 가므로, 장르 번호가 다르면 스냅샷(V16)과 어긋나 검색이 거절된다
            raise violation("MAPPING_GENRE_ENTRY")
    if not canonical(rules["activeOttProviderIds"]):
        raise violation("MAPPING_OTT_IDS")


def build_groups(identities: list[str], rules: dict) -> list[dict]:
    """화면이 확정한 장르(effectiveConditions.genreIds)만 필수 그룹으로 만든다. 선호 장르는 쓰지 않는다.

    값의 형식·상한은 `validate_body`가 최종 spec 전체에 대해 검사한다. 여기서는 매핑을 읽다가 구조가 틀리면 끝낸다.
    """
    groups: dict[str, dict] = {}
    try:
        for identity in identities:
            entry = rules["genres"][identity]
            group = entry["groupOptionId"]
            required, any_genres = entry["mustGenreIds"], entry["anyGenreIds"]
            if not isinstance(required, list) or not isinstance(any_genres, list):
                raise ValueError()  # 문자열·객체가 조용히 빈 목록이 되지 않게 한다
            if not any_genres or not all(is_int(x) for x in [*required, *any_genres]):
                raise ValueError()  # True가 1과 같은 값으로 합쳐지거나 빈 목록이 조용히 지나가지 않게 병합 전에 본다
            required = list(required)  # DB의 매핑 스냅샷과 순서까지 대조하므로 정렬하지 않는다
            media = entry["mediaTypes"]
            current = groups.setdefault(
                group,
                {
                    "group_option_id": group,
                    "selected_option_ids": [],
                    "media_types": media,
                    "must_genre_ids": required,
                    "any_genre_ids": [],
                },
            )
            if current["media_types"] != media or current["must_genre_ids"] != required:
                raise ValueError()  # 같은 그룹의 선택지는 매체·필수 장르가 같아야 합칠 수 있다
            if "contentTypes" in entry:
                # 유형 조건(genre-map-v2부터). DB가 순서를 보지 않으므로 같은 그룹인지도 순서 없이 비교한다
                types = entry["contentTypes"]
                if not isinstance(types, list) or not all(isinstance(x, str) for x in types):
                    raise ValueError()
                if set(current.setdefault("content_types", list(types))) != set(types):
                    raise ValueError()
            elif "content_types" in current:
                raise ValueError()  # 같은 그룹에 유형이 있는 선택지와 없는 선택지가 섞였다
            current["selected_option_ids"] = list(
                dict.fromkeys([*current["selected_option_ids"], entry["selectedOptionId"]])
            )
            current["any_genre_ids"] = sorted(set(current["any_genre_ids"] + any_genres))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise violation("GENRE_MAPPING") from None
    return list(groups.values())


def build_providers(spec: SearchSpec, rules: dict) -> list[str]:
    requested = list(dict.fromkeys(spec.preferences.ottProviderIds)) if spec.preferences else []
    active = rules["activeOttProviderIds"]
    providers = [x for x in requested if x in active]
    if requested and not providers:
        raise SearchError(400, "COMMON_INVALID_INPUT")  # 선택한 OTT가 모두 비활성이다(사용자 선택 문제)
    if len(providers) > 100:
        raise violation("OTT_LIMIT")
    return providers


def build_preference(spec: SearchSpec, rules: dict) -> dict:
    """취향 가산점의 입력(정의서 3.2절). 필터가 아니라 점수다.

    선호 장르는 선택지에 매핑한 개별 장르(`anyGenreIds`)만 쓴다. `mustGenreIds`는 상위 분류의 필수 장르라서 넣으면
    그 장르 하나만 가진 작품도 취향이 일치한 것으로 계산된다(함수는 겹침 하나로 0.7을 준다). 선호 시대는 매핑한 날짜
    구간이다. 등록되지 않은 선택지는 빈 취향으로 바꾸지 않고 구성 실패로 끝낸다. 매핑에서 `{"noPreference": true}`로
    표시한 선택지("상관없어요")는 구간을 만들지 않으며, 그것만 고르면 구간이 비어 시대 가산점이 꺼진다(ERD v1.1).
    """
    genre_ids = preference_genre_ids(spec, rules)
    ranges: list[dict] = []
    if spec.preferences:
        try:
            for identity in spec.preferences.eraIds:
                era = rules["eras"][identity]
                kind = era_kind(era)
                if kind is None:
                    raise ValueError()  # 모르는 키·잘못된 날짜·true가 아닌 표식을 조용히 버리지 않는다
                if kind == "none":
                    continue  # 상관없어요: 날짜 구간을 만들지 않는다. 구체적인 시대가 함께 있으면 그 시대만 반영한다
                value = {"from": era["from"], "to": era["to"]}
                if value not in ranges:  # 같은 구간으로 매핑된 여러 선택지는 한 번만 보낸다
                    ranges.append(value)
        except (KeyError, TypeError, ValueError):
            raise violation("PREFERENCE_MAPPING") from None
    return {
        "genre_ids": genre_ids,
        "release_date_ranges": ranges,
        "genre_enabled": bool(genre_ids) and not spec.genre_explicit,
        "era_enabled": bool(ranges) and not spec.era_explicit,
    }


def preference_genre_ids(spec: SearchSpec, rules: dict) -> list[int]:
    """선호 장르 선택지를 매핑한 개별 장르 번호(정렬, 중복 없음). v2·v3이 같은 규칙을 쓴다(v3 정의서 3.1절).

    등록되지 않은 선택지나 장르가 없는 선택지는 빈 취향으로 바꾸지 않고 구성 실패로 끝낸다.
    """
    genre_ids: list[int] = []
    if spec.preferences:
        try:
            for identity in spec.preferences.genreIds:
                option_genres = rules["genres"][identity]["anyGenreIds"]
                if (
                    not isinstance(option_genres, list)
                    or not option_genres
                    or not all(is_int(x) for x in option_genres)
                ):
                    raise ValueError()  # 장르가 없는 선호 선택지는 조용히 끄지 않고 매핑 결함으로 끝낸다
                genre_ids.extend(option_genres)
        except (KeyError, TypeError, ValueError):
            raise violation("PREFERENCE_MAPPING") from None
    try:
        return sorted(set(genre_ids))
    except TypeError:
        raise violation("PREFERENCE_MAPPING") from None


def build_search_spec(spec: SearchSpec, rules: dict, contract: Contract = V2) -> dict:
    """검색 함수의 p_spec. 임베딩·DB를 부르기 전에 만들어 계약에 맞지 않으면 거기서 끝낸다."""
    try:
        return _build_search_spec(spec, rules, contract)
    except (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError):
        raise violation("INPUT_UNEXPECTED") from None  # 예상 밖 입력도 미처리 예외가 아니라 계약 위반이다


def _build_search_spec(spec: SearchSpec, rules: dict, contract: Contract) -> dict:
    excluded = list(dict.fromkeys(spec.excluded_ids))
    try:
        canonical_ids(excluded)
    except ValueError:
        raise violation("EXCLUDED_IDS") from None
    if len(excluded) > 1000:
        raise violation("EXCLUDED_LIMIT")
    genre_identities = spec.conditions.get("genreIds") or []
    mapping_version = rules["mappingVersion"]
    body = {
        "contract_version": contract.contract_version,
        "mapping_version": mapping_version,
        "policy_version": contract.policy_version,
        "embedding_profile": PROFILE,
        "filter_groups": build_groups(genre_identities, rules),
        "filters": build_filters(spec),
        # 최상위 release_date_ranges(시대를 필수 필터로 쓰는 조건)는 현재 공개 조건에 시대 선택이 없어 보내지 않는다.
        "ott_provider_ids": build_providers(spec, rules),
        "excluded_content_ids": excluded,
        "preference": build_preference(spec, rules) if contract.version == 2 else v3_preference(spec, rules),
        "region": "KR",
        "offer_type": "flatrate",
        "relevance_limit": RELEVANCE_LIMIT,
        "famous_limit": FAMOUS_LIMIT,
        **build_titles(spec),
    }
    validate_body(body, contract)  # 조립 경로와 무관하게 최종 spec 전체를 본다. 어긋나면 임베딩·DB 호출 전에 끝난다
    # DB의 기준은 octet_length(p_spec::text)다. jsonb 텍스트와 같은 구분자·비ASCII 표기로 센다(최종 판정은 DB)
    if len(json.dumps(body, ensure_ascii=False).encode()) > SPEC_MAX_BYTES:
        raise violation("SPEC_TOO_LARGE")
    return body


def v3_preference(spec: SearchSpec, rules: dict) -> dict:
    from app.search_v3 import build_preference as build_v3

    return build_v3(spec, rules)


# ---------------------------------------------------------------- 응답 검증


def expected_applied(body: dict) -> set[str]:
    names = set(body["filters"])
    # exclude_titles는 조건이라 적용 조건에 든다. reference_titles는 질의를 바꾸는 입력이라 들지 않는다(정의서 5절)
    for key in ("filter_groups", "ott_provider_ids", "excluded_content_ids", "exclude_titles"):
        if body.get(key):
            names.add(key)
    return names


def allowed_preferences(preference: dict) -> list[float]:
    """취향 = 0.7 × 장르 일치 + 0.3 × 시대 일치(꺼진 항목은 0). 가능한 값은 일치 여부의 조합뿐이다."""
    genre_on = preference["genre_enabled"] and bool(preference["genre_ids"])
    era_on = preference["era_enabled"] and bool(preference["release_date_ranges"])
    return [0.7 * g + 0.3 * e for g in ((0, 1) if genre_on else (0,)) for e in ((0, 1) if era_on else (0,))]


def int_list(value: object) -> bool:
    return isinstance(value, list) and all(is_int(x) for x in value) and unique(value)


def str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) and x for x in value) and unique(value)  # minLength 1


def check_evidence(key: str, value: object, row: dict, body: dict) -> bool:
    """적용한 조건마다 이 작품의 실제 값이 요청 조건을 만족하는지 본다(정의서 5절 표). 자료형이 틀리면 불일치다."""
    f = body["filters"]
    if key == "media":
        if f["media"] in TV_MEDIA[1:]:
            return row["media_type"] == "tv" and row["tv_kind"] == f["media"] and value == row["tv_kind"]
        return row["media_type"] == f["media"] and value == row["media_type"]
    if key == "genres_any":
        return int_list(value) and bool(value) and set(value) <= set(f[key])
    if key == "genres_all":
        return int_list(value) and sorted(value) == sorted(f[key])
    if key in ("genres_none", "countries_none"):
        return value == []  # 빼는 조건을 통과한 작품은 일치한 값이 없다(v3 정의서 3.3절). 국가 목록은 후보에 없다
    if key == "languages_none":
        # 후보의 원어로 직접 대조할 수 있다(3.4절). 원어가 없는 작품(null)은 통과한다
        return value == [] and row["original_language"] not in f[key]
    if key in ("runtime_min", "runtime_max"):
        return is_int(value) and value == row["runtime_minutes"] and _bound(key, value, f[key])
    if key in ("seasons_min", "seasons_max"):
        return is_int(value) and value == row["seasons"] and _bound(key, value, f[key])
    if key in ("episodes_min", "episodes_max"):
        return is_int(value) and value == row["episodes"] and _bound(key, value, f[key])
    if key in ("release_year_min", "release_year_max"):
        # 후보의 year는 공개일의 연도다. 근거와 같은 값이어야 하고 요청의 양쪽 경계 중 이 경계를 만족해야 한다
        return is_int(value) and value == row["year"] and _bound(key, value, f[key])
    if key == "rating_max":
        return (
            isinstance(value, str)
            and value == row["rating"]
            and value in RATING_RANK
            and RATING_RANK[value] <= RATING_RANK[f[key]]
        )
    if key == "kids_safe":
        return value == "ALL" and row["rating"] == "ALL"
    if key == "languages":
        return value == [row["original_language"]] and row["original_language"] in f[key]  # 작품의 원어와 같은 값만
    if key == "countries":
        return str_list(value) and bool(value) and set(value) <= set(f[key])
    if key == "people":
        # 인물 ID 조건과 함께 보낸 요청에서는 작품이 한쪽에만 맞을 수 있어 빈 배열도 온다(v3 정의서 3.5절).
        # 둘 다 비었는지는 check_row가 본다
        return str_list(value) and (bool(value) or PERSON_CREDITS in f) and set(value) <= set(f[key])
    if key == PERSON_CREDITS:
        # 요청한 항목 가운데 이 작품과 일치한 항목을 받은 모양 그대로, 요청 순서로 돌려준다
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            return False
        return value == [item for item in f[key] if item in value] and (bool(value) or "people" in f)
    if key == "ott_provider_ids":
        return str_list(value) and bool(value) and set(value) <= set(body["ott_provider_ids"])
    if key == "excluded_content_ids":
        return value is False and row["content_id"] not in body["excluded_content_ids"]
    if key == "exclude_titles":
        return value is False  # 통과한 작품은 항상 false다. 실제로 빠졌는지는 title_matches의 ID와 대조한다
    if key == "filter_groups":
        wanted = {g["group_option_id"] for g in body["filter_groups"]}
        return str_list(value) and bool(value) and set(value) <= wanted
    return False  # 요청하지 않은 조건의 근거(release_date_ranges 포함)는 받지 않는다


def _bound(key: str, value: int, limit: int) -> bool:
    return value >= limit if key.endswith("_min") else value <= limit


def check_row(row: object, slot: str, body: dict, applied: set[str]) -> Candidate:
    contract = contract_of(body)
    if not isinstance(row, dict) or set(row) != ROW_KEYS or row["slot"] != slot:
        raise violation("ROW_SHAPE")
    parts = row["score_parts"]
    if (
        not isinstance(parts, dict)
        or set(parts) != {"semantic", "popularity", "preference"}
        or not is_number(row["score"])
        or not is_number(parts["semantic"])
        or not is_number(parts["preference"])
    ):
        raise violation("SCORE_SHAPE")
    semantic, preference, score = parts["semantic"], parts["preference"], row["score"]
    if not -TOLERANCE <= semantic <= 1 + TOLERANCE:
        raise violation("SEMANTIC_RANGE")
    if contract.version == 3:
        from app.search_v3 import preference_ok

        if not preference_ok(preference, body["preference"], contract.policy_version):
            raise violation("PREFERENCE_VALUE")
    elif not any(
        math.isclose(preference, ok, abs_tol=TOLERANCE, rel_tol=0) for ok in allowed_preferences(body["preference"])
    ):
        raise violation("PREFERENCE_VALUE")
    if slot == "relevance":
        popularity = parts["popularity"]
        if not is_number(popularity) or not -TOLERANCE <= popularity <= 1 + TOLERANCE:
            raise violation("POPULARITY_RANGE")
        expected = 0.85 * semantic + 0.15 * popularity + 0.20 * preference
    else:
        if parts["popularity"] is not None:
            raise violation("FAMOUS_POPULARITY")
        expected = semantic + 0.20 * preference
    if checks_sum(contract):
        if not math.isclose(score, expected, abs_tol=TOLERANCE, rel_tol=0):
            raise violation("SCORE_SUM")
    else:
        from app.search_v3 import score_in_range

        if not score_in_range(score):
            raise violation("SCORE_RANGE")  # 식을 몰라도 지켜지는 범위(F-96-003)
    for key in ("document_id", "embedding_id"):
        if not isinstance(row[key], str) or not row[key].isascii() or not row[key].isdigit() or row[key][0] == "0":
            raise violation("TRACE_ID")
    for key in ("document_version", "embedding_version"):
        if not is_int(row[key]) or row[key] < 1:
            raise violation("TRACE_VERSION")
    evidence = row["filter_evidence"]
    if not isinstance(evidence, dict) or set(evidence) != applied:
        raise violation("EVIDENCE_KEYS")
    if not all(check_evidence(key, evidence[key], row, body) for key in applied):
        raise violation("EVIDENCE_VALUE")
    if PERSON_CREDITS in applied and "people" in applied and not (evidence["people"] or evidence[PERSON_CREDITS]):
        raise violation("EVIDENCE_PEOPLE_EMPTY")  # 통과한 작품은 이름과 인물 ID 가운데 하나 이상에 맞는다
    if (row["media_type"] == "tv") != (row["tv_kind"] is not None):
        raise violation("TV_KIND")
    fields = {key: row[key] for key in CANDIDATE_FIELDS}
    fields["score"] = float(score)
    try:
        candidate = Candidate(**fields)  # 출연자 전체를 계약 형식으로 검증한다
    except (ValidationError, ValueError, TypeError):
        raise violation("CANDIDATE_MODEL") from None
    return candidate.model_copy(update={"cast": candidate.cast[:3]})  # recommend는 앞의 3명만 쓴다(정의서 5절)


def check_order(rows: list[dict]) -> None:
    """점수 내림차순, 같으면 vote_count 많은 쪽, 그래도 같으면 content_id가 작은 쪽(정의서 4절)."""
    for before, after in zip(rows, rows[1:], strict=False):
        if after["score"] > before["score"]:  # 허용 오차는 점수 합 비교에만 쓴다. 순서는 반환된 값 그대로 본다
            raise violation("ORDER")
        if after["score"] == before["score"]:
            first, second = (before["vote_count"] or 0), (after["vote_count"] or 0)
            if second > first or (second == first and after["content_id"] < before["content_id"]):
                raise violation("TIE_ORDER")


def check_title_matches(metadata: dict, body: dict) -> tuple[list[str | None] | None, set[str]]:
    """`metadata.title_matches`를 요청과 대조한다(정의서 5절). 기준 작품으로 고른 ID 목록과 제목으로 뺀 ID를 돌려준다.

    제목 입력이 있는 요청의 응답에만 있어야 하고, 그 안의 묶음은 요청에 넣은 입력과 같아야 하며, 제목은 요청의
    순서 그대로다. 기준 작품을 넣지 않은 요청이면 첫 값은 None이다.
    """
    wanted = {name for name, key in (("reference", "reference_titles"), ("exclude", "exclude_titles")) if key in body}
    if not wanted:
        return None, set()  # check_metadata가 키 집합을 이미 봤다(title_matches가 있으면 거기서 끝난다)
    matches = metadata["title_matches"]
    if not isinstance(matches, dict) or set(matches) != wanted:
        raise violation("TITLE_MATCHES_SHAPE")
    reference: list[str | None] | None = None
    if "reference" in wanted:
        rows = matches["reference"]
        if not isinstance(rows, list) or len(rows) != len(body["reference_titles"]):
            raise violation("TITLE_MATCHES_REFERENCE")
        reference = []
        for row, title in zip(rows, body["reference_titles"], strict=True):
            if not isinstance(row, dict) or set(row) != {"title", "content_id"} or row["title"] != title:
                raise violation("TITLE_MATCHES_REFERENCE")
            found = row["content_id"]
            if found is not None and not (isinstance(found, str) and UUID_FORMAT.fullmatch(found)):
                raise violation("TITLE_MATCHES_REFERENCE")
            reference.append(found.lower() if found else None)
    excluded: set[str] = set()
    if "exclude" in wanted:
        rows = matches["exclude"]
        if not isinstance(rows, list) or len(rows) != len(body["exclude_titles"]):
            raise violation("TITLE_MATCHES_EXCLUDE")
        for row, title in zip(rows, body["exclude_titles"], strict=True):
            if (
                not isinstance(row, dict)
                or set(row) != {"title", "content_ids"}
                or row["title"] != title
                or not valid_uuids(row["content_ids"], 10**6)
            ):
                raise violation("TITLE_MATCHES_EXCLUDE")
            excluded.update(found.lower() for found in row["content_ids"])
    return reference, excluded


def checks_sum(contract: Contract) -> bool:
    """점수 합을 검사하는가. v2와 v3 기본 정책만 식을 안다.

    v3의 다른 정책은 응답에 가중치가 없어 합만 건너뛴다(L-253).
    """
    if contract.version == 2:
        return True
    from app.search_v3 import DEFAULT_POLICY

    return contract.policy_version == DEFAULT_POLICY


def check_metadata(raw: dict, body: dict, applied: set[str]) -> dict:
    metadata = raw["metadata"]
    contract = contract_of(body)
    keys = set(METADATA_KEYS) | ({"title_matches"} if any(key in body for key in TITLE_INPUTS) else set())
    if contract.version == 3:
        keys.add("preference_basis")  # v3 정의서 5절: 모든 응답에 있다
    if not isinstance(metadata, dict) or set(metadata) != keys:
        # result.schema.json: additionalProperties false. title_matches는 제목 입력이 있는 요청의 응답에만 있다
        raise violation("METADATA_SHAPE")
    if (
        metadata["mapping_version"] != body["mapping_version"]
        or metadata["policy_version"] != contract.policy_version
        or metadata["embedding_profile"] != PROFILE
    ):
        raise violation("METADATA_VERSION")
    if contract.version == 3:
        from app.search_v3 import basis_ok

        if not basis_ok(metadata["preference_basis"], body["preference"]):
            raise violation("PREFERENCE_BASIS")
    count, pool = metadata["result_count"], metadata["semantic_pool_size"]
    relevance, famous = raw["relevance"], raw["famous"]
    if (
        not isinstance(count, dict)
        or set(count) != {"relevance", "famous"}
        or not is_int(count["relevance"])
        or not is_int(count["famous"])
        or count != {"relevance": len(relevance), "famous": len(famous)}
    ):
        raise violation("RESULT_COUNT")
    if not is_int(pool) or not len(relevance) <= pool <= 100:
        raise violation("POOL_SIZE")
    capabilities = metadata["capabilities"]
    if (
        not isinstance(capabilities, dict)
        or set(capabilities) != {"filters", "applied_filters"}
        or not str_list(capabilities["filters"])
        or not str_list(capabilities["applied_filters"])
    ):
        raise violation("CAPABILITIES_SHAPE")
    if set(capabilities["applied_filters"]) != applied:
        raise violation("APPLIED_FILTERS")  # 요청에 적은 조건과 함수가 적용했다고 한 조건이 같아야 한다(0건도 같다)
    if not applied <= set(capabilities["filters"]):
        raise violation("CAPABILITIES_FILTERS")
    if any(key in body for key in TITLE_INPUTS) and not TITLE_CAPABILITIES <= set(capabilities["filters"]):
        # 제목 입력을 처리한 함수는 두 이름을 모두 알린다(5절). reference_titles는 applied_filters에 없어 따로 본다
        raise violation("CAPABILITIES_TITLES")
    return metadata


def parse_result(raw: object, body: dict) -> CandidateSet:
    """검색 함수의 반환을 검증해 후보 묶음으로 바꾼다. 하나라도 어긋나면 전체를 503으로 끝낸다."""
    try:
        return _parse_result(raw, body)
    except (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError):
        raise violation("RESULT_UNEXPECTED") from None  # 예상 밖 구조도 미처리 예외가 아니라 계약 위반이다


def _parse_result(raw: object, body: dict) -> CandidateSet:
    if (
        not isinstance(raw, dict)
        or set(raw) != set(TOP_KEYS)
        or raw["contract_version"] != body["contract_version"]
        or raw["status"] != "OK"
        or not isinstance(raw["relevance"], list)
        or not isinstance(raw["famous"], list)
    ):
        raise violation("RESULT_SHAPE")
    if len(raw["relevance"]) > body["relevance_limit"] or len(raw["famous"]) > body["famous_limit"]:
        raise violation("LIMIT_EXCEEDED")
    applied = expected_applied(body)
    metadata = check_metadata(raw, body, applied)
    rows = [(slot, row) for slot in ("relevance", "famous") for row in raw[slot]]
    candidates = {"relevance": [], "famous": []}
    for slot, row in rows:
        candidates[slot].append(check_row(row, slot, body, applied))
    check_order(raw["relevance"])
    check_order(raw["famous"])
    for slot in ("relevance", "famous"):
        collections = [c.collection_id for c in candidates[slot] if c.collection_id is not None]
        if len(set(collections)) != len(collections):
            raise violation("COLLECTION_DUPLICATE")  # 같은 영화 시리즈는 한 편만
    for key in ("document_id", "embedding_id"):
        ids = [row[key] for _, row in rows]
        if len(set(ids)) != len(ids):
            raise violation("TRACE_DUPLICATE")
    excluded = set(body["excluded_content_ids"])
    if any(c.content_id in excluded for slot in candidates.values() for c in slot):
        raise violation("EXCLUDED_RETURNED")
    reference, title_excluded = check_title_matches(metadata, body)
    matched = title_excluded | {found for found in reference or [] if found}
    if any(c.content_id.lower() in matched for slot in candidates.values() for c in slot):
        raise violation("TITLE_MATCH_RETURNED")  # 기준 작품과 제목으로 뺀 작품은 후보에 나오지 않는다(3.5절)
    asked = {title_key(title) for key in ("reference_titles", "exclude_titles") for title in body.get(key, [])}
    if asked and any(title_key(row["title"]) in asked for _, row in rows):
        # 함수가 알려 준 ID에 없어도, 후보의 제목이 요청한 제목과 같으면 빠졌어야 할 작품이다(일치한 작품 전부를 뺀다).
        # 여기서 볼 수 있는 것은 후보의 표시 제목뿐이고, DB와 판정이 같다고 보장되는 꼴만 본다(title_key).
        # 후보 모델이 다듬기 전의 원문(row)을 쓴다. 원제·별칭·대소문자만 다른 작품의 제외는 함수의 시험이 맡는다
        raise violation("TITLE_MATCH_RETURNED")
    reference_missing = reference is not None and not any(reference)
    if reference_missing and (rows or metadata["semantic_pool_size"] != 0):
        raise violation("REFERENCE_MISSING_NOT_EMPTY")  # 하나도 찾지 못했으면 함수는 검색하지 않는다(3.5절)
    record = {
        "semantic_pool_size": metadata["semantic_pool_size"],
        "applied_filters": sorted(applied),
        "candidates": [
            {"content_id": row["content_id"], "slot": slot, **{key: row[key] for key in PRESERVED}}
            for slot, row in rows
        ],
    }
    if "preference_basis" in metadata:
        record["preference_basis"] = metadata["preference_basis"]  # 개수·비율뿐이라 남겨도 된다(작품 ID 없음)
    try:
        return CandidateSet(
            relevance=candidates["relevance"],
            famous=candidates["famous"],
            mapping_version=metadata["mapping_version"],
            policy_version=metadata["policy_version"],
            embedding_profile=metadata["embedding_profile"],
            search_record=record,
            reference_missing=reference_missing,
        )
    except (ValidationError, ValueError):
        raise violation("CANDIDATE_SET") from None


# ---------------------------------------------------------------- 공급자


def stage(started: float, attempts: int) -> dict:
    return {
        "attempts": attempts,
        "latencyMs": round((time.monotonic() - started) * 1000, 1),
        "inputTokens": None,
        "outputTokens": None,
        "estimatedCostUsd": None,
    }


class SearchV2Source:
    """CandidateSource 구현. 임베딩 → 검색 함수 호출 → 검증·변환. 마감은 호출한 쪽이 정한 값을 그대로 쓴다.

    부르는 함수(v2·v3)와 정책은 설정이 정한다(`contract_for`). 이름은 v2 때부터 쓰던 것을 그대로 둔다."""

    def __init__(self, app: FastAPI, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    def rules(self) -> dict:
        """readiness 점검이 고정한 매핑 스냅샷이 있으면 그것을, 없으면 파일을 읽는다."""
        return getattr(self.app.state, "mapping_rules", None) or load_rules(self.settings)

    async def fetch(
        self,
        spec: SearchSpec,
        deadline: datetime,
        exclusions_now: Callable[[], frozenset[str]] | None = None,
        credits_now: Callable[[], bool] | None = None,
    ) -> CandidateSet:
        """exclusions_now는 지금 넘겨도 되는 제외 칸(retrieval.exclusions_sendable)을 다시 묻는 함수다.

        넘길 칸은 임베딩 전에 정하지만, 그 사이 준비 점검이 실패하거나 오래되면 더는 넘기지 않는다. 함수를 부르기
        직전에 다시 물어 빠진 칸만 입력에서 뺀다(새로 더하지 않는다). 질의 문장은 같아 다시 임베딩하지 않는다.

        credits_now는 지금 인물 ID 조건을 보내도 되는지(retrieval.credits_supported)를 다시 묻는 함수다. 안 되면
        제외 칸처럼 빼지 않고 503으로 끝낸다: 빼면 감독이 연출하지 않은 작품이 나간다(v3 정의서 3.5절).
        """
        remaining(deadline)  # 이미 지났으면 504
        rules, contract = self.rules(), contract_for(self.settings)
        body = build_search_spec(spec, rules, contract)  # 맞지 않으면 임베딩·DB 전에 끝난다
        started = time.monotonic()
        vector, attempts = await embed(self.app, self.settings, spec.query, deadline, spec.trace)
        embedding = stage(started, attempts)
        if exclusions_now is not None:
            allowed = exclusions_now()
            stale = [camel for camel in EXCLUSION_FIELDS if camel in spec.filters and camel not in allowed]
            if stale:
                kept = {key: value for key, value in spec.filters.items() if key not in stale}
                body = build_search_spec(spec.model_copy(update={"filters": kept}), rules, contract)
        if PERSON_CREDITS in body["filters"] and credits_now is not None and not credits_now():
            raise violation("PERSON_CREDITS_UNSUPPORTED")
        started = time.monotonic()
        raw = await call_function(self.settings, vector, body, deadline)
        searched = stage(started, 1)
        result = parse_result(raw, body)
        remaining(deadline)  # 검증하는 동안 마감이 지났으면 정상 후보(또는 정상 0건)로 돌려주지 않고 504로 끝낸다
        return result.model_copy(update={"execution": {"embedding": embedding, "search": searched}})
