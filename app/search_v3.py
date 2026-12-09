"""검색 함수 v3(`rag.search_contents_v3`)에서만 다른 부분 (이슈 #96).

정본: ureka-docs `db/erd-v1.1/18_검색함수_v3_인터페이스_정의서.md`(취향 입력 3.1절, 점수 4절, 반환 5절, 전환 7절),
요청·결과 schema `db/erd-v1.1/검색함수_계약/v3/`. 필터·그룹·제목·후보 검사는 v2와 같아서 `search_v2.py`가 맡는다.

- 취향 입력 6키: 선호 장르, 선호 국가, 클릭 요약(`clicks`·`ignored_content_ids`), 끄는 표시 두 개. 시대는 없다.
- 끄는 표시는 "이번 질문이 그 조건을 정했는가"만 뜻한다(3.1절). 온보딩에서 고르지 않은 것만으로는 끄지 않는다.
  장르는 v2와 같은 명시 판정(`SearchSpec.genre_explicit`), 국가는 최종 포함 나라 필터가 있으면 끈다(L-254).
- 취향 값은 0~1의 연속 값이다. 장르·국가가 모두 꺼졌으면 0이다.
- 점수 합은 기본 정책(`rag-rerank-v3`)일 때만 검사한다. 다른 정책은 응답에 가중치가 없어 합만 건너뛴다(L-253).

클릭 요약의 작품 ID는 회원의 행동 기록이다. 검색 입력에만 넣고 로그·오류·추적에 싣지 않는다. 검사 실패는
`search_v2.violation`의 고정 사유 코드만 남긴다.
"""

import math
import re
from datetime import datetime

from app.candidates import SearchSpec
from app.search_v2 import (
    COUNTRY_FORMAT,
    TOLERANCE,
    is_int,
    is_number,
    preference_genre_ids,
    valid_ints,
    valid_strings,
    valid_uuids,
)

CONTRACT_VERSION = "rag-search-v3"
DEFAULT_POLICY = "rag-rerank-v3"  # 정책 표의 출발값(v3 정의서 4.4절). 점수 합 검사는 이 정책의 식만 안다
# 기본 정책의 취향 = 0.7 × 장르 항 + 0.3 × 국가 항(4절·4.4절). 꺼진 항은 0이라 켜진 항의 비율 합이 취향의 상한이다
DEFAULT_GENRE_SHARE, DEFAULT_COUNTRY_SHARE = 0.7, 0.3
# 다른 정책도 V6 제약(의미 + 인지도 = 1)과 취향 비중·취향 값 0~1 때문에 총점은 0~2다(관련도·유명작 모두)
SCORE_MAX = 2.0
PREFERENCE_KEYS = frozenset(
    {"genre_ids", "country_codes", "clicks", "ignored_content_ids", "genre_enabled", "country_enabled"}
)
COUNTRIES_MAX = 100
CLICKS_MAX = 30
WEIGHT_RANGE = (1, 100)
IGNORED_MAX = 200
BASIS_KEYS = frozenset({"clicked_count", "genre_trust", "country_trust", "base_rates_counted_at"})
COUNTED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


def build_preference(spec: SearchSpec, rules: dict) -> dict:
    """취향 가산점의 입력(v3 정의서 3.1절). 클릭 요약은 키 이름만 snake_case로 바꾸고 값은 고치지 않는다.

    클릭 요약이 없거나 두 목록이 모두 비면 둘 다 빈 배열이다. `version`·`computedAt`은 넘기지 않는다.
    """
    click = spec.click_preference
    return {
        "genre_ids": preference_genre_ids(spec, rules),
        "country_codes": list(spec.preferences.countryCodes) if spec.preferences else [],
        "clicks": [{"content_id": c.contentId, "weight": c.weight} for c in click.clicks] if click else [],
        "ignored_content_ids": list(click.ignoredContentIds) if click else [],
        # 이번 질문이 장르를 정했으면 끈다(v2와 같은 판정). 온보딩 장르가 비어도 클릭 취향을 위해 켜 둔다
        "genre_enabled": not spec.genre_explicit,
        # 이어진 조건까지 포함한 최종 포함 나라가 있으면 후보가 이미 그 나라로 좁혀지므로 끈다. 뺄 나라만 있으면 켠다
        "country_enabled": not spec.filters.get("countries"),
    }


def preference_valid(pref: object) -> bool:
    """취향 입력이 v3 요청 schema와 V28의 입력 검사에 맞는가. 클릭 ID 중복·두 목록의 겹침도 보내기 전에 막는다."""
    if not isinstance(pref, dict) or set(pref) != PREFERENCE_KEYS:
        return False
    countries, clicks, ignored = pref["country_codes"], pref["clicks"], pref["ignored_content_ids"]
    if (
        not valid_ints(pref["genre_ids"], 100)
        or not (countries == [] or valid_strings(countries, COUNTRIES_MAX, COUNTRY_FORMAT))
        or type(pref["genre_enabled"]) is not bool
        or type(pref["country_enabled"]) is not bool
        or not valid_uuids(ignored, IGNORED_MAX)
        or not isinstance(clicks, list)
        or len(clicks) > CLICKS_MAX
    ):
        return False
    low, high = WEIGHT_RANGE
    if not all(
        isinstance(c, dict)
        and set(c) == {"content_id", "weight"}
        and is_int(c["weight"])
        and low <= c["weight"] <= high
        for c in clicks
    ):
        return False
    clicked = [c["content_id"] for c in clicks]
    if not valid_uuids(clicked, CLICKS_MAX):
        return False  # 형식과 중복(대소문자 무시)
    return not {x.lower() for x in clicked} & {x.lower() for x in ignored}


def preference_ok(value: float, pref: dict, policy: str) -> bool:
    """후보의 취향 점수가 가능한 값인가(v3 정의서 4절): 0~1, 장르·국가가 모두 꺼졌으면 0.

    기본 정책은 켜진 항의 비율 합을 넘지 않는다(장르만 켜면 0.7, 국가만 켜면 0.3). 다른 정책은 항의 비율을 응답에서
    알 수 없어 0~1만 본다.
    """
    if not -TOLERANCE <= value <= 1 + TOLERANCE:
        return False
    if not pref["genre_enabled"] and not pref["country_enabled"]:
        return math.isclose(value, 0, abs_tol=TOLERANCE)
    if policy == DEFAULT_POLICY:
        limit = DEFAULT_GENRE_SHARE * pref["genre_enabled"] + DEFAULT_COUNTRY_SHARE * pref["country_enabled"]
        return value <= limit + TOLERANCE
    return True


def score_in_range(score: float) -> bool:
    """점수 합을 검사하지 않는 정책의 총점 범위(0~2)."""
    return -TOLERANCE <= score <= SCORE_MAX + TOLERANCE


def basis_ok(basis: object, pref: dict) -> bool:
    """metadata.preference_basis(v3 정의서 5절): 누른 작품 수, 신뢰도 둘, 기준 비율을 센 시각.

    누른 작품 수는 보낸 클릭 수보다 클 수 없다(작품 표에 없는 ID는 함수가 빼고 센다). 누른 작품이 0편이면 두 신뢰도는
    정책과 상관없이 0이다(4.3절). 기준 비율 시각은 실제로 있는 UTC 시각이어야 한다.
    """
    if not (
        isinstance(basis, dict)
        and set(basis) == BASIS_KEYS
        and isinstance(basis["base_rates_counted_at"], str)
        and COUNTED_AT.fullmatch(basis["base_rates_counted_at"]) is not None
    ):
        return False
    try:
        datetime.strptime(basis["base_rates_counted_at"], "%Y-%m-%dT%H:%M:%SZ")  # 2026-02-30·99시 같은 값
    except ValueError:
        return False
    if basis["clicked_count"] == 0 and not all(
        is_number(basis[key]) and math.isclose(basis[key], 0, abs_tol=TOLERANCE)
        for key in ("genre_trust", "country_trust")
    ):
        return False
    return (
        is_int(basis["clicked_count"])
        and 0 <= basis["clicked_count"] <= len(pref["clicks"])
        and all(
            is_number(basis[key]) and -TOLERANCE <= basis[key] <= 1 + TOLERANCE
            for key in ("genre_trust", "country_trust")
        )
    )
