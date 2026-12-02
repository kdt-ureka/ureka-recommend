"""미지원 조건 안내(CONDITION_NOTICE) 판정 (공통 스키마 5.1절).

검색 직전에 최종 조건을 보고, DB 검색으로 처리할 수 없는 조건이 남았는지 하나만 고른다. 문구는 chat이
messageCode로 조립하므로 여기서는 코드만 다룬다. 조건을 임의로 빼고 검색하지 않는다.
"""

from typing import Literal, get_args

from pydantic import BaseModel

Code = Literal[
    "EPISODE_TARGET_UNSUPPORTED",
    "REFERENCE_TITLE_UNSUPPORTED",
    "EXCLUDE_TITLE_UNSUPPORTED",
    "TV_RUNTIME_UNSUPPORTED",
]
# 우선순위 순서다: 특정 회차 > 기준 작품 > 제목 제외 > TV 시간 조건(5.1절)
PRIORITY: tuple[str, ...] = get_args(Code)
# 검색 함수가 기준 작품과 제목 제외를 받게 되면 이 두 코드는 나오지 않는다(5.1절 "기준 작품과 제목 제외의 전환").
# 전환 기간에는 "지금 우선순위로 고른 코드(①)"와 "이 둘을 건너뛰고 고른 코드(②)"가 둘 다 저장돼 있을 수 있다.
TITLE_CODES: frozenset[str] = frozenset({"REFERENCE_TITLE_UNSUPPORTED", "EXCLUDE_TITLE_UNSUPPORTED"})
# 상한 초과·대상 불명 안내(5.1절). 미지원 조건이 아니므로 요청의 previousConditionNoticeCode에는 넣지 않는다.
# 이번 변경을 적용하지 않으므로 응답 해석은 요청의 previousInterpretation과 같다.
LIMIT_EXCEEDED = "CONDITION_LIMIT_EXCEEDED"
TARGET_UNSPECIFIED = "CONDITION_TARGET_UNSPECIFIED"
CHANGE_CODES: tuple[str, ...] = (LIMIT_EXCEEDED, TARGET_UNSPECIFIED)


def _view(interpretation: BaseModel | dict) -> tuple[dict, dict]:
    data = interpretation.model_dump(exclude_unset=True) if isinstance(interpretation, BaseModel) else interpretation
    return data.get("filters", {}), data.get("effectiveConditions", {})


def unsupported_codes(interpretation: BaseModel | dict, *, titles_supported: bool = False) -> list[str]:
    """최종 조건에 남은 미지원 조건의 코드를 우선순위 순으로 돌려준다.

    `titles_supported`가 참이면 기준 작품과 제목 제외를 미지원으로 세지 않는다(그 요청에서 두 조건을 검색 함수에
    넘기는 경우). 기본값은 지금의 동작이다.

    TV 시간 조건은 media=tv일 때만이다. series/variety의 시간 조건은 정책으로 이미 제거되어 근거가 되지 않고,
    값이 0이어도 값이다. filters와 effectiveConditions 어느 쪽에 있어도 성립한다.
    """
    filters, effective = _view(interpretation)
    found = {
        "EPISODE_TARGET_UNSUPPORTED": filters.get("scopeNote") == "episode",
        "REFERENCE_TITLE_UNSUPPORTED": bool(filters.get("referenceTitles")),
        "EXCLUDE_TITLE_UNSUPPORTED": bool(filters.get("excludeTitles")),
        "TV_RUNTIME_UNSUPPORTED": filters.get("media") == "tv"
        and any(
            value is not None
            for value in (
                filters.get("runtimeMin"),
                filters.get("runtimeMax"),
                effective.get("minRuntimeMinutes"),
                effective.get("maxRuntimeMinutes"),
            )
        ),
    }
    return [code for code in PRIORITY if found[code] and not (titles_supported and code in TITLE_CODES)]


def first_code(interpretation: BaseModel | dict, *, titles_supported: bool = False) -> str | None:
    codes = unsupported_codes(interpretation, titles_supported=titles_supported)
    return codes[0] if codes else None


def accepted_codes(interpretation: BaseModel | dict) -> frozenset[str]:
    """이 해석에 대해 받는 쪽이 인정하는 안내 코드: ①과 ② (5.1절).

    받는 쪽(다음 요청의 `previousConditionNoticeCode` 검증, 응답 모델)은 그 안내를 만든 요청이 두 조건을 검색 함수에
    넘겼는지 알 수 없어서 둘 다 받는다. 스위치 상태와 무관하다(켰다가 되돌려도 저장된 안내가 깨지지 않는다).
    어느 쪽으로도 안내가 나오지 않는 해석이면 빈 집합이다.
    """
    codes = {first_code(interpretation), first_code(interpretation, titles_supported=True)}
    return frozenset(code for code in codes if code is not None)
