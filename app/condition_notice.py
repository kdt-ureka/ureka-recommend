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
# 상한 초과·대상 불명 안내(5.1절). 미지원 조건이 아니므로 요청의 previousConditionNoticeCode에는 넣지 않는다.
# 이번 변경을 적용하지 않으므로 응답 해석은 요청의 previousInterpretation과 같다.
LIMIT_EXCEEDED = "CONDITION_LIMIT_EXCEEDED"
TARGET_UNSPECIFIED = "CONDITION_TARGET_UNSPECIFIED"
CHANGE_CODES: tuple[str, ...] = (LIMIT_EXCEEDED, TARGET_UNSPECIFIED)


def _view(interpretation: BaseModel | dict) -> tuple[dict, dict]:
    data = interpretation.model_dump(exclude_unset=True) if isinstance(interpretation, BaseModel) else interpretation
    return data.get("filters", {}), data.get("effectiveConditions", {})


def unsupported_codes(interpretation: BaseModel | dict) -> list[str]:
    """최종 조건에 남은 미지원 조건의 코드를 우선순위 순으로 돌려준다.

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
    return [code for code in PRIORITY if found[code]]


def first_code(interpretation: BaseModel | dict) -> str | None:
    codes = unsupported_codes(interpretation)
    return codes[0] if codes else None
