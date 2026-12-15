"""MOCK_MODE 응답. 외부 AI·DB를 부르지 않고 계약 형식의 정해진 응답을 만든다.

chat 연동 시험용이다. 채팅 문장에 아래 표시어가 있으면 해당 응답을 고른다(README 표 참고).
"""

from app import conditions
from app.config import Settings
from app.mapping import PROFILE
from app.messages import CLARIFY_NOTICE, FALLBACK_REASON, ZERO_NOTICE, shortage_notice
from app.schemas import PublicConditions, RagRequest, canonical_ids

MARKERS = {
    "[mock:one]": "one",
    "[mock:zero]": "zero",
    "[mock:fallback]": "fallback",
    "[mock:clarify]": "clarify",
    "[mock:out]": "out",
    "[mock:title]": "title",
    "[mock:notice]": "notice",
}
# 모의 안내 응답이 해석에 남기는 미지원 조건(코드마다 그 조건 하나)
NOTICE_FILTERS = {
    "EPISODE_TARGET_UNSUPPORTED": {"scopeNote": "episode"},
    "REFERENCE_TITLE_UNSUPPORTED": {"referenceTitles": ["모의 작품"]},
    "EXCLUDE_TITLE_UNSUPPORTED": {"excludeTitles": ["모의 작품"]},
    "TV_RUNTIME_UNSUPPORTED": {"media": "tv", "runtimeMax": 90},
}
SYNTHETIC_VERSION = "synthetic-v1"


def config_valid(settings: Settings) -> bool:
    """MOCK_CONTENT_IDS가 계약(소문자 canonical UUID, 중복 없음)에 맞는지. 준비 상태 확인에 쓴다."""
    try:
        canonical_ids(list(settings.mock_content_ids))
    except ValueError:
        return False
    return True


def scenario(request: RagRequest) -> str:
    if request.requestKind == "GENRE":
        return "default"
    for marker, name in MARKERS.items():
        if marker in (request.query or ""):
            return name
    # 직전 응답이 안내였다는 코드가 오면 조건 변경 없는 후속 요청처럼 같은 안내를 되풀이한다
    return "notice" if request.previousConditionNoticeCode else "default"


def merge_conditions(request: RagRequest) -> tuple[dict, dict]:
    """최종 수정 > 화면 선택 > 이전 해석 순으로 공개 조건을 합치고 출처를 남긴다.

    모의 모드는 문장을 해석하지 않으므로 '현재 문장' 단계는 없다(병합 규칙은 app/conditions.py).
    GENRE는 이전 해석을 쓰지 않는다(공통 스키마 "최종 값의 결정").
    """
    previous = request.previousInterpretation if request.requestKind == "CHAT" else None
    return conditions.merge(
        [
            (
                (previous.effectiveConditions if previous else PublicConditions()).model_dump(exclude_unset=True),
                "PREVIOUS_INTERPRETATION",
            ),
            (request.conditions.model_dump(exclude_unset=True), "SCREEN_SELECTION"),
            (request.finalOverrides.model_dump(exclude_unset=True), "FINAL_OVERRIDE"),
        ]
    )


def _metadata(count: int, searched: bool) -> dict:
    return {
        "resultCount": count,
        "promptVersions": {"interpret": None, "generate": None, "backfill": None},
        "modelVersion": "mock",
        "mappingVersion": SYNTHETIC_VERSION if searched else None,
        "policyVersion": SYNTHETIC_VERSION if searched else None,
        "embeddingProfile": PROFILE if searched else None,
        "mock": True,
        "execution": {},
        "ignoredConditions": [],
    }


def _interpretation(intent: str, query: str, effective: dict, sources: dict) -> dict:
    return {
        "schemaVersion": "interpretation-v1",
        "intent": intent,
        "filters": {},
        "semanticQuery": query,
        "effectiveConditions": effective,
        "conditionSources": sources,
    }


def respond(settings: Settings, request: RagRequest) -> dict:
    name = scenario(request)
    base = {"contractVersion": "recommend-rag-v1", "suggestedGenres": []}
    if name in {"out", "title"}:
        return {
            **base,
            "responseType": "OUT_OF_SCOPE",
            "recommendations": None,
            "notice": None,
            "messageCode": "M3" if name == "out" else "TITLE_SEARCH_UNAVAILABLE",
            "aiGenerated": False,
            "shortage": False,
            "interpretation": _interpretation("out_of_scope" if name == "out" else "title_search", "", {}, {}),
            "metadata": _metadata(0, searched=False),
        }
    effective, sources = merge_conditions(request)
    if name == "notice":
        code = request.previousConditionNoticeCode or "REFERENCE_TITLE_UNSUPPORTED"
        state = _interpretation(
            "refine" if request.previousInterpretation else "recommend", request.query or "", effective, sources
        )
        state["filters"] = NOTICE_FILTERS[code]
        return {
            **base,
            "responseType": "CONDITION_NOTICE",
            "recommendations": None,
            "notice": None,
            "messageCode": code,
            "aiGenerated": False,
            "shortage": False,
            "interpretation": state,
            # 안내 응답은 실행한 interpret만 기록한다(공통 스키마 5절). 모의는 외부 호출이 없어 시도 0회다.
            "metadata": {**_metadata(0, searched=False), "execution": {"interpret": {"attempts": 0}}},
        }
    if name == "clarify":
        return {
            **base,
            "responseType": "CLARIFY",
            "recommendations": None,
            "notice": CLARIFY_NOTICE,
            "messageCode": None,
            "aiGenerated": True,
            "shortage": False,
            "interpretation": _interpretation("clarify", "", effective, sources),
            "metadata": _metadata(0, searched=False),
        }
    wanted = {"zero": 0, "one": 1}.get(name, 3)
    excluded = set(conditions.exclusion_ids(request.excludedContentIds, request.watchedContentIds, effective))
    available = [x for x in dict.fromkeys(settings.mock_content_ids) if x not in excluded]
    fallback = name == "fallback"
    items = [
        {
            "contentId": identity,
            "reason": FALLBACK_REASON if fallback else f"모의 추천 이유입니다({index}).",
        }
        for index, identity in enumerate(available[:wanted], start=1)
    ]
    count = len(items)
    query = request.query or "선택한 장르에 맞는 작품"
    return {
        **base,
        "responseType": "RECOMMEND",
        "recommendations": items,
        "notice": None if count == 3 else (ZERO_NOTICE if count == 0 else shortage_notice(count)),
        "messageCode": "M1" if count == 0 else ("M5" if fallback else None),
        "aiGenerated": bool(items) and not fallback,
        "shortage": count < 3,
        "interpretation": _person_applied(request, _interpretation("recommend", query, effective, sources)),
        "metadata": _metadata(count, searched=True),
    }


def _person_applied(request: RagRequest, state: dict) -> dict:
    """정해진 인물(공통 스키마 2절 `person`)이 있으면 실제 모드와 같은 모양으로 담는다.

    chat이 모의 recommend로도 `personRefs`의 저장과 다음 요청 전달을 시험할 수 있게 한다. 모의 응답은 이전 해석의
    필터를 이어받지 않으므로(늘 빈 필터), 후속 요청의 응답에는 `personRefs`가 없다.
    """
    if request.person is None:
        return state
    ref = request.person.model_dump(exclude_unset=True)
    return {
        **state,
        "filters": {"people": [ref["name"]], "personRefs": [ref]},
        "conditionSources": {
            **state["conditionSources"],
            "filters.people": "CURRENT_TEXT",
            "filters.personRefs": "CURRENT_TEXT",
        },
    }
