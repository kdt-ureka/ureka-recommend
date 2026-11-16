"""MOCK_MODE 응답. 외부 AI·DB를 부르지 않고 계약 형식의 정해진 응답을 만든다.

chat 연동 시험용이다. 채팅 문장에 아래 표시어가 있으면 해당 응답을 고른다(README 표 참고).
"""

from app.config import Settings
from app.mapping import PROFILE
from app.schemas import PublicConditions, RagRequest, canonical_ids

MARKERS = {
    "[mock:one]": "one",
    "[mock:zero]": "zero",
    "[mock:fallback]": "fallback",
    "[mock:clarify]": "clarify",
    "[mock:out]": "out",
    "[mock:title]": "title",
}
SYNTHETIC_VERSION = "synthetic-v1"
FALLBACK_REASON = "요청 조건에 가까운 작품이에요."
CLARIFY_NOTICE = "어떤 분위기나 상황에서 볼 작품을 찾으세요?"
# chat이 0편이면 M1("조건에 맞는 작품을 찾지 못했어요.")을 먼저 붙인다.
# notice는 M1을 되풀이하지 않고 다음 행동을 안내한다.
ZERO_NOTICE = "조건을 조금 넓혀서 다시 찾아볼까요?"
RUNTIME_KEYS = ("minRuntimeMinutes", "maxRuntimeMinutes")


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
    return "default"


def merge_conditions(request: RagRequest) -> tuple[dict, dict]:
    """최종 수정 > 화면 선택 > 이전 해석 순으로 공개 조건을 합치고 출처를 남긴다.

    모의 모드는 문장을 해석하지 않으므로 '현재 문장' 단계는 없다. 누락은 유지, 빈 배열은 해제다.
    한쪽 러닝타임 경계만 바뀌어 범위가 뒤집히면 낮은 우선순위의 반대쪽 경계를 버린다.
    """
    previous = request.previousInterpretation
    layers = (
        (previous.effectiveConditions if previous else PublicConditions(), "PREVIOUS_INTERPRETATION"),
        (request.conditions, "SCREEN_SELECTION"),
        (request.finalOverrides, "FINAL_OVERRIDE"),
    )
    effective: dict = {}
    sources: dict = {}
    for layer, source in layers:
        for key, value in layer.model_dump(exclude_unset=True).items():
            if value == []:
                effective.pop(key, None)
                sources.pop(f"effectiveConditions.{key}", None)
                continue
            effective[key] = value
            sources[f"effectiveConditions.{key}"] = source
            if key in RUNTIME_KEYS:
                low, high = effective.get(RUNTIME_KEYS[0]), effective.get(RUNTIME_KEYS[1])
                if low is not None and high is not None and low > high:
                    other = RUNTIME_KEYS[1] if key == RUNTIME_KEYS[0] else RUNTIME_KEYS[0]
                    effective.pop(other)
                    sources.pop(f"effectiveConditions.{other}")
    return effective, sources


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
    excluded = set(request.excludedContentIds)
    available = [x for x in dict.fromkeys(settings.mock_content_ids) if x not in excluded]
    fallback = name == "fallback"
    items = [
        {
            "contentId": identity,
            "reason": FALLBACK_REASON if fallback else f"모의 추천 이유입니다({index}).",
            "evidence": ["overview"],
        }
        for index, identity in enumerate(available[:wanted], start=1)
    ]
    count = len(items)
    query = request.query or "선택한 장르에 맞는 작품"
    return {
        **base,
        "responseType": "RECOMMEND",
        "recommendations": items,
        "notice": None if count == 3 else (ZERO_NOTICE if count == 0 else f"조건에 맞는 작품이 {count}편뿐이에요."),
        "messageCode": "M1" if count == 0 else ("M5" if fallback else None),
        "aiGenerated": bool(items) and not fallback,
        "shortage": count < 3,
        "interpretation": _interpretation("recommend", query, effective, sources),
        "metadata": _metadata(count, searched=True),
    }
