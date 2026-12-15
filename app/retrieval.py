"""실제 검색 연결 (이슈 #50).

해석 결과(대화 추천) 또는 화면 선택(장르 추천)으로 v2 검색 요청을 만들고, content에서 받은 후보를 기존 후보 선택·
추천 이유·보충(`recommend()`)에 넘긴다. `SEARCH_ENABLED`가 꺼져 있으면 호출하지 않는다(pipeline.py).

미지원 조건(기준 작품·제목 제외·특정 회차·TV 시간)이 남은 요청은 이 모듈에 오기 전에 pipeline이 걸러 낸다. 그래도
남아 있으면 어댑터(search_v2.py)가 임베딩·DB 호출 전에 503으로 끝낸다.
"""

import logging
import unicodedata
from datetime import datetime

from fastapi import FastAPI

from app import conditions, exclusions, plot_search, readiness
from app.candidates import SearchSpec
from app.config import Settings
from app.errors import SearchError
from app.genres import MOVIE_IDS, TV_EXTRA_IDS
from app.interpret import Interpreted
from app.recommend import recommend
from app.schemas import Interpretation, RagRequest
from app.search_v2 import (
    EXCLUSION_FIELDS,
    PERSON_CREDITS,
    TITLE_CAPABILITIES,
    SearchV2Source,
    contract_for,
    directed,
    titles_sendable,
)

logger = logging.getLogger(__name__)

GENRE_MIN = 3  # 장르 추천은 유효한 장르를 최소 3개 고른다(정본 "사용자 선택 장르 최소3 규칙")
SEMANTIC_MAX = 2000
GENRE_FILTERS = ("genresAny", "genresAll", "genresNone")
YEAR_FILTERS = ("releaseYearMin", "releaseYearMax")
EXPLICIT_SOURCES = ("FINAL_OVERRIDE", "SCREEN_SELECTION")  # 지금 화면에서 고르거나 직접 고친 값(이어받은 값이 아님)


def _names_by_id() -> dict[int, frozenset[str]]:
    """TMDB 장르 번호 → 장르 이름. 영화와 TV는 같은 장르의 번호가 다르다(SF는 영화 878, TV 10765)."""
    table: dict[int, set[str]] = {}
    for name, genre_id in MOVIE_IDS.items():
        table.setdefault(genre_id, set()).add(name)
    for name, ids in TV_EXTRA_IDS.items():
        for genre_id in ids:
            table.setdefault(genre_id, set()).add(name)
    return {genre_id: frozenset(names) for genre_id, names in table.items()}


GENRE_NAMES = _names_by_id()


def genre_names(genre_id: int) -> frozenset[str]:
    """번호를 모르면 그 번호 자체를 이름으로 본다(다른 장르와 같다고 판정하지 않는다)."""
    return GENRE_NAMES.get(genre_id, frozenset({f"#{genre_id}"}))


def known_genre_names(ids: list[int]) -> set[str]:
    """필터 하나가 확실히 가리키는 장르 이름. TV 공유 번호(SF·판타지 10765, 액션·모험 10759)는 이름이 둘이다.

    공유 번호는 같은 필터에 이름이 하나뿐인 번호(영화 SF 878)가 함께 있어 어느 이름인지 정해질 때만 그 이름을 넣는다.
    공유 번호만 있으면(TV만 지정, TV의 '모두 포함') 어느 이름인지 알 수 없어 아무 이름도 넣지 않는다.
    """
    single = {name for genre_id in ids if len(genre_names(genre_id)) == 1 for name in genre_names(genre_id)}
    resolved = {name for genre_id in ids if len(genre_names(genre_id)) > 1 for name in genre_names(genre_id) & single}
    return single | resolved


def inherited_genre(genre_id: int, current_ids: list[int], previous_ids: list[int]) -> bool:
    """이번 필터의 장르 번호가 이전 같은 종류 필터에서 이어받은 것인가.

    이번·이전 필터가 확실히 가리키는 이름으로 비교한다. 이름을 정할 수 없는 공유 번호는 이어받았다고 보지 않는다
    (새 명시로 보고 장르 가산점을 끈다). TV에서 SF ↔ 판타지처럼 같은 번호의 다른 이름으로 바꾼 것을 번호로는 구분할
    수 없어서, 바꿨는데 가산점이 남는 쪽보다 같은 장르인데 가산점이 꺼지는 쪽을 택했다(박준우 님 리뷰). 문장을 읽어
    판단하는 방식은 #53에서 평가한다.
    """
    names = (
        genre_names(genre_id) & known_genre_names(current_ids)
        if len(genre_names(genre_id)) > 1
        else genre_names(genre_id)
    )
    return bool(names) and names <= known_genre_names(previous_ids)


# ---------------------------------------------------------------- 명시 여부 (검색 v2 정의서 3.2절)


def explicit_flags(request: RagRequest, state: dict) -> tuple[bool, bool]:
    """(장르 명시, 시대 명시). 이번 질문이 직접 말한 장르·시대면 그 취향 항목은 점수에 반영하지 않는다.

    해석 결과의 출처 기록만으로는 "이번 문장이 직접 말했는가"를 정확히 알 수 없어 다음 근사를 쓴다.
    - 새 요청(intent=recommend)이면 해석에 나온 장르·연도는 모두 명시다.
    - 이어 묻는 요청(refine)은 이전 해석의 **같은 종류 필터**(하나라도·모두·제외) 안의 같은 장르
      (이름 기준이라 영화·TV 번호가 달라도 같다. 이름을 정할 수 없는 TV 공유 번호는 새 명시)·같은 연도면
      이어받은 것으로 본다. 결과에서 사라진 조건은 새 명시로 세지 않는다.
    - 화면에서 지금 고른 장르·최종 수정(`effectiveConditions.genreIds`의 출처가 화면 선택·최종 수정)은 명시다.
    알려진 한계: 이어 묻는 요청에서 같은 값을 다시 말해도 이어받은 것으로 본다. 반대로 TV만 지정했거나 TV의
    '모두 포함'처럼 SF·판타지(또는 액션·모험)가 공유 번호 하나뿐이면 같은 장르를 이어가도 새 명시로 본다(가산점 꺼짐).
    문장을 읽어 판단하는 방식은 #53에서 평가하고, 운영 개방 전에 팀과 규칙을 합의한다.
    """
    filters = state["filters"]
    previous = request.previousInterpretation
    inherits = state["intent"] == "refine" and previous is not None and previous.intent in ("recommend", "refine")
    before = previous.filters.model_dump(exclude_unset=True) if inherits else {}
    # 같은 종류(하나라도/모두/제외)의 필터 안에서만 이어받음을 판정한다. 포함↔제외 전환은 새 명시다.
    # 영화 SF 878 + TV 10765처럼 이름이 정해지면 이름으로 비교한다. SF → 판타지처럼 바꾸면 새 명시다(박준우 님 리뷰)
    genre = any(
        not (inherits and inherited_genre(genre_id, filters.get(key) or [], before.get(key) or []))
        for key in GENRE_FILTERS
        for genre_id in filters.get(key) or []
    )
    if state.get("conditionSources", {}).get("effectiveConditions.genreIds") in EXPLICIT_SOURCES:
        genre = True
    era = any(
        filters.get(key) is not None and not (inherits and before.get(key) == filters[key]) for key in YEAR_FILTERS
    )
    return genre, era


# ---------------------------------------------------------------- 장르 추천 (해석 생략)


def genre_interpreted(request: RagRequest, labels: dict[str, dict[str, str]]) -> Interpreted:
    """장르 추천의 해석 상태. 해석(Gemini)을 하지 않고 최종 수정 > 화면 선택 순서로 조건을 정한다(이전 해석 미사용).

    화면 목록과 최종 목록을 각각 카탈로그로 검증하고(모르는 장르를 조용히 빼지 않는다), 최종 유효 장르가 3개 미만이면
    장르 조건 없는 검색으로 흘리지 않고 400으로 끝낸다. 검색 문장은 "{장르 이름} 작품"에 최종 상황·기분을 덧붙인다.
    """
    screen = request.conditions.model_dump(exclude_unset=True)
    overrides = request.finalOverrides.model_dump(exclude_unset=True)
    known = {kind: labels.get(kind, {}) for kind in ("genres", "situations", "moods")}
    if any(genre_id not in known["genres"] for genre_id in screen.get("genreIds", [])):
        raise SearchError(400, "COMMON_INVALID_INPUT")
    effective, sources = conditions.merge([(screen, "SCREEN_SELECTION"), (overrides, "FINAL_OVERRIDE")])
    final = effective.get("genreIds", [])
    if len(final) < GENRE_MIN or any(genre_id not in known["genres"] for genre_id in final):
        raise SearchError(400, "COMMON_INVALID_INPUT")
    parts = [", ".join(known["genres"][genre_id] for genre_id in final) + " 작품"]
    for key, kind, title in (("situationIds", "situations", "상황"), ("moodIds", "moods", "기분")):
        ids = effective.get(key, [])
        if any(identity not in known[kind] for identity in ids):
            raise SearchError(400, "COMMON_INVALID_INPUT")
        if ids:
            parts.append(f"{title}: {', '.join(known[kind][identity] for identity in ids)}")
    sentence = unicodedata.normalize("NFC", ". ".join(parts))
    if len(sentence) > SEMANTIC_MAX:
        raise SearchError(400, "COMMON_INVALID_INPUT")  # 임베딩 전에 끝낸다
    filters: dict = {}
    for camel, public in (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes")):
        if public in effective:  # 어댑터는 시간 조건이 filters와 effectiveConditions 양쪽에 같게 있어야 받는다
            filters[camel] = effective[public]
            sources[f"filters.{camel}"] = sources[f"effectiveConditions.{public}"]
    state = {
        "schemaVersion": "interpretation-v1",
        "intent": "recommend",
        "filters": filters,
        "semanticQuery": sentence,
        "effectiveConditions": effective,
        "conditionSources": sources,
    }
    try:
        Interpretation.model_validate(state)  # 해석 상태 크기 상한(32KiB) 등 응답 계약 규칙을 검색 전에 확인한다
    except ValueError:
        raise SearchError(400, "COMMON_INVALID_INPUT") from None
    return Interpreted(interpretation=state, clarify_question="", ignored=[], metrics=None)


# ---------------------------------------------------------------- 검색 → 선택·이유·보충


def title_search_supported(app: FastAPI, settings: Settings, interpretation: dict) -> bool:
    """이 요청에서 기준 작품·제목 제외를 검색 함수에 넘기는가(공통 스키마 5.1절 "기준 작품과 제목 제외의 전환").

    스위치가 켜져 있고, 이 환경의 검색 함수가 두 입력을 지원한다고 알려 왔고(지금 유효한 준비 점검의 지원 조건 이름),
    해석의 제목 조건을 자르지 않고 그대로 보낼 수 있을 때만 참이다. 하나라도 아니면 두 조건을 모두 넘기지 않고
    지금처럼 미지원 조건 안내로 끝낸다. 한 종류만 넘기지 않는다.
    """
    if not settings.reference_title_search_enabled:
        return False
    if not TITLE_CAPABILITIES <= readiness.search_capabilities(app):
        return False
    return titles_sendable(interpretation.get("filters", {}))


def exclusions_sendable(app: FastAPI, settings: Settings) -> frozenset[str]:
    """이 요청에서 검색 함수에 넘기는 제외 칸(`countriesNone`·`languagesNone`, v3 정의서 3.3·3.4절, 이슈 #90).

    검색 함수 v3를 부르고, 지금 유효한 준비 점검에서 함수가 그 조건 이름을 알려 온 칸만 넘긴다. 칸마다 따로 정한다.
    v2이거나 점검이 아직 성공하지 않았으면 비어 있다. 넘기지 않은 칸은 해석에만 남고 안내하지 않는다(공통 스키마 3절의
    알려진 한계). 해석에 칸을 만드는 일은 `EXCLUSION_FILTERS_ENABLED`가 따로 정한다.
    """
    if contract_for(settings).version != 3:
        return frozenset()
    supported = readiness.search_capabilities(app)
    return frozenset(camel for camel, snake in EXCLUSION_FIELDS.items() if snake in supported)


def credits_supported(app: FastAPI, settings: Settings) -> bool:
    """이 환경의 검색 함수가 인물 ID 조건(`person_credits`, v3 정의서 3.5절)을 받는가.

    검색 함수 v3를 부르고, 지금 유효한 준비 점검에서 함수가 그 조건 이름을 알려 왔을 때만 참이다."""
    return contract_for(settings).version == 3 and PERSON_CREDITS in readiness.search_capabilities(app)


def require_credits(app: FastAPI, settings: Settings, refs: list) -> None:
    """감독으로 지정된 인물이 있는데 인물 ID 조건을 보낼 수 없는 환경이면 검색하지 않고 503으로 끝낸다.

    감독 조건만 빼거나 이름 검색으로 바꾸지 않는다: 그 감독이 연출하지 않은 작품이 추천된다(공통 스키마 2절
    "감독 역할 `role`"의 "지원하지 않는 환경"). 감독 제안은 이 조건을 지원하는 환경에서만 켠다.
    """
    if directed(refs) and not credits_supported(app, settings):
        logger.error("person role received but person_credits is not supported here")
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")


def build_spec(
    request: RagRequest,
    interpreted: Interpreted,
    *,
    send_titles: bool = False,
    reference_weight: float | None = None,
    send_exclusions: frozenset[str] = frozenset(),
) -> SearchSpec:
    state = interpreted.interpretation
    effective = state["effectiveConditions"]
    if request.requestKind == "GENRE":
        genre_explicit, era_explicit = True, False  # 화면에서 고른 장르는 명시, 시대는 말하지 않았다
    elif interpreted.explicit is not None:
        # 후속 요청의 변경 표시 경로: 이번 문장이 값을 새로 정하거나 바꾼 필드인지로 정한다. 같은 값을 다시 말한 것은
        # 이어받은 값이다. 화면에서 고르거나 최종 수정한 장르는 지금처럼 명시다.
        genre_explicit = bool(interpreted.explicit & {"genres_any", "genres_all", "genres_none"}) or (
            state.get("conditionSources", {}).get("effectiveConditions.genreIds") in EXPLICIT_SOURCES
        )
        era_explicit = bool(interpreted.explicit & {"release_year_min", "release_year_max"})
    else:
        genre_explicit, era_explicit = explicit_flags(request, state)
    return SearchSpec(
        query=state["semanticQuery"],
        # 질문에서 뺀 나라·원어는 함수가 지원하는 칸만 넘긴다(exclusions_sendable). 나머지는 해석에는 남기고 검색
        # 입력에서만 뺀다(안내 없음, 공통 스키마 3절의 알려진 한계, L-245)
        filters={
            key: value
            for key, value in state["filters"].items()
            if key not in exclusions.FIELDS or key in send_exclusions
        },
        conditions=dict(effective),
        # 검색과 보충(recommend())이 같은 함수·같은 입력으로 만든 하나의 제외 목록을 쓴다(docs#55)
        excluded_ids=conditions.exclusion_ids(request.excludedContentIds, request.watchedContentIds, effective),
        preferences=request.preferences,
        click_preference=request.clickPreference,  # 검색 함수 v3만 쓴다(이슈 #96). v2는 받기만 한다
        genre_explicit=genre_explicit,
        era_explicit=era_explicit,
        trace=request.requestId,
        send_titles=send_titles,
        reference_weight=reference_weight if send_titles else None,
    )


async def search_and_recommend(
    app: FastAPI,
    settings: Settings,
    request: RagRequest,
    interpreted: Interpreted,
    labels: dict[str, dict[str, str]],
    deadline: datetime,
    *,
    send_titles: bool = False,
) -> dict:
    """v2 검색으로 후보를 받아 기존 선택·이유·보충에 넘긴다(계약 검증·마감 확인은 pipeline.checked).

    send_titles는 이 요청이 기준 작품·제목 제외를 검색 함수에 넘기는지다(title_search_supported의 결과)."""
    require_credits(app, settings, interpreted.interpretation["filters"].get("personRefs") or [])
    send_exclusions = exclusions_sendable(app, settings)
    spec = build_spec(
        request,
        interpreted,
        send_titles=send_titles,
        reference_weight=settings.reference_weight,
        send_exclusions=send_exclusions,
    )
    candidates = await SearchV2Source(app, settings).fetch(
        spec,
        deadline,
        exclusions_now=lambda: exclusions_sendable(app, settings),
        credits_now=lambda: credits_supported(app, settings),
    )
    return await recommend(app, settings, request, interpreted, candidates, deadline, labels)


async def search_and_find(
    app: FastAPI,
    settings: Settings,
    request: RagRequest,
    interpreted: Interpreted,
    deadline: datetime,
    *,
    send_titles: bool = False,
) -> dict:
    """줄거리 찾기(공통 스키마 5.2절): 취향·OTT 없이 같은 검색 함수로 후보를 받아 관련도 1~3위에 문구를 붙인다.

    사용자가 말한 조건의 필터, 확정 제외, 같은 collection 제외는 일반 추천과 같다(`build_spec`)."""
    require_credits(app, settings, interpreted.interpretation["filters"].get("personRefs") or [])
    send_exclusions = exclusions_sendable(app, settings)
    spec = build_spec(
        request,
        interpreted,
        send_titles=send_titles,
        reference_weight=settings.reference_weight,
        send_exclusions=send_exclusions,
    ).model_copy(update=plot_search.search_spec_update())
    candidates = await SearchV2Source(app, settings).fetch(
        spec,
        deadline,
        exclusions_now=lambda: exclusions_sendable(app, settings),
        credits_now=lambda: credits_supported(app, settings),
    )
    return await plot_search.find(app, settings, request, interpreted, candidates, deadline)
