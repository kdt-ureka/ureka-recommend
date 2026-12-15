from datetime import datetime

from fastapi import FastAPI
from pydantic import ValidationError

from app import catalog, condition_notice, mock, plot_search, retrieval
from app.config import Settings
from app.embedding import remaining
from app.errors import SearchError
from app.interpret import Interpreted, interpret
from app.schemas import RagRequest, RagResponse

CLARIFY_DEFAULT = "어떤 분위기나 상황에서 볼 작품을 찾으세요?"


def checked(response: dict, deadline: datetime, *, titles_supported: bool = False) -> dict:
    """반환 전에 계약 모델로 검증한다. 어긋나면 잘못된 응답을 내보내지 않고 503.

    미지원 조건 안내의 코드는 이 요청에서 고른 쪽과 같아야 한다(5.1절 "recommend 송신 검증"). `titles_supported`는
    이 요청이 기준 작품·제목 제외를 검색 함수에 넘기는지다. 응답 모델은 두 코드를 모두 받으므로 여기서 좁힌다.
    """
    try:
        RagResponse.model_validate(response)
    except (ValidationError, ValueError):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None
    code = response.get("messageCode")
    if response.get("responseType") == "CONDITION_NOTICE" and code in condition_notice.PRIORITY:
        chosen = condition_notice.first_code(response["interpretation"], titles_supported=titles_supported)
        if code != chosen:
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    # 응답을 만들고 검증하는 동안 마감이 지났으면 늦은 성공 대신 504로 끝낸다.
    remaining(deadline)
    return response


def checked_change_notice(response: dict, request: RagRequest, deadline: datetime) -> dict:
    """상한 초과·대상 불명 안내를 요청과 대조한다(5.1절). 어긋나면 내보내지 않고 503.

    해석은 요청의 previousInterpretation과 같아야 한다(필드 순서는 무관하고 누락과 명시한 빈 배열은 구분한다).
    대상 불명 안내는 previousChangeNotApplied가 있는 요청에만 나간다.
    """
    previous = request.previousInterpretation
    code = response["messageCode"]
    if (
        previous is None
        or response["interpretation"] != previous.model_dump(exclude_unset=True)
        or (code == condition_notice.TARGET_UNSPECIFIED and not request.previousChangeNotApplied)
    ):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    return checked(response, deadline)


def condition_notice_response(settings: Settings, result: Interpreted, code: str) -> dict:
    """지원하지 않는 조건이 남아 검색 없이 안내로 끝나는 분기(공통 스키마 5.1절).

    notice는 null이다(chat이 코드로 고정 문구를 조립). 남은 조건은 해석에 보존하고, 정책으로 적용하지 못한
    조건은 ignoredConditions에 남긴다. 검색을 하지 않았으므로 실행한 interpret만 기록한다.
    """
    return {
        "contractVersion": "recommend-rag-v1",
        "responseType": "CONDITION_NOTICE",
        "recommendations": None,
        "notice": None,
        "messageCode": code,
        "aiGenerated": False,
        "shortage": False,
        "suggestedGenres": [],
        "interpretation": result.interpretation,
        "metadata": {
            "resultCount": 0,
            "promptVersions": {"interpret": result.prompt_version, "generate": None, "backfill": None},
            "modelVersion": settings.generation_model,
            "mappingVersion": None,
            "policyVersion": None,
            "embeddingProfile": None,
            "mock": False,
            "execution": {"interpret": result.metrics},
            "ignoredConditions": result.ignored,
        },
    }


def non_search_response(settings: Settings, result: Interpreted) -> dict:
    """검색 없이 끝나는 분기: 되묻기(CLARIFY), 서비스 밖·제목 찾기(OUT_OF_SCOPE). 줄거리 찾기는 검색한다(5.2절)."""
    state = result.interpretation
    metadata = {
        "resultCount": 0,
        "promptVersions": {"interpret": result.prompt_version, "generate": None, "backfill": None},
        "modelVersion": settings.generation_model,
        "mappingVersion": None,
        "policyVersion": None,
        "embeddingProfile": None,
        "mock": False,
        "execution": {"interpret": result.metrics},
        "ignoredConditions": [],
    }
    base = {"contractVersion": "recommend-rag-v1", "recommendations": None, "shortage": False, "suggestedGenres": []}
    if state["intent"] == "clarify":
        # 이전 상태로 이어지므로 해석 결과를 그대로 남긴다. 제거한 러닝타임은 안내 문구와 함께 기록한다.
        return {
            **base,
            "responseType": "CLARIFY",
            "notice": result.clarify_question or CLARIFY_DEFAULT,
            "messageCode": None,
            "aiGenerated": True,
            "interpretation": state,
            "metadata": {**metadata, "ignoredConditions": result.ignored},
        }
    # 서비스 밖 응답은 성공 상태를 덮지 않으므로(docs#48 2절) 조건을 싣지 않는다.
    return {
        **base,
        "responseType": "OUT_OF_SCOPE",
        "notice": None,
        "messageCode": "M3" if state["intent"] == "out_of_scope" else "TITLE_SEARCH_UNAVAILABLE",
        "aiGenerated": False,
        "interpretation": {
            **state,
            "filters": {},
            "semanticQuery": "",
            "effectiveConditions": {},
            "conditionSources": {},
        },
        "metadata": metadata,
    }


async def run(app: FastAPI, settings: Settings, request: RagRequest, deadline: datetime) -> dict:
    remaining(deadline)
    if settings.mock_mode:
        return checked(mock.respond(settings, request), deadline)
    if request.requestKind == "GENRE":
        # 장르 추천은 해석을 건너뛰고 화면 선택으로 바로 검색한다. 검색 스위치가 꺼져 있으면 열지 않는다.
        if not settings.search_enabled:
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        labels = await catalog.labels(app, settings, deadline)
        interpreted = retrieval.genre_interpreted(request, labels)
        return checked(
            await retrieval.search_and_recommend(app, settings, request, interpreted, labels, deadline), deadline
        )
    if request.person is not None:
        # 감독으로 지정된 인물인데 이 환경이 인물 ID 조건을 지원하지 않으면, 해석 AI를 부르기 전에 끝낸다
        # (공통 스키마 2절 "감독 역할 `role`"). 후속 요청은 해석을 마친 뒤 검색 직전에 같은 확인을 한다
        retrieval.require_credits(app, settings, [request.person.model_dump(exclude_unset=True)])
    labels = await catalog.labels(app, settings, deadline)
    # 이전 해석이 줄거리 찾기 해석이면 해석 단계에는 수정 해석으로 보인 요청을 넘긴다(안내 전달·복원·상한 규칙이
    # 같게 적용된다, 5.2절). 스위치가 꺼져 있으면 그대로 일반 해석으로 이어 처리한다
    follows_plot = plot_search.continuing(request)
    view = plot_search.as_refine(request) if follows_plot else request
    # 직전이 찾기 결과였다는 것을 해석에 알린다. 이번 말이 찾기를 이어 가는지 추천을 받으려는지 모델이 고른다(L-307)
    after_find = follows_plot and settings.plot_search_enabled
    result = await interpret(app, settings, view, labels, deadline, after_find)
    if result.change_code is not None:
        # 상한 초과·대상 불명: 이번 변경을 적용하지 않고 검색 없이 안내로 끝낸다. 네 미지원 조건 안내보다 앞선다
        if follows_plot:
            # 해석은 요청의 이전 해석 그대로다(찾기 해석이면 intent=title_search 그대로)
            previous = request.previousInterpretation
            assert previous is not None
            result.interpretation = previous.model_dump(exclude_unset=True)
        response = condition_notice_response(settings, result, result.change_code)
        return checked_change_notice(response, request, deadline)
    if settings.plot_search_enabled:
        plot_search.settle(result, follows_plot)
    state = result.interpretation
    plot = settings.plot_search_enabled and plot_search.is_plot(state)
    if state["intent"] in ("recommend", "refine") or plot:
        # 최종 조건에 미지원 조건이 남았으면 검색하지 않고 안내로 끝낸다. 스위치가 꺼져 있으면 안내를 만들지 않는다.
        # 이 검사는 검색 스위치와 상관없이 항상 검색보다 앞이다(조건을 임의로 빼고 검색하지 않는다).
        # 기준 작품·제목 제외는 이 요청에서 검색 함수에 넘길 수 있으면 미지원으로 세지 않는다(5.1절 전환).
        # 안내 코드를 고르는 곳, 내보내기 전 확인, 검색 요청이 모두 같은 판단(titles)을 쓴다.
        # 줄거리 찾기도 같은 판정을 거친다(5.2절). 안내의 해석은 찾기 해석(intent=title_search) 그대로다
        titles = retrieval.title_search_supported(app, settings, state)
        code = condition_notice.first_code(state, titles_supported=titles)
        if code is not None:
            if settings.condition_notice_enabled:
                response = condition_notice_response(settings, result, code)
                return checked(response, deadline, titles_supported=titles)
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        # 검색 스위치가 꺼져 있으면 지금처럼 503이다(docs#48 6절). 켜져 있으면 v2 검색 → 선택 → 이유.
        if not settings.search_enabled:
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        if plot:
            response = await retrieval.search_and_find(app, settings, view, result, deadline, send_titles=titles)
        else:
            response = await retrieval.search_and_recommend(
                app, settings, view, result, labels, deadline, send_titles=titles
            )
        return checked(response, deadline, titles_supported=titles)
    return checked(non_search_response(settings, result), deadline)
