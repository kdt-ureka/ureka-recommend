"""미지원 조건 안내(CONDITION_NOTICE) 시험 (공통 스키마 5.1절·6절). Gemini와 content는 가짜 응답이다(유료 호출 없음).

해석 모델의 출력은 시험이 정한다. 그래서 여기서 확인하는 것은 "모델이 이렇게 답했을 때 서비스가 계약대로
처리하는가"이며, 실제 모델이 짧은 동의("응")나 해제 요청을 이렇게 해석하는지는 실제 Gemini로 따로 확인해야 한다.
"""

import json

import pytest
from pydantic import ValidationError

from app import condition_notice
from app.condition_notice import first_code, unsupported_codes
from app.interpret import previous_text
from app.schemas import Interpretation, RagRequest, RagResponse
from tests.test_interpret import (  # noqa: F401  (real은 pytest fixture)
    model_output,
    post,
    real,
    request,
)
from tests.test_rag_api import body, client, interpretation, ok  # noqa: F401
from tests.test_rag_api import post as mock_post

REFERENCE = "REFERENCE_TITLE_UNSUPPORTED"
EXCLUDE = "EXCLUDE_TITLE_UNSUPPORTED"
EPISODE = "EPISODE_TARGET_UNSUPPORTED"
TV_RUNTIME = "TV_RUNTIME_UNSUPPORTED"
CODES = [EPISODE, REFERENCE, EXCLUDE, TV_RUNTIME]


def previous_for(code: str, **extra):
    filters = {
        EPISODE: {"scopeNote": "episode"},
        REFERENCE: {"referenceTitles": ["작품 가"]},
        EXCLUDE: {"excludeTitles": ["작품 나"]},
        TV_RUNTIME: {"media": "tv", "runtimeMax": 40},
    }[code]
    return interpretation(filters=filters, **extra)


# 판정 ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("code", CODES)
def test_each_code_is_found(code):
    assert unsupported_codes(previous_for(code)) == [code]


def test_priority_episode_then_reference_then_exclude_then_tv_runtime():
    everything = {
        "scopeNote": "episode",
        "referenceTitles": ["가"],
        "excludeTitles": ["나"],
        "media": "tv",
        "runtimeMax": 40,
    }
    assert unsupported_codes({"filters": everything}) == CODES
    without_episode = {k: v for k, v in everything.items() if k != "scopeNote"}
    assert first_code({"filters": without_episode}) == REFERENCE
    assert first_code({"filters": {k: v for k, v in without_episode.items() if k != "referenceTitles"}}) == EXCLUDE
    assert first_code({"filters": {"media": "tv", "runtimeMax": 40}}) == TV_RUNTIME


@pytest.mark.parametrize(
    ("filters", "effective", "expected"),
    [
        ({"media": "tv", "runtimeMax": 0}, {}, True),  # 0도 값이다
        ({"media": "tv"}, {"minRuntimeMinutes": 0}, True),  # effectiveConditions 경로
        ({"media": "tv"}, {"maxRuntimeMinutes": 30}, True),
        ({"media": "tv"}, {}, False),
        ({"media": "movie", "runtimeMax": 40}, {}, False),
        ({"runtimeMax": 40}, {}, False),  # 매체 미지정은 영화 검색 규칙
        ({"media": "series"}, {"maxRuntimeMinutes": 30}, False),  # 정책으로 제거되어 근거가 아니다
        ({"referenceTitles": []}, {}, False),
        ({}, {}, False),
    ],
)
def test_tv_runtime_paths(filters, effective, expected):
    found = unsupported_codes({"filters": filters, "effectiveConditions": effective})
    assert (TV_RUNTIME in found) is expected


# 요청의 previousConditionNoticeCode ------------------------------------------------------------


def request_with(**changes):
    return RagRequest.model_validate(body(**changes))


@pytest.mark.parametrize("code", CODES)
def test_valid_code_is_accepted(code):
    request = request_with(previousInterpretation=previous_for(code), previousConditionNoticeCode=code)
    assert request.previousConditionNoticeCode == code


def test_field_may_be_omitted():
    assert request_with(previousInterpretation=previous_for(REFERENCE)).previousConditionNoticeCode is None
    assert request_with().previousConditionNoticeCode is None


def test_refine_intent_is_accepted():
    previous = previous_for(EXCLUDE, intent="refine")
    assert request_with(previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)


@pytest.mark.parametrize(
    "changes",
    [
        {"previousConditionNoticeCode": None},  # 명시 null
        {"previousConditionNoticeCode": "UNKNOWN_CODE"},
        {"previousConditionNoticeCode": REFERENCE},  # 이전 해석 없음
        {"previousInterpretation": previous_for(REFERENCE), "previousConditionNoticeCode": EXCLUDE},  # 불일치
        {"previousInterpretation": interpretation(), "previousConditionNoticeCode": REFERENCE},  # 조건 없음
        # 일반 되묻기에 미지원 조건이 남은 해석: 코드로는 안내 여부를 알 수 없다
        {"previousInterpretation": previous_for(REFERENCE, intent="clarify"), "previousConditionNoticeCode": REFERENCE},
        {
            "previousInterpretation": previous_for(REFERENCE, intent="out_of_scope"),
            "previousConditionNoticeCode": REFERENCE,
        },
        # 더 높은 우선순위 조건이 있으면 낮은 코드는 거절
        {
            "previousInterpretation": interpretation(filters={"scopeNote": "episode", "referenceTitles": ["가"]}),
            "previousConditionNoticeCode": REFERENCE,
        },
        # series/variety에서 제거되어 남지 않은 시간 조건은 근거가 아니다
        {
            "previousInterpretation": interpretation(
                filters={"media": "series"}, effectiveConditions={"maxRuntimeMinutes": 30}
            ),
            "previousConditionNoticeCode": TV_RUNTIME,
        },
    ],
)
def test_invalid_code_is_rejected(changes):
    with pytest.raises(ValidationError):
        request_with(**changes)


def test_genre_request_rejects_code():
    with pytest.raises(ValidationError):
        RagRequest.model_validate(
            body(
                requestKind="GENRE",
                query=None,
                conditions={"genreIds": [f"00000000-0000-7000-8000-{n:012d}" for n in range(1, 4)]},
                previousInterpretation=previous_for(REFERENCE),
                previousConditionNoticeCode=REFERENCE,
            )
        )


def test_http_rejects_bad_code_with_400(client):  # noqa: F811
    response = mock_post(client, body(previousConditionNoticeCode=REFERENCE))
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


# 응답 검증 ------------------------------------------------------------------------------------


def notice_response(code=REFERENCE, **changes):
    data = {
        "contractVersion": "recommend-rag-v1",
        "responseType": "CONDITION_NOTICE",
        "recommendations": None,
        "notice": None,
        "messageCode": code,
        "aiGenerated": False,
        "shortage": False,
        "suggestedGenres": [],
        "interpretation": previous_for(code),
        "metadata": {
            "resultCount": 0,
            "promptVersions": {"interpret": "interp-v3.2.1", "generate": None, "backfill": None},
            "modelVersion": "gemini-3.1-flash-lite",
            "mappingVersion": None,
            "policyVersion": None,
            "embeddingProfile": None,
            "mock": False,
            "execution": {"interpret": {"attempts": 1, "latencyMs": 10}},
            "ignoredConditions": [],
        },
        **changes,
    }
    return data


@pytest.mark.parametrize("code", CODES)
def test_notice_response_is_valid_for_each_code(code):
    RagResponse.model_validate(notice_response(code))


def test_notice_may_carry_ignored_conditions_without_notice():
    data = notice_response()
    data["metadata"]["ignoredConditions"] = [{"field": "filters.runtimeMax", "reason": "TV_RUNTIME_UNAVAILABLE"}]
    RagResponse.model_validate(data)


def with_metadata(**changes):
    data = notice_response()
    data["metadata"].update(changes)
    return data


@pytest.mark.parametrize(
    "data",
    [
        notice_response(recommendations=[]),  # 카드
        notice_response(shortage=True),
        notice_response(aiGenerated=True),
        notice_response(notice="직접 쓴 안내"),
        notice_response(messageCode=None),
        notice_response(messageCode="M1"),
        notice_response(messageCode="M5"),
        notice_response(messageCode=EXCLUDE),  # 코드와 조건 불일치
        notice_response(suggestedGenres=["00000000-0000-7000-8000-000000000001"]),
        notice_response(interpretation=interpretation(intent="clarify", filters={"referenceTitles": ["가"]})),
        with_metadata(resultCount=1),
        with_metadata(mappingVersion="x"),
        with_metadata(embeddingProfile={"a": 1}),
        with_metadata(promptVersions={"interpret": "v", "generate": "g", "backfill": None}),
        with_metadata(execution={"search": {"attempts": 1}}),
        with_metadata(execution={"generate": {"attempts": 1}}),
        with_metadata(execution={}),  # 실행한 interpret를 기록해야 한다
        notice_response(messageCode=None, interpretation=interpretation()),  # 조건도 코드도 없음
    ],
)
def test_invalid_notice_response_is_rejected(data):
    with pytest.raises(ValidationError):
        RagResponse.model_validate(data)


def test_higher_priority_condition_requires_its_code():
    state = interpretation(filters={"scopeNote": "episode", "referenceTitles": ["가"]})
    with pytest.raises(ValidationError):
        RagResponse.model_validate(notice_response(REFERENCE, interpretation=state))
    RagResponse.model_validate(notice_response(EPISODE, interpretation=state))


def test_new_codes_are_not_valid_on_other_responses():
    base = notice_response()
    for kind, extra in (
        ("RECOMMEND", {"recommendations": []}),
        ("CLARIFY", {"notice": "되묻기", "aiGenerated": True, "interpretation": interpretation(intent="clarify")}),
        ("OUT_OF_SCOPE", {"interpretation": interpretation(intent="out_of_scope")}),
    ):
        with pytest.raises(ValidationError):
            RagResponse.model_validate({**base, "responseType": kind, **extra})


# 실제 모드 분기 --------------------------------------------------------------------------------


def run_real(real, output, payload, **settings):  # noqa: F811
    fakes, http = real([output], **settings)
    response = post(http, payload)
    return fakes, response


@pytest.mark.parametrize(
    ("output", "code"),
    [
        (model_output(reference_titles=["인셉션"]), REFERENCE),
        (model_output(exclude_titles=["기생충"]), EXCLUDE),
        (model_output(scope_note="episode"), EPISODE),
        (model_output(filters={"media": "tv", "runtime_max": 40}), TV_RUNTIME),
    ],
)
def test_notice_is_returned_without_search(real, output, code):  # noqa: F811
    fakes, response = run_real(real, output, body(), condition_notice_enabled=True)
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code
    assert data["notice"] is None and data["recommendations"] is None and data["aiGenerated"] is False
    assert data["metadata"]["execution"].keys() == {"interpret"}
    assert data["metadata"]["mappingVersion"] is None and data["metadata"]["resultCount"] == 0
    assert len(fakes.gemini_calls) == 1  # 해석 한 번뿐이다(검색·선택·이유 생성 없음)


def test_only_the_highest_priority_notice_is_returned(real):  # noqa: F811
    output = model_output(
        reference_titles=["가"], exclude_titles=["나"], scope_note="episode", filters={"media": "tv", "runtime_max": 40}
    )
    _, response = run_real(real, output, body(), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EPISODE
    # 나머지 조건은 해석에 남는다(조건을 임의로 빼지 않는다)
    assert data["interpretation"]["filters"]["referenceTitles"] == ["가"]
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


def test_switch_off_does_not_create_notice(real):  # noqa: F811
    _, response = run_real(real, model_output(reference_titles=["가"]), body())
    assert response.status_code == 503


def test_no_unsupported_condition_goes_on_to_search_stage(real):  # noqa: F811
    # 안내는 미지원 조건이 있을 때만이다. 없으면 기존 분기(검색 단계 대기)를 그대로 따른다.
    _, response = run_real(real, model_output(), body(), condition_notice_enabled=True)
    assert response.status_code == 503


@pytest.mark.parametrize("intent", ["clarify", "out_of_scope", "title_search"])
def test_other_branches_keep_their_own_responses(real, intent):  # noqa: F811
    output = model_output(intent=intent, reference_titles=["가"], clarify_question="어떤 분위기세요?")
    _, response = run_real(real, output, body(), condition_notice_enabled=True)
    data = response.json()
    assert data["responseType"] != "CONDITION_NOTICE"
    RagResponse.model_validate(data)


def test_clarify_keeps_unsupported_condition_in_interpretation(real):  # noqa: F811
    # 되묻기에도 미지원 조건이 든 해석이 남을 수 있다. 그래서 요청의 코드 없이는 안내로 보지 않는다.
    output = model_output(intent="clarify", semantic_query="", clarify_question="무엇을요?", reference_titles=["가"])
    _, response = run_real(real, output, body(), condition_notice_enabled=True)
    data = response.json()
    assert data["responseType"] == "CLARIFY" and data["interpretation"]["filters"]["referenceTitles"] == ["가"]


# 후속 요청(모델 출력이 정한 대로 계약을 따른다) ------------------------------------------------


def follow_up(code, **changes):
    return body(
        query=changes.pop("query", "응"),
        previousInterpretation=previous_for(code),
        previousConditionNoticeCode=code,
        **changes,
    )


@pytest.mark.parametrize("code", CODES)
def test_unchanged_follow_up_repeats_the_same_notice(real, code):  # noqa: F811
    # 모델이 이전 조건을 그대로 이어간 것으로 답한 경우
    previous = previous_for(code)["filters"]
    output = model_output(
        intent="refine",
        reference_titles=previous.get("referenceTitles", []),
        exclude_titles=previous.get("excludeTitles", []),
        scope_note="episode" if previous.get("scopeNote") else "",
        filters={"media": previous["media"], "runtime_max": previous["runtimeMax"]} if "media" in previous else {},
    )
    fakes, response = run_real(real, output, follow_up(code), condition_notice_enabled=True)
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code
    assert len(fakes.gemini_calls) == 1


def test_released_condition_with_another_left_gets_next_notice(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "media": "tv", "runtimeMax": 40})
    payload = body(query="제목 제외는 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", filters={"media": "tv", "runtime_max": 40})  # 제목 제외만 빠짐
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert not any(key.endswith("excludeTitles") for key in data["interpretation"]["conditionSources"])


def test_release_with_nothing_left_goes_on_to_search_stage(real):  # noqa: F811
    payload = body(
        query="제목 제외는 빼줘", previousInterpretation=previous_for(EXCLUDE), previousConditionNoticeCode=EXCLUDE
    )
    _, response = run_real(real, model_output(intent="refine"), payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 검색 단계는 아직 열지 않는다(안내를 다시 만들지 않는다)


def test_changing_media_removes_tv_runtime_notice(real):  # noqa: F811
    previous = previous_for(TV_RUNTIME)
    payload = body(query="드라마로 바꿔줘", previousInterpretation=previous, previousConditionNoticeCode=TV_RUNTIME)
    output = model_output(intent="refine", filters={"media": "series", "runtime_max": 40})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 정책으로 시간 조건이 제거되어 미지원 조건이 없다


def test_released_condition_is_notified_again_when_restated(real):  # noqa: F811
    payload = body(
        query="기생충 빼고 추천해줘", previousInterpretation=interpretation(), previousConditionNoticeCode=None
    )
    del payload["previousConditionNoticeCode"]
    _, response = run_real(real, model_output(exclude_titles=["기생충"]), payload, condition_notice_enabled=True)
    assert response.json()["messageCode"] == EXCLUDE


def test_supported_conditions_and_exclusions_stay_with_notice(real):  # noqa: F811
    excluded = ["00000000-0000-7000-8000-000000000999"]
    previous = interpretation(filters={"referenceTitles": ["가"]}, effectiveConditions={"maxRuntimeMinutes": 90})
    payload = body(
        previousInterpretation=previous,
        previousConditionNoticeCode=REFERENCE,
        excludedContentIds=excluded,
    )
    output = model_output(intent="refine", reference_titles=["가"], filters={"runtime_max": 90})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == REFERENCE
    assert data["interpretation"]["effectiveConditions"] == {"maxRuntimeMinutes": 90}


def test_follow_up_without_code_follows_existing_branch(real):  # noqa: F811
    # 코드가 없으면 직전 응답이 안내였는지 해석만으로 추정하지 않는다. 이전 해석에 조건이 남아 있어도 마찬가지다.
    payload = body(query="응", previousInterpretation=previous_for(REFERENCE))
    output = model_output(intent="clarify", semantic_query="", clarify_question="무엇을 원하세요?")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.json()["responseType"] == "CLARIFY"


# 모델 입력 변환 --------------------------------------------------------------------------------


def previous_state(**changes):
    return json.loads(previous_text(Interpretation.model_validate(interpretation(**changes))))


def test_previous_text_carries_scope_note():
    state = previous_state(filters={"scopeNote": "episode"})
    assert state["scope_note"] == "episode"
    assert "scope_note" not in previous_state(filters={})  # 없으면 키를 만들지 않는다


def test_previous_text_carries_runtime_only_in_effective_conditions():
    state = previous_state(
        filters={"media": "tv"}, effectiveConditions={"minRuntimeMinutes": 0, "maxRuntimeMinutes": 40}
    )
    assert state["filters"]["runtime_min"] == 0 and state["filters"]["runtime_max"] == 40


def test_previous_text_prefers_filters_runtime():
    state = previous_state(filters={"runtimeMax": 30}, effectiveConditions={"maxRuntimeMinutes": 40})
    assert state["filters"]["runtime_max"] == 30


def test_gemini_input_contains_previous_unsupported_conditions(real):  # noqa: F811
    fakes, response = run_real(
        real,
        model_output(intent="refine", reference_titles=["가"]),
        follow_up(REFERENCE),
        condition_notice_enabled=True,
    )
    sent = json.dumps(fakes.gemini_calls[0], ensure_ascii=False)
    assert "작품 가" in sent and response.status_code == 200


# 인물 0건 ---------------------------------------------------------------------------------------


def test_people_zero_notice_asks_to_change_names_or_conditions():
    from app.candidates import CandidateSet
    from app.config import Settings
    from app.interpret import Interpreted
    from app.messages import PEOPLE_ZERO_NOTICE, ZERO_NOTICE
    from app.recommend import assemble

    settings = Settings(_env_file=None)
    empty = CandidateSet(relevance=[], famous=[], mapping_version="m", policy_version="p")
    for filters, expected in (({"people": ["배우 가"]}, PEOPLE_ZERO_NOTICE), ({}, ZERO_NOTICE)):
        state = interpretation(filters=filters)
        response = assemble(
            settings, state, Interpreted(state, "", [], {}), empty, [], None, {}, {"generate": None, "backfill": None}
        )
        assert response["messageCode"] == "M1" and response["recommendations"] == []
        assert response["notice"] == expected
        assert "찾지 못했어요" not in response["notice"]  # M1 문구를 되풀이하지 않는다
        RagResponse.model_validate(response)


# 모의 응답 --------------------------------------------------------------------------------------


@pytest.mark.parametrize("marker", ["[mock:notice]"])
def test_mock_notice_marker(client, marker):  # noqa: F811
    data = ok(client, body(query=f"{marker} 비슷한 영화"))
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == REFERENCE
    assert data["notice"] is None and data["metadata"]["mock"] is True


@pytest.mark.parametrize("code", CODES)
def test_mock_follow_up_repeats_the_notice_for_a_valid_code(client, code):  # noqa: F811
    data = ok(client, follow_up(code))
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code


def test_condition_notice_module_exports_priority():
    assert condition_notice.PRIORITY == tuple(CODES)


# 코드가 있는 후속 요청의 보강 ---------------------------------------------------------------------


def test_openapi_does_not_advertise_null_for_the_code_field():
    schema = RagRequest.model_json_schema()["properties"]["previousConditionNoticeCode"]
    # 명시 null은 허용하지 않는다: 타입은 문자열 enum뿐이고 null 가지(anyOf)가 없다
    assert schema["type"] == "string" and "anyOf" not in schema and None not in schema["enum"]


def test_mock_notice_records_interpret_execution(client):  # noqa: F811
    data = ok(client, body(query="[mock:notice] 비슷한 영화"))
    assert set(data["metadata"]["execution"]) == {"interpret"}


@pytest.mark.parametrize("code", CODES)
def test_clarify_after_notice_keeps_previous_conditions_and_repeats_notice(real, code):  # noqa: F811
    # 직전이 안내였는데 모델이 되묻기로 답해도 조건을 풀지 않고 같은 안내를 한다
    output = model_output(intent="clarify", semantic_query="", clarify_question="무엇을요?")
    fakes, response = run_real(real, output, follow_up(code), condition_notice_enabled=True)
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code
    assert data["interpretation"]["filters"] == previous_for(code)["filters"]
    assert data["interpretation"]["intent"] == "refine"


def test_clarify_after_notice_still_clarifies_when_only_the_code_is_missing(real):  # noqa: F811
    output = model_output(intent="clarify", semantic_query="", clarify_question="무엇을요?")
    payload = body(query="응", previousInterpretation=previous_for(REFERENCE))
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.json()["responseType"] == "CLARIFY"


def test_released_title_is_removed_from_previous_semantic_query(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["기생충"], "media": "tv", "runtimeMax": 40},
        semanticQuery="기생충 빼고 잔잔한 드라마",
    )
    payload = body(query="제목 제외는 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(
        intent="refine", semantic_query="기생충 빼고 잔잔한 드라마", filters={"media": "tv", "runtime_max": 40}
    )
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert "기생충" not in data["interpretation"]["semanticQuery"]
    assert "잔잔한 드라마" in data["interpretation"]["semanticQuery"]


def test_kept_title_stays_in_semantic_query(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["기생충"]}, semanticQuery="기생충 빼고 잔잔한 드라마")
    payload = body(query="응", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", semantic_query="기생충 빼고 잔잔한 드라마", exclude_titles=["기생충"])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert "기생충" in response.json()["interpretation"]["semanticQuery"]


@pytest.mark.parametrize(
    ("key", "camel", "public"),
    [("runtime_min", "runtimeMin", "minRuntimeMinutes"), ("runtime_max", "runtimeMax", "maxRuntimeMinutes")],
)
def test_zero_runtime_boundary_survives_a_follow_up(real, key, camel, public):  # noqa: F811
    previous = interpretation(filters={"media": "tv", camel: 0})
    previous["effectiveConditions"] = {public: 0}
    payload = body(query="응", previousInterpretation=previous, previousConditionNoticeCode=TV_RUNTIME)
    output = model_output(intent="refine", filters={"media": "tv", key: 0})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["effectiveConditions"] == {public: 0}


def test_zero_from_the_model_alone_is_still_dropped(real):  # noqa: F811
    # 모델이 "없음"을 0으로 내는 일이 있어, 이어받은 값이 아니면 0을 조건으로 보지 않는다
    output = model_output(filters={"media": "tv", "runtime_min": 0})
    _, response = run_real(real, output, body(), condition_notice_enabled=True)
    assert response.status_code == 503


def test_media_switch_records_the_time_condition_removed_by_policy():
    previous = Interpretation.model_validate(
        interpretation(filters={"media": "tv", "runtimeMax": 40}, effectiveConditions={"maxRuntimeMinutes": 40})
    )
    req = request(
        previousInterpretation=previous.model_dump(exclude_unset=True), previousConditionNoticeCode=TV_RUNTIME
    )
    from app.interpret import combine

    filters, effective, sources, ignored = combine(req, "refine", {"media": "series"})
    assert filters == {"media": "series"} and effective == {}
    assert {item["field"] for item in ignored} == {"filters.runtimeMax", "effectiveConditions.maxRuntimeMinutes"}
    assert not any("untime" in key for key in sources)


# 풀겠다는 말이 없는 후속 요청은 조건을 유지한다 -----------------------------------------------------


def lost_everything_output():
    """모델이 이전 조건을 하나도 이어받지 않은 출력(모델이 빠뜨린 경우)."""
    return model_output(intent="refine")


@pytest.mark.parametrize("query", ["응", "다른 3편 추천해 줘", "좋아요"])
@pytest.mark.parametrize("code", CODES)
def test_follow_up_without_release_words_holds_conditions_the_model_dropped(real, code, query):  # noqa: F811
    _, response = run_real(real, lost_everything_output(), follow_up(code, query=query), condition_notice_enabled=True)
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code
    assert data["interpretation"]["filters"] == previous_for(code)["filters"]


def test_new_supported_condition_stays_with_the_held_notice(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=["나"], filters={"genres_any": ["코미디"]})
    _, response = run_real(real, output, follow_up(EXCLUDE, query="코미디로 추천해 줘"), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE and data["interpretation"]["filters"]["genresAny"]


@pytest.mark.parametrize("query", ["제목 제외는 빼줘", "그 조건은 빼줘", "제외 조건 없이 추천해 줘", "그건 해제해 줘"])
def test_explicit_release_words_let_the_model_output_stand(real, query):  # noqa: F811
    _, response = run_real(
        real, lost_everything_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True
    )
    assert response.status_code == 503  # 해제로 받아들이면 미지원 조건이 없어 검색 단계로 간다


def test_tv_runtime_is_held_unless_the_media_was_changed(real):  # noqa: F811
    _, held = run_real(real, lost_everything_output(), follow_up(TV_RUNTIME), condition_notice_enabled=True)
    data = held.json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"] == {"media": "tv", "runtimeMax": 40}
    # 사용자가 매체를 바꾼 것은 막지 않는다(드라마는 시간 조건을 쓰지 않는다)
    changed = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(real, changed, follow_up(TV_RUNTIME, query="드라마로 바꿔줘"), condition_notice_enabled=True)
    assert response.status_code == 503


def test_without_the_code_nothing_is_held(real):  # noqa: F811
    payload = body(query="응", previousInterpretation=previous_for(EXCLUDE))
    _, response = run_real(real, lost_everything_output(), payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 코드가 없으면 직전이 안내였는지 추정하지 않는다


# 제목 정리 -------------------------------------------------------------------------------------


def test_strip_titles_keeps_longer_words():
    from app.interpret import strip_titles

    assert strip_titles("봄날 배경의 영화", ["봄"]) == "봄날 배경의 영화"
    assert strip_titles("봄을 닮은 영화", ["봄"]) == "닮은 영화"
    assert strip_titles("기생충 빼고 잔잔한 드라마", ["기생충"]) == "빼고 잔잔한 드라마"
    assert strip_titles("기생충이랑 인셉션", ["기생충", "인셉션"]) == ""


def test_title_kept_in_the_other_list_is_not_removed(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["인셉션"], "referenceTitles": ["인셉션"]}, semanticQuery="인셉션 같은 잔잔한 영화"
    )
    payload = body(query="제목 제외는 빼줘", previousInterpretation=previous, previousConditionNoticeCode=REFERENCE)
    output = model_output(intent="refine", semantic_query="인셉션 같은 잔잔한 영화", reference_titles=["인셉션"])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == REFERENCE and "인셉션" in data["interpretation"]["semanticQuery"]


def test_empty_result_after_strip_does_not_bring_back_the_release_sentence(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["시험작"], "media": "tv", "runtimeMax": 40}, semanticQuery="시험작"
    )
    payload = body(
        query="시험작 제외 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE
    )
    output = model_output(intent="refine", semantic_query="시험작", filters={"media": "tv", "runtime_max": 40})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert "시험작" not in data["interpretation"]["semanticQuery"] and data["interpretation"]["semanticQuery"]


# 0분과 정책 기록 -------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["runtime_min", "runtime_max"])
def test_zero_minutes_written_in_the_sentence_is_a_value(real, key):  # noqa: F811
    output = model_output(filters={"media": "tv", key: 0})
    _, response = run_real(
        real, output, body(query="TV로 러닝타임 0분 조건으로 추천해 줘"), condition_notice_enabled=True
    )
    assert response.json()["messageCode"] == TV_RUNTIME


def test_policy_record_for_media_switch_needs_the_tv_runtime_code():
    from app.interpret import combine

    previous = interpretation(filters={"media": "tv", "runtimeMax": 40}, effectiveConditions={"maxRuntimeMinutes": 40})
    without_code = request(previousInterpretation=previous)
    assert combine(without_code, "recommend", {"media": "series"})[3] == []
    with_code = request(previousInterpretation=previous, previousConditionNoticeCode=TV_RUNTIME)
    assert combine(with_code, "refine", {"media": "series"})[3] != []


# 해제 범위: 분명히 말한 종류만 푼다 (Codex 재점검 반례) ---------------------------------------------


def both_conditions():
    """제목 제외와 TV 시간이 함께 남은 이전 해석. 직전 안내는 제목 제외였다."""
    return interpretation(filters={"excludeTitles": ["나"], "media": "tv", "runtimeMax": 40})


def follow_both(query, code=EXCLUDE):
    return body(query=query, previousInterpretation=both_conditions(), previousConditionNoticeCode=code)


def outcome(real, query, output=None, code=EXCLUDE):  # noqa: F811
    _, response = run_real(
        real, output or lost_everything_output(), follow_both(query, code), condition_notice_enabled=True
    )
    return response


def test_that_condition_releases_only_the_announced_type(real):  # noqa: F811
    # 모델이 두 조건을 모두 빠뜨려도 "그 조건"은 직전 안내(제목 제외)만 푼다. TV 시간은 유지되어 다음 안내가 나온다
    data = outcome(real, "그 조건은 빼줘").json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


@pytest.mark.parametrize("query", ["어느 걸 빼야 할지 모르겠어", "응"])
def test_unclear_release_keeps_everything(real, query):  # noqa: F811
    data = outcome(real, query).json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


@pytest.mark.parametrize("query", ["무서운 장면 없이 추천해 줘", "그 조건은 빼지 말고 다른 3편 추천해 줘"])
def test_sentences_that_are_not_a_release_follow_the_model_output(real, query):  # noqa: F811
    # 실제 모델은 이런 문장에서 이전 조건을 유지했다. 코드는 모델 출력을 그대로 따른다
    output = model_output(
        intent="refine", exclude_titles=["나"], filters={"media": "tv", "runtime_max": 40, "genres_none": ["공포"]}
    )
    data = outcome(real, query, output).json()
    assert data["messageCode"] == EXCLUDE and data["interpretation"]["filters"]["runtimeMax"] == 40


def test_named_type_release_follows_the_model_output(real):  # noqa: F811
    # 실제 모델 20건 중 "TV 시간은 빼줘"는 시간만 풀고 제목 제외는 유지했다. 종류를 직접 말하면 코드는 덮지 않는다
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv"})
    data = outcome(real, "TV 시간은 빼줘", output).json()
    assert data["messageCode"] == EXCLUDE and "runtimeMax" not in data["interpretation"]["filters"]


def test_compound_sentence_keeps_what_the_model_kept(real):  # noqa: F811
    # 실제 모델 20건 중 "시간 제한은 유지하고 제목 제외만 빼줘": 모델이 정확했다. 낱말로 덮으면 시간까지 풀린다
    output = model_output(intent="refine", filters={"media": "tv", "runtime_max": 40})
    data = outcome(real, "시간 제한은 유지하고 제목 제외만 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["runtimeMax"] == 40
    assert "excludeTitles" not in data["interpretation"]["filters"]


def test_both_named_types_released_goes_on_to_search_stage(real):  # noqa: F811
    assert outcome(real, "제목 제외랑 시간 제한 둘 다 빼줘").status_code == 503


@pytest.mark.parametrize(
    "query", ["러닝타임 영 분 이하로 TV 추천해 줘", "TV 러닝타임 ０분 이하", "러닝타임 0 분 이하 TV"]
)
def test_zero_minutes_is_recognised_in_other_spellings(real, query):  # noqa: F811
    output = model_output(filters={"media": "tv", "runtime_max": 0})
    _, response = run_real(real, output, body(query=query), condition_notice_enabled=True)
    assert response.json()["messageCode"] == TV_RUNTIME


@pytest.mark.parametrize("query", ["러닝타임 1.0분 이하 TV", "러닝타임 10분 이하 TV", "러닝타임 100분 이하 TV"])
def test_zero_inside_another_number_is_not_a_zero_bound(real, query):  # noqa: F811
    output = model_output(filters={"media": "tv", "runtime_max": 0})
    _, response = run_real(real, output, body(query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 모델이 잘못 낸 0은 버린다


def test_policy_record_uses_whether_the_time_was_released():
    from app.interpret import combine

    with_exclude = interpretation(
        filters={"excludeTitles": ["나"], "media": "tv", "runtimeMax": 40},
        effectiveConditions={"maxRuntimeMinutes": 40},
    )
    only_time = interpretation(filters={"media": "tv", "runtimeMax": 40}, effectiveConditions={"maxRuntimeMinutes": 40})

    def recorded(previous, query, code):
        extra = {} if code is None else {"previousConditionNoticeCode": code}  # 명시 null은 거절되므로 생략한다
        req = request(query=query, previousInterpretation=previous, **extra)
        return combine(req, "refine", {"media": "series"})[3]

    assert recorded(with_exclude, "드라마로 바꿔줘", EXCLUDE)  # 제목 제외 안내 뒤에도 정책으로 지워진 시간을 기록한다
    assert recorded(only_time, "드라마로 바꿔줘", TV_RUNTIME)
    assert not recorded(only_time, "드라마로 바꾸고 시간 제한은 빼줘", TV_RUNTIME)  # 사용자가 직접 풀었다
    assert not recorded(only_time, "드라마로 바꿔줘", None)  # 코드가 없으면 이전 시간을 보지 않는다


# 모델이 일부만 돌려줘도 저장된 값은 유지한다 (Codex 4차 지적 c) -----------------------------------------


def test_partial_model_list_is_completed_from_the_saved_value(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["가", "나"]})
    payload = body(query="응", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", exclude_titles=["나"])  # 모델이 한 편만 돌려줌
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == ["가", "나"]


def test_new_title_is_added_to_the_saved_list(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["가"]})
    payload = body(query="다 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", exclude_titles=["가", "다"])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == ["가", "다"]


def test_people_condition_is_held_on_a_plain_continuation(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "people": ["배우 가"]})
    kept = body(query="응", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    _, response = run_real(real, lost_everything_output(), kept, condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["people"] == ["배우 가"]


def test_people_release_follows_the_model_output(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "people": ["배우 가"]})
    freed = body(query="배우 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", exclude_titles=["나"])  # 모델이 인물만 풀었다
    _, response = run_real(real, output, freed, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE and "people" not in data["interpretation"]["filters"]


# 되묻기 분기는 안내를 이어갈 때만 바꾼다 / 인물 해제 / 목록 상한 (PR 점검 반영) -------------------------


def clarify_output():
    return model_output(intent="clarify", semantic_query="", clarify_question="어떤 분위기세요?")


@pytest.mark.parametrize("query", ["응", "네", "좋아요", "다른 3편 추천해 줘", "다시 추천해 줘", "오케이!"])
def test_continuing_sentence_after_notice_repeats_the_notice_even_if_model_clarifies(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.json()["messageCode"] == EXCLUDE


@pytest.mark.parametrize("query", ["제목 제외는 빼줘", "그 조건은 빼줘"])
def test_release_sentence_after_notice_is_also_a_continuation(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 풀린 뒤 미지원 조건이 없어 검색 단계로 간다


@pytest.mark.parametrize(
    "query", ["새 추천으로 시작할게. 아직 원하는 조건은 없어.", "음...", "뭐가 좋을까?", "다른 얘기 좀 해도 돼?"]
)
def test_new_sentence_that_needs_a_question_still_gets_clarify(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    data = response.json()
    assert data["responseType"] == "CLARIFY" and data["notice"] == "어떤 분위기세요?"


@pytest.mark.parametrize(("saved_count", "expected"), [(99, 200), (100, 502)])
def test_saved_titles_plus_a_new_one_pass_at_100_and_end_with_an_error_at_101(real, saved_count, expected):  # noqa: F811
    # 박준우 님 리뷰: 상한을 넘으면 일부만 반영하지 않고 검색 전에 오류로 끝낸다(100개는 통과, 101개는 오류)
    saved = [f"작품{n:03d}" for n in range(saved_count)]
    previous = interpretation(filters={"excludeTitles": saved})
    payload = body(query="하나 더 빼고 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", exclude_titles=["새작품"])
    fakes, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == expected
    if expected == 200:
        data = response.json()
        assert data["messageCode"] == EXCLUDE
        assert data["interpretation"]["filters"]["excludeTitles"] == [*saved, "새작품"]  # 저장된 값과 새 값 모두 남는다


@pytest.mark.parametrize(("count", "expected"), [(100, 200), (101, 502)])
def test_model_titles_pass_at_100_and_end_with_an_error_at_101(real, count, expected):  # noqa: F811
    # 모델이 한 번에 내놓은 제외 제목도 100개로 자르지 않는다
    titles = [f"작품{n:03d}" for n in range(count)]
    _, response = run_real(
        real,
        model_output(intent="recommend", exclude_titles=titles),
        body(query="이것들은 빼고 추천해 줘"),
        condition_notice_enabled=True,
    )
    assert response.status_code == expected
    if expected == 200:
        assert response.json()["interpretation"]["filters"]["excludeTitles"] == titles


def interpretation_bytes(data):
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


def test_interpretation_size_passes_at_32768_bytes_and_ends_with_an_error_at_32769(real):  # noqa: F811
    def run(length):
        output = model_output(intent="recommend", exclude_titles=["a" * length])
        return run_real(real, output, body(query="이건 빼고 추천해 줘"), condition_notice_enabled=True)[1]

    base = run(100).json()["interpretation"]
    fit = 100 + 32768 - interpretation_bytes(base)  # 해석 전체가 정확히 32,768바이트가 되는 제목 길이
    at_limit = run(fit)
    assert at_limit.status_code == 200 and interpretation_bytes(at_limit.json()["interpretation"]) == 32768
    assert run(fit + 1).status_code == 502


# 재점검 반영: 이어가기 판별 엄격화, 인물·제목은 이전 값만 풀기, 크기 상한 ------------------------------------


@pytest.mark.parametrize(
    "query", ["다시 드라마 추천해 줘", "다시 처음부터 추천해 줘", "새로 시작할게", "다시 TV로 추천해 줘"]
)
def test_restart_or_new_condition_is_not_a_continuation(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.json()["responseType"] == "CLARIFY"


@pytest.mark.parametrize("query", ["다른 작품 추천해 줘", "다른 세 편 추천해 줘", "네, 그렇게 해 주세요"])
def test_more_continuation_sentences(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.json()["messageCode"] == EXCLUDE


def test_release_with_unclear_target_keeps_conditions_and_shows_the_fixed_notice(real):  # noqa: F811
    _, response = run_real(
        real, clarify_output(), follow_both("아무 조건이나 하나 빼줘"), condition_notice_enabled=True
    )
    data = response.json()
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == EXCLUDE
    assert data["notice"] is None and data["interpretation"]["filters"]["runtimeMax"] == 40


def people_previous():
    return interpretation(
        filters={"excludeTitles": ["나"], "people": ["배우 가", "배우 나"], "media": "tv", "runtimeMax": 40}
    )


def people_payload(query):
    return body(query=query, previousInterpretation=people_previous(), previousConditionNoticeCode=EXCLUDE)


def people_output(**changes):
    return model_output(intent="refine", exclude_titles=["나"], people=["배우 가", "배우 나"], **changes)


def test_people_kept_when_the_sentence_also_releases_something_else(real):  # noqa: F811
    output = people_output(filters={"media": "tv"})
    _, response = run_real(
        real, output, people_payload("배우 조건은 그대로 두고 시간 제한만 빼줘"), condition_notice_enabled=True
    )
    data = response.json()
    assert data["interpretation"]["filters"]["people"] == ["배우 가", "배우 나"]
    assert "runtimeMax" not in data["interpretation"]["filters"]


def test_partial_people_release_is_left_to_the_model(real):  # noqa: F811
    output = people_output(filters={"media": "tv", "runtime_max": 40})
    output["people"] = ["배우 나"]  # 모델이 "배우 가만" 풀어 한 명만 남겼다
    _, response = run_real(
        real, output, people_payload("인물 조건에서 배우 가만 지워줘"), condition_notice_enabled=True
    )
    assert response.json()["interpretation"]["filters"]["people"] == ["배우 나"]


def test_released_people_names_are_removed_from_the_search_sentence(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["나"], "people": ["배우 가"]}, semanticQuery="배우 가 나오는 잔잔한 영화"
    )
    payload = body(query="배우 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", semantic_query="배우 가 나오는 잔잔한 영화", exclude_titles=["나"])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    query = response.json()["interpretation"]["semanticQuery"]
    assert "배우 가" not in query and "잔잔한 영화" in query


def test_new_title_survives_when_the_old_ones_are_released(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=["인셉션"], filters={"media": "tv", "runtime_max": 40})
    _, response = run_real(
        real, output, follow_both("제목 제외는 빼고 인셉션을 제외해 줘"), condition_notice_enabled=True
    )
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == ["인셉션"]


def test_oversized_merge_ends_with_an_error_instead_of_dropping_new_values(real):  # noqa: F811
    # 박준우 님 리뷰: 해석 크기를 넘으면 새 값을 버리고 이어가지 않고 검색 전에 오류로 끝낸다
    saved = [f"{n:02d}" + "가" * 198 for n in range(40)]
    new = [f"{n:02d}" + "나" * 198 for n in range(20)]
    previous = interpretation(filters={"excludeTitles": saved})
    payload = body(query="더 빼고 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="refine", exclude_titles=[*saved, *new])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502


def test_restart_with_release_words_is_not_a_continuation(real):  # noqa: F811
    # 해제어가 있어도 "처음부터 다시 시작"은 안내를 이어가는 문장이 아니다
    query = "처음부터 다시 시작할게. 조건은 다 빼줘"
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.json()["responseType"] == "CLARIFY"


# 마지막 점검 반영: 이어가기 오인, 재시작, 새 기준 작품, 크기 보정이 해제를 되돌리지 않음 ---------------------


@pytest.mark.parametrize("query", ["무서운 장면 없이 추천해 줘", "다시 추천하지마", "다시 추천 안 할래"])
def test_new_condition_or_refusal_is_not_a_continuation(real, query):  # noqa: F811
    _, response = run_real(real, clarify_output(), follow_up(EXCLUDE, query=query), condition_notice_enabled=True)
    assert response.json()["responseType"] == "CLARIFY"


def test_restart_with_a_new_request_does_not_bring_back_old_conditions(real):  # noqa: F811
    output = model_output(intent="recommend", semantic_query="잔잔한 영화")
    payload = follow_up(EXCLUDE, query="새로 시작할게. 이번엔 잔잔한 영화 추천해 줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 이전 제목 제외·시간이 되살아나지 않아 안내 없이 검색 단계로 간다


def test_new_reference_title_survives_a_release_of_another_condition(real):  # noqa: F811
    previous = interpretation(filters={"media": "tv", "runtimeMax": 40})
    payload = body(
        query="시간 제한 없이 새 작품과 비슷한 영화를 추천해 줘",
        previousInterpretation=previous,
        previousConditionNoticeCode=TV_RUNTIME,
    )
    output = model_output(intent="refine", reference_titles=["새 작품"], filters={"media": "movie"})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == REFERENCE
    assert data["interpretation"]["filters"]["referenceTitles"] == ["새 작품"]


def test_oversized_new_titles_after_a_release_end_with_an_error(real):  # noqa: F811
    saved = ["기존작"]
    new = [f"{n:02d}" + "나" * 598 for n in range(60)]  # 새 값만으로 32KiB를 넘는다
    previous = interpretation(filters={"excludeTitles": saved, "media": "tv", "runtimeMax": 40})
    payload = body(
        query="기존 제목 제외는 빼고 다음 작품들을 새로 제외해 줘",
        previousInterpretation=previous,
        previousConditionNoticeCode=EXCLUDE,
    )
    output = model_output(intent="refine", exclude_titles=new, filters={"media": "tv", "runtime_max": 40})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502  # 풀겠다고 한 기존 제목을 되살리거나 새 제목을 줄여서 통과시키지 않는다


def test_oversized_reference_titles_end_with_an_error(real):  # noqa: F811
    new = [f"{n:02d}" + "나" * 598 for n in range(60)]
    payload = follow_up(EXCLUDE, query="비슷한 작품도 찾아줘")
    output = model_output(intent="refine", exclude_titles=["나"], reference_titles=new)
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502  # 조건 종류를 남기고 줄여서 통과시키지 않는다


def test_recommend_word_with_a_free_suffix_is_not_a_continuation(real):  # noqa: F811
    _, response = run_real(
        real, clarify_output(), follow_up(EXCLUDE, query="다시 추천받기"), condition_notice_enabled=True
    )
    assert response.json()["responseType"] == "CLARIFY"


# 마지막 점검(aaf1970) 반영: 부정 재시작, 별개의 부정 요청, 크기 보정이 조건을 없애지 않음 ---------------------


def test_negated_restart_keeps_the_saved_conditions(real):  # noqa: F811
    # 실제 모델은 이 문장에서 모든 조건을 유지했다
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv", "runtime_max": 40})
    payload = follow_both("새로 시작하지 말고 지금 조건 그대로 추천해 줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_separate_negated_request_does_not_cancel_an_earlier_release(real):  # noqa: F811
    query = "그 조건은 빼고 공포는 추천하지 말아줘"
    output = model_output(intent="refine", filters={"media": "tv", "runtime_max": 40})
    _, response = run_real(real, output, follow_both(query), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME and "excludeTitles" not in data["interpretation"]["filters"]


def test_clarify_with_release_and_a_separate_negation_still_continues(real):  # noqa: F811
    query = "그 조건은 빼고 공포는 추천하지 말아줘"
    _, response = run_real(real, clarify_output(), follow_both(query), condition_notice_enabled=True)
    assert response.json()["responseType"] != "CLARIFY"


def test_size_fix_never_removes_a_whole_condition_kind(real):  # noqa: F811
    # 새로 말한 제외 제목 한 편이 혼자 상한을 넘으면 조건을 조용히 없애지 않고 오류로 끝낸다(검색으로 넘기지 않는다)
    huge = ["가" * 40000]
    previous = interpretation(filters={"excludeTitles": ["기존작"], "media": "tv", "runtimeMax": 40})
    payload = body(
        query="기존 제목 제외는 빼고 이걸 제외해 줘",
        previousInterpretation=previous,
        previousConditionNoticeCode=EXCLUDE,
    )
    output = model_output(intent="refine", exclude_titles=huge, filters={"media": "tv", "runtime_max": 40})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502


def test_oversized_new_titles_with_new_people_end_with_an_error(real):  # noqa: F811
    previous = interpretation(filters={"referenceTitles": ["기준"], "people": ["배우 가"]})
    new_titles = [f"{n:02d}" + "나" * 598 for n in range(60)]
    payload = body(
        query="더 비슷한 작품도 찾아줘", previousInterpretation=previous, previousConditionNoticeCode=REFERENCE
    )
    output = model_output(intent="refine", reference_titles=["기준", *new_titles], people=["배우 가", "배우 새"])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502


# 9차 점검 반영: 재시작 부정은 표현에 붙은 것만, 되묻기에서도 현재 조건 유지, 크기 보정의 위치·대상 -------------


@pytest.mark.parametrize("query", ["새로 시작할게. 공포는 추천하지 말아줘", "처음부터 다시 할게. 공포는 빼고"])
def test_other_negation_does_not_hide_a_real_restart(real, query):  # noqa: F811
    output = model_output(intent="recommend", semantic_query="잔잔한 영화")
    _, response = run_real(real, output, follow_both(query), condition_notice_enabled=True)
    assert response.status_code == 503  # 이전 제목 제외·시간이 되살아나지 않는다


@pytest.mark.parametrize(
    "query", ["새로 시작할 필요는 없어. 지금 조건 그대로 추천해 줘", "새로 시작하지 말고 그대로 추천해 줘"]
)
def test_negation_attached_to_restart_is_not_a_restart(query):
    from app.interpret import restarts

    assert not restarts(request(query=query))
    assert restarts(request(query="새로 시작할게. 공포는 추천하지 말아줘"))


def test_clarify_continuation_keeps_what_the_model_already_extracted(real):  # noqa: F811
    output = model_output(
        intent="clarify", semantic_query="", clarify_question="무엇을요?", filters={"genres_none": ["공포"]}
    )
    query = "그 조건은 빼고 공포는 추천하지 말아줘"
    _, response = run_real(real, output, follow_both(query), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME and data["interpretation"]["filters"]["genresNone"]


def long_names(prefix, count, chars):
    return [f"{prefix}{n:02d}" + "가" * chars for n in range(count)]


@pytest.mark.parametrize("new_first", [True, False])
def test_overflow_ends_with_an_error_instead_of_trimming_new_values(real, new_first):  # noqa: F811
    # 저장된 인물(작음)에 짧은 새 인물을 더했고, 초과는 새 기준 작품이 일으켰다. 일부를 조용히 빼지 않고 오류로 끝낸다
    saved = long_names("저장", 40, 100)
    previous = interpretation(filters={"referenceTitles": ["기준"], "people": saved})
    payload = body(query="더 찾아줘", previousInterpretation=previous, previousConditionNoticeCode=REFERENCE)
    people = ["짧은 새 배우", *saved] if new_first else [*saved, "짧은 새 배우"]
    output = model_output(intent="refine", reference_titles=["기준", *long_names("기준새", 30, 300)], people=people)
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502


def test_overflow_by_new_values_ends_with_an_error_even_when_saved_values_are_larger(real):  # noqa: F811
    saved = long_names("저장", 80, 100)
    previous = interpretation(filters={"referenceTitles": ["기준"], "people": saved})
    payload = body(query="더 찾아줘", previousInterpretation=previous, previousConditionNoticeCode=REFERENCE)
    output = model_output(
        intent="refine", reference_titles=["기준", *long_names("기준새", 10, 300)], people=[*saved, "짧은 새 배우"]
    )
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 502


# 실제 모델 20건 기반: 코드가 개입하는 곳과 모델을 따르는 곳 --------------------------------------------


@pytest.mark.parametrize(
    ("query", "mode"),
    [
        ("응", "hold"),
        ("다른 3편 추천해 줘", "hold"),
        ("아무 조건이나 하나 빼줘", "hold"),  # 해제 대상이 불분명
        ("그 조건은 빼줘", "type"),
        ("제목 제외는 빼줘", "named"),  # 종류를 직접 말함: 그 종류는 모델 출력을 따른다
        ("시간 제한은 유지하고 제목 제외만 빼줘", "named"),  # 두 종류: 모델이 구분했을 때만 따른다
        ("제목 제외 없이 추천해 줘", "named"),  # "없이"도 종류를 말하면 해제로 본다
        ("배우 조건은 빼줘", "named"),
        ("그 조건은 빼고 배우 가 출연작 추천해 줘", "type"),  # 새 조건을 더해도 직전 안내 종류만 푼다
        ("그 조건은 빼지 말고 다른 3편 추천해 줘", "hold"),  # 풀지 말라고 분명히 말했다
        ("시리즈 단위로 추천해 줘", "hold"),  # 풀겠다는 말이 없다: 말하지 않은 조건은 그대로 둔다
        ("코미디로 추천해 줘", "hold"),
        ("무서운 장면 없이 추천해 줘", "hold"),
        ("새로 시작할게. 조건은 다 빼줘", "model"),  # 재시작
    ],
)
def test_follow_up_mode(query, mode):
    from app.interpret import follow_up_mode

    req = request(query=query, previousInterpretation=both_conditions(), previousConditionNoticeCode=EXCLUDE)
    assert follow_up_mode(req) == mode


def test_restart_and_no_code_follow_the_model(real):  # noqa: F811
    from app.interpret import follow_up_mode

    both = both_conditions()
    assert follow_up_mode(request(query="새로 시작할게. 조건은 다 빼줘", previousInterpretation=both)) == "model"


def test_no_code_means_the_model_output_is_always_followed():
    from app.interpret import follow_up_mode

    assert follow_up_mode(request(query="응", previousInterpretation=both_conditions())) == "model"


def test_series_unit_without_a_release_word_does_not_release_the_episode(real):  # noqa: F811
    # 합의(docs#97): 명시한 조건만 제거한다. "시리즈 단위로"만으로는 회차를 풀지 않는다. 모델이 풀었어도 코드가 되돌린다
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(
        real, output, follow_up(EPISODE, query="시리즈 단위로 추천해 줘"), condition_notice_enabled=True
    )
    data = response.json()
    assert response.status_code == 200 and data["messageCode"] == EPISODE
    assert data["interpretation"]["filters"]["scopeNote"] == "episode"


def test_release_word_with_series_unit_releases_the_episode(real):  # noqa: F811
    # 안내 문구("회차 조건을 빼고 시리즈 단위로")를 따른 요청: 회차를 풀고 남은 미지원 조건이 없으니 검색 단계로 간다
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(
        real,
        output,
        follow_up(EPISODE, query="회차 조건은 빼고 시리즈 단위로 추천해 줘"),
        condition_notice_enabled=True,
    )
    assert response.status_code == 503  # 검색은 아직 연결되지 않았다


def test_episode_release_keeps_the_title_exclusion_the_model_dropped(real):  # noqa: F811
    previous = interpretation(filters={"scopeNote": "episode", "excludeTitles": ["나"]})
    payload = body(
        query="회차 조건은 빼고 시리즈 단위로 추천해 줘",
        previousInterpretation=previous,
        previousConditionNoticeCode=EPISODE,
    )
    _, response = run_real(real, lost_everything_output(), payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert "scopeNote" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


def test_episode_number_again_keeps_the_episode(real):  # noqa: F811
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(real, output, follow_up(EPISODE, query="3화로 추천해 줘"), condition_notice_enabled=True)
    assert response.json()["messageCode"] == EPISODE


def test_that_condition_fixes_a_model_that_released_the_wrong_type(real):  # noqa: F811
    # 실제 모델: "그 조건은 빼줘"에서 제목 제외는 남기고 시간을 풀었다(반대). 코드가 직전 안내 종류(제목 제외)만 푼다
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv"})
    data = outcome(real, "그 조건은 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_named_release_after_clarify_is_applied_by_the_code(real):  # noqa: F811
    # 되묻기에서는 모델이 상태를 내지 않으므로 종류를 직접 말한 해제는 코드가 반영한다(시간은 유지)
    data = outcome(real, "제목 제외는 빼줘", clarify_output()).json()
    assert data["messageCode"] == TV_RUNTIME and "excludeTitles" not in data["interpretation"]["filters"]


# 10차 점검 반영: 새 조건을 더한 "그 조건", 부정 해제, 되묻기의 복합 문장·새 값 ----------------------------------


def test_that_condition_with_a_new_person_still_releases_only_the_announced_type(real):  # noqa: F811
    # 모델이 제목 제외를 남기고 시간을 풀었어도(반대), 새 인물을 더한 문장에서 직전 안내 종류만 푼다
    output = model_output(intent="refine", exclude_titles=["나"], people=["배우 가"], filters={"media": "tv"})
    data = outcome(real, "그 조건은 빼고 배우 가 출연작 추천해 줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["people"] == ["배우 가"]


def test_negated_release_keeps_the_conditions_even_if_the_model_lost_them(real):  # noqa: F811
    data = outcome(real, "그 조건은 빼지 말고 다른 3편 추천해 줘").json()  # 모델이 모든 조건을 빠뜨린 출력
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_compound_sentence_after_clarify_releases_only_the_verb_object(real):  # noqa: F811
    # 되묻기에서는 모델이 상태를 내지 않는다. "유지하고"의 시간 제한은 두고 동사가 받는 제목 제외만 푼다
    data = outcome(real, "시간 제한은 유지하고 제목 제외만 빼줘", clarify_output()).json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_new_title_survives_a_released_type_after_clarify(real):  # noqa: F811
    output = model_output(intent="clarify", semantic_query="", clarify_question="무엇을요?", exclude_titles=["새작품"])
    data = outcome(real, "기존 제목 제외는 빼고 새작품을 제외해 줘", output).json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["새작품"]


# 리뷰 반영: 풀겠다고 말한 조건만 풀고, 말하지 않은 조건은 모델이 빠뜨려도 되돌린다 -----------------------


def test_released_type_follows_the_model_and_the_others_come_back(real):  # noqa: F811
    # 제목 제외만 말했다. 모델이 시간 제한까지 빠뜨렸어도 시간 제한은 돌아와 다음 안내가 나온다
    data = outcome(real, "제목 제외는 빼줘").json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_released_type_is_released_even_if_only_that_type_was_named(real):  # noqa: F811
    # 시간 제한만 풀겠다고 했다. 모델이 제목 제외를 빠뜨려도 제목 제외는 돌아와 안내가 이어진다
    data = outcome(real, "시간 제한은 빼줘").json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert "runtimeMax" not in data["interpretation"]["filters"]


def test_keep_and_release_in_one_sentence_when_the_model_lost_both(real):  # noqa: F811
    # 리뷰 예시: "시간 제한은 유지하고 제목 제외만 빼줘". 모델이 둘 다 빠뜨려도 시간 제한은 돌아오고 제목 제외만 풀린다
    data = outcome(real, "시간 제한은 유지하고 제목 제외만 빼줘").json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["runtimeMax"] == 40
    assert "excludeTitles" not in data["interpretation"]["filters"]


def test_keep_and_release_in_one_sentence_when_the_model_got_it_backwards(real):  # noqa: F811
    # 모델이 반대로 틀렸다(제목 제외는 남기고 시간 제한만 뺌). 코드가 문장대로 바로잡는다
    output = model_output(intent="refine", exclude_titles=["나"])
    data = outcome(real, "시간 제한은 유지하고 제목 제외만 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["runtimeMax"] == 40
    assert "excludeTitles" not in data["interpretation"]["filters"]


def test_keep_wording_before_the_verb_object_is_respected(real):  # noqa: F811
    data = outcome(real, "제목 제외는 그대로 두고 시간 제한만 빼줘").json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert "runtimeMax" not in data["interpretation"]["filters"]


def test_keep_and_release_in_one_sentence_follows_a_model_that_told_them_apart(real):  # noqa: F811
    # 모델이 시간 제한은 남기고 제목 제외만 뺐다: 말한 대로다
    output = model_output(intent="refine", filters={"media": "tv", "runtime_max": 40})
    data = outcome(real, "시간 제한은 유지하고 제목 제외만 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_both_named_without_a_keep_word_are_both_released(real):  # noqa: F811
    assert outcome(real, "제목 제외랑 시간 제한 둘 다 빼줘").status_code == 503


@pytest.mark.parametrize("code", CODES)
def test_new_supported_condition_does_not_release_the_notice_condition(real, code):  # noqa: F811
    # "코미디로 추천해 줘"는 풀겠다는 말이 없다. 모델이 이전 조건을 빠뜨려도 같은 안내가 나온다
    output = model_output(intent="refine", filters={"genres_any": ["코미디"]})
    _, response = run_real(real, output, follow_up(code, query="코미디로 추천해 줘"), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == code
    assert data["interpretation"]["filters"].items() >= previous_for(code)["filters"].items()


def test_reference_release_with_a_new_genre_goes_on_to_search_stage(real):  # noqa: F811
    output = model_output(intent="refine", filters={"genres_any": ["코미디"]})
    query = "비슷한 작품을 찾는 조건은 빼고 코미디로 추천해 줘"
    _, response = run_real(real, output, follow_up(REFERENCE, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 기준 작품이 풀렸고 남은 미지원 조건이 없다


def test_releasing_people_keeps_the_notice_condition(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "people": ["배우 가"]})
    payload = body(query="배우 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    _, response = run_real(real, lost_everything_output(), payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert "people" not in data["interpretation"]["filters"]  # 인물은 말한 대로 풀렸다
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


def test_restart_still_follows_the_model(real):  # noqa: F811
    _, response = run_real(
        real,
        model_output(intent="recommend"),
        follow_both("새로 시작할게. 조건은 다 빼줘"),
        condition_notice_enabled=True,
    )
    assert response.status_code == 503  # 이전 조건을 되돌리지 않는다


# 2차 점검 반영: 해제 동사가 받는 대상, 해제 이행, 새 값 보존 ---------------------------------------------------


@pytest.mark.parametrize(
    ("query", "kinds", "people"),
    [
        ("제목 제외는 빼줘", {EXCLUDE}, False),
        ("제목 제외랑 시간 제한 둘 다 빼줘", {EXCLUDE, TV_RUNTIME}, False),
        ("시간 제한은 유지하고 제목 제외만 빼줘", {EXCLUDE}, False),
        ("제목 제외는 그대로 두고 시간 제한만 빼줘", {TV_RUNTIME}, False),
        ("비슷한 작품을 찾는 조건은 빼고 코미디로 추천해 줘", {REFERENCE}, False),
        ("회차 조건은 빼고 시리즈 단위로 추천해 줘", {EPISODE}, False),
        ("제목 제외는 빼고 배우 가는 유지해 줘", {EXCLUDE}, False),  # 인물은 동사의 대상이 아니다
        ("배우 조건은 빼줘", set(), True),
        ("시간 제한 없이 추천해 줘", {TV_RUNTIME}, False),
        # 낱말은 있어도 해제 동사가 받는 대상이 아니다
        ("분량 부담 없이 볼 만한 코미디로 추천해 줘", set(), False),
        ("시간 날 때 가볍게 추천해 줘", set(), False),
        ("시리즈 단위로 추천해 줘", set(), False),
        ("3화로 추천해 줘", set(), False),
    ],
)
def test_named_targets_are_only_what_the_release_verb_takes(query, kinds, people):
    from app.interpret import named_targets

    assert named_targets(query) == (kinds, people)


def tv_time_payload(query):
    previous = interpretation(filters={"media": "tv", "runtimeMax": 40})
    return body(query=query, previousInterpretation=previous, previousConditionNoticeCode=TV_RUNTIME)


def test_effort_free_word_is_not_a_time_release(real):  # noqa: F811
    # "분량 부담 없이"의 "없이"는 시간 제한 해제가 아니다. 모델이 시간을 빠뜨려도 시간 제한은 돌아와 안내가 이어진다
    output = model_output(intent="refine", filters={"genres_any": ["코미디"]})
    payload = tv_time_payload("분량 부담 없이 볼 만한 코미디로 추천해 줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_released_episode_is_removed_even_if_the_model_kept_it(real):  # noqa: F811
    output = model_output(intent="refine", scope_note="episode", filters={"media": "series"})
    query = "회차 조건은 빼고 시리즈 단위로 추천해 줘"
    _, response = run_real(real, output, follow_up(EPISODE, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 회차가 풀렸고 남은 미지원 조건이 없다


def test_released_episode_is_removed_from_the_remembered_search_sentence(real):  # noqa: F811
    # 되묻기로 답해 이전 의미 검색 문장을 이어받아도 해제한 "3화"가 되살아나지 않는다. 제목 제외가 남아 안내가 나온다
    previous = interpretation(
        filters={"scopeNote": "episode", "excludeTitles": ["나"]}, semanticQuery="잔잔한 드라마 3화를 추천"
    )
    payload = body(
        query="회차 조건은 빼고 시리즈 단위로 추천해 줘",
        previousInterpretation=previous,
        previousConditionNoticeCode=EPISODE,
    )
    _, response = run_real(real, clarify_output(), payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert "scopeNote" not in data["interpretation"]["filters"]
    assert "3화" not in data["interpretation"]["semanticQuery"]
    assert "잔잔한 드라마" in data["interpretation"]["semanticQuery"]


def test_strip_episode_removes_the_expression_and_its_particle():
    from app.interpret import strip_episode

    assert strip_episode("잔잔한 드라마 3화를 추천") == "잔잔한 드라마 추천"
    assert strip_episode("제3회 에피소드 2 회차 이야기") == "이야기"


def test_that_condition_keeps_the_new_time_the_user_just_said(real):  # noqa: F811
    # 시간 안내 뒤 "그 조건은 빼고 70분 이하로": 이전 40분만 풀고 이번에 새로 말한 70분은 남아 다시 판정된다
    output = model_output(intent="refine", filters={"media": "tv", "runtime_max": 70})
    payload = tv_time_payload("그 조건은 빼고 70분 이하로 다시 추천해 줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME  # TV에는 시간 조건을 쓸 수 없으니 새 값도 다시 안내한다
    assert data["interpretation"]["filters"]["runtimeMax"] == 70


# 3차 점검 반영: 계약 5.1절의 해제 예시, 지시어·부정·"없이"는 같은 해제 동사에 묶어 판정한다 ------------------------


@pytest.mark.parametrize(
    ("query", "kinds", "people"),
    [
        ("제목으로 제외하는 조건은 빼줘", {EXCLUDE}, False),  # 계약 5.1절 158행의 예시
        ("특정 회차에 대한 조건은 없애 줘", {EPISODE}, False),
        ("시간 제한은 빼지 말고 제목 제외만 빼줘", {EXCLUDE}, False),  # 부정은 그 동사에만 걸린다
        ("제목 제외 없이 추천해 줘", {EXCLUDE}, False),
        ("제목 없이 줄거리만 보고 추천해 줘", set(), False),  # "제목 없이"는 조건을 푼다는 말이 아니다
        ("시간 제한은 빼지 말고 그대로 추천해 줘", set(), False),
    ],
)
def test_release_examples_and_negation_are_tied_to_their_own_verb(query, kinds, people):
    from app.interpret import named_targets

    assert named_targets(query) == (kinds, people)


@pytest.mark.parametrize(
    ("query", "mode"),
    [
        ("그 조건은 빼줘", "type"),
        ("그건 해제해 줘", "type"),
        ("그 조건은 유지하고 무서운 장면은 빼줘", "hold"),  # 지시어는 해제 동사가 받을 때만 대상이다
        ("그 조건은 빼지 말고 다른 3편 추천해 줘", "hold"),
    ],
)
def test_demonstrative_release_needs_the_verb_to_take_it(query, mode):
    from app.interpret import follow_up_mode

    req = request(query=query, previousInterpretation=both_conditions(), previousConditionNoticeCode=EXCLUDE)
    assert follow_up_mode(req) == mode


def test_contract_example_releases_the_title_exclusion_even_if_the_model_kept_it(real):  # noqa: F811
    # 5.1절 158행 "제목으로 제외하는 조건은 빼줘". 모델이 제외를 남겼어도 코드가 풀고 시간 제한은 돌아온다
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv", "runtime_max": 40})
    data = outcome(real, "제목으로 제외하는 조건은 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_negated_keep_does_not_block_the_other_release(real):  # noqa: F811
    data = outcome(real, "시간 제한은 빼지 말고 제목 제외만 빼줘").json()
    assert data["messageCode"] == TV_RUNTIME
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_title_word_with_without_does_not_release_the_title_exclusion(real):  # noqa: F811
    data = outcome(real, "제목 없이 줄거리만 보고 추천해 줘").json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


def test_that_condition_kept_sentence_does_not_release_the_announced_type(real):  # noqa: F811
    data = outcome(real, "그 조건은 유지하고 무서운 장면은 빼줘").json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


# 3차 점검 반영 2: 부정 동사 집합, 일반 "제목", 지시어와 직접 대상의 합 ----------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "그 조건은 없애지 말고 그대로 추천해 줘",
        "제목 제외 조건을 없애지 말고 그대로 추천해 줘",
        "제목 제외 조건은 무시하지 말고 그대로 추천해 줘",
    ],
)
def test_negated_release_verbs_keep_the_conditions(real, query):  # noqa: F811
    # 해제 동사에 쓰는 낱말("없애", "무시")은 부정("~지 말고")에도 같게 쓰인다. 풀지 말라는 말은 조건을 지키지 않는다
    data = outcome(real, query).json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_episode_negated_release_keeps_the_episode(real):  # noqa: F811
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(
        real, output, follow_up(EPISODE, query="특정 회차에 대한 조건은 없애지 말아 줘"), condition_notice_enabled=True
    )
    assert response.json()["messageCode"] == EPISODE


@pytest.mark.parametrize("query", ["제목은 빼고 줄거리만 보고 추천해 줘", "제목 없이 줄거리만 보고 추천해 줘"])
def test_plain_word_title_is_not_the_exclusion_condition(real, query):  # noqa: F811
    data = outcome(real, query).json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["나"]


def test_demonstrative_with_a_particle_releases_only_the_announced_type(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv"})
    data = outcome(real, "그 조건만 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME  # 직전 안내(제목 제외)만 풀린다
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_demonstrative_and_named_target_in_one_sentence_release_both(real):  # noqa: F811
    # 지시어가 가리킨 제목 제외와 직접 말한 시간 제한이 모두 풀려 남은 미지원 조건이 없다: 검색 단계로 간다
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv", "runtime_max": 40})
    assert outcome(real, "그 조건은 빼고 시간 제한도 빼줘", output).status_code == 503


@pytest.mark.parametrize(
    ("query", "kinds"),
    [
        ("제목은 빼고 줄거리만 보고 추천해 줘", set()),
        ("제목 조건은 빼줘", {EXCLUDE}),
        ("그 조건은 빼고 시간 제한도 빼줘", {EXCLUDE, TV_RUNTIME}),
        ("그 조건만 빼줘", {EXCLUDE}),
    ],
)
def test_released_types_combines_the_demonstrative_and_named_targets(query, kinds):
    from app.interpret import released_types

    req = request(query=query, previousInterpretation=both_conditions(), previousConditionNoticeCode=EXCLUDE)
    assert released_types(req) == kinds


# 보안 검토 반영: 해제 판정 정규식의 되돌아가기 폭발 방지 -----------------------------------------------------------


def test_release_target_regex_stays_fast_on_adversarial_input():
    # 대상 낱말과 채우는 낱말이 겹치는 입력(요청의 query는 2000자까지)에서도 시간이 입력 길이에 비례해야 한다.
    # 별도 프로세스에서 시간 제한을 두어, 되돌아가기가 되살아나면 시험이 걸려 있지 않고 실패한다.
    import subprocess
    import sys

    code = """
from app.interpret import RELEASE_TARGET, DEMONSTRATIVE_TARGET
inputs = [
    "제외" * 100 + "x",
    "제외 작품 영화 드라마 " * 40 + "x",
    "비슷한 작품을 같은 영화 " * 40 + "x",
    "그 조건은 " * 200,
]
for query in inputs:
    for pattern in (RELEASE_TARGET, DEMONSTRATIVE_TARGET):
        list(pattern.finditer(query))
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_long_sentences_are_not_read_as_release_and_keep_everything():
    from app.interpret import RELEASE_QUERY_MAX, named_targets

    short = "제목 제외는 빼줘"
    assert named_targets(short) == ({EXCLUDE}, False)
    assert named_targets(short + " " + "가" * RELEASE_QUERY_MAX) == (set(), False)  # 너무 긴 문장은 해제로 읽지 않는다


def test_sentence_without_a_release_verb_is_not_parsed():
    from app.interpret import named_targets

    assert named_targets("제외" * 150 + "x") == (set(), False)


def test_long_sentence_with_a_demonstrative_release_also_keeps_everything():
    from app.interpret import RELEASE_QUERY_MAX, follow_up_mode

    both = both_conditions()
    short = request(query="그 조건은 빼줘", previousInterpretation=both, previousConditionNoticeCode=EXCLUDE)
    long_ = request(
        query="그 조건은 빼줘 " + "가" * RELEASE_QUERY_MAX,
        previousInterpretation=both,
        previousConditionNoticeCode=EXCLUDE,
    )
    assert follow_up_mode(short) == "type"
    assert follow_up_mode(long_) == "hold"  # 너무 긴 문장은 해제로 읽지 않는다


# 새 문장 실제 확인에서 나온 오해: 기준 작품을 풀겠다는 말을 모델이 그 작품의 제외로 읽었다 ---------------


def inception_follow_up(query):
    previous = interpretation(filters={"referenceTitles": ["인셉션"]})
    return body(query=query, previousInterpretation=previous, previousConditionNoticeCode=REFERENCE)


def reference_misread_output(**changes):
    # 실제 모델이 낸 출력과 같은 모양: 기준 작품 "인셉션"을 풀라는 말을 제외 제목으로 바꿔 냈다
    return model_output(intent="refine", exclude_titles=["인셉션"], filters={"genres_any": ["드라마"]}, **changes)


@pytest.mark.parametrize("query", ["기준 작품은 빼 줘", "비슷한 작품을 찾는 조건은 빼고 잔잔한 드라마로 추천해 줘"])
def test_released_reference_is_not_turned_into_an_exclusion(real, query):  # noqa: F811
    # 모델이 풀린 기준 작품을 새 제외 제목으로 바꿔도, 사용자가 그 제목을 쓰지 않았으면 제외로 보지 않는다
    _, response = run_real(real, reference_misread_output(), inception_follow_up(query), condition_notice_enabled=True)
    assert response.status_code == 503  # 미지원 조건이 남지 않아 검색 단계로 간다


def test_reference_title_named_by_the_user_stays_an_exclusion(real):  # noqa: F811
    # 사용자가 "인셉션"을 직접 말했으니 진짜 제외다
    query = "기준 작품은 빼고 인셉션은 제외해 줘"
    _, response = run_real(real, reference_misread_output(), inception_follow_up(query), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["인셉션"]


def test_explicit_exclusion_word_keeps_every_exclusion_the_model_gave(real):  # noqa: F811
    # "제외해 줘"가 있으면 모델이 낸 제외가 진짜 요청일 수 있어 하나도 버리지 않는다(조건을 조용히 잃지 않는다)
    output = model_output(intent="refine", exclude_titles=["인셉션", "기생충"])
    _, response = run_real(
        real, output, inception_follow_up("기준 작품은 빼고 기생충은 제외해 줘"), condition_notice_enabled=True
    )
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["인셉션", "기생충"]


@pytest.mark.parametrize(
    "query",
    ["기준 작품은 빼고 처음에 말한 그 영화는 후보에서 제외해 줘", "기준 작품은 빼고 인셉션 말고 다른 거 추천해 줘"],
)
def test_exclusion_wording_without_the_title_is_not_discarded(real, query):  # noqa: F811
    # 제목이 문장에 없어도(지시어, 표기 차이) 제외를 말하는 낱말이 있으면 새 제외를 버려 검색으로 보내지 않는다
    _, response = run_real(real, reference_misread_output(), inception_follow_up(query), condition_notice_enabled=True)
    assert response.json()["messageCode"] == EXCLUDE


def test_title_mentioned_with_a_release_verb_only_is_still_the_misread(real):  # noqa: F811
    _, response = run_real(
        real,
        reference_misread_output(),
        inception_follow_up("인셉션 같은 작품을 찾는 조건은 빼줘"),
        condition_notice_enabled=True,
    )
    assert response.status_code == 503  # 제외를 말하는 낱말이 없다: 모델이 만든 제외는 오해로 본다


def test_reference_exclusion_without_a_release_stays(real):  # noqa: F811
    # 기준 작품을 풀겠다는 말이 아니면(예: "인셉션은 빼고") 모델이 낸 제외 제목을 건드리지 않는다
    output = model_output(intent="refine", reference_titles=["인셉션"], exclude_titles=["인셉션"])
    _, response = run_real(real, output, inception_follow_up("인셉션은 빼고 추천해 줘"), condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == ["인셉션"]


# 최종 점검 반영: 부정, 대체 의미 검색 문장 ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query", ["시간 제한은 필요 없지 않아요. 그대로 추천해 줘", "시간 제한은 상관없지 않아. 그대로"]
)
def test_negated_need_and_care_phrases_keep_the_conditions(real, query):  # noqa: F811
    from app.interpret import named_targets

    assert named_targets(query) == (set(), False)
    output = model_output(intent="refine", exclude_titles=["나"], filters={"media": "tv", "runtime_max": 40})
    data = outcome(real, query, output).json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["runtimeMax"] == 40  # 모델이 보존한 조건을 코드가 지우지 않는다


def test_blank_search_sentence_fallback_does_not_bring_back_the_released_episode(real):  # noqa: F811
    previous = interpretation(
        filters={"scopeNote": "episode", "excludeTitles": ["나"], "media": "tv", "runtimeMax": 40},
        semanticQuery="3화",
    )
    payload = body(
        query="회차 조건이랑 제목 제외 둘 다 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EPISODE
    )
    output = model_output(intent="refine", semantic_query="")  # 모델이 빈 문장을 냈다
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert "3화" not in data["interpretation"]["semanticQuery"]


# 박준우 님 재리뷰(2026-11-23): 활성화 전 확인 3가지. 모델이 값을 빠뜨린 출력을 주입해 확인한다 -----------------


def drop_everything_but(**changes):
    """모델이 이전 조건을 하나도 이어받지 않고 이번 문장의 것만 낸 출력."""
    return model_output(intent="refine", **changes)


@pytest.mark.parametrize(
    ("query", "model_people"),
    [
        ("다른 3편 추천해 줘", ["배우 가"]),  # 두 명 중 한 명을 빠뜨림
        ("다른 3편 추천해 줘", []),  # 인물 전체를 빠뜨림
        ("조금 더 잔잔한 걸로 다시 추천해 줘", ["배우 나"]),  # 다른 한 명을 빠뜨림
    ],
)
def test_people_the_model_dropped_come_back_unless_the_sentence_releases_them(real, query, model_people):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "people": ["배우 가", "배우 나"]})
    payload = body(query=query, previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = drop_everything_but(exclude_titles=["나"], people=model_people)
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert sorted(data["interpretation"]["filters"]["people"]) == ["배우 가", "배우 나"]


def test_person_named_in_the_sentence_with_release_is_released(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "people": ["배우 가", "배우 나"]})
    payload = body(
        query="배우 가는 빼고 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE
    )
    _, response = run_real(
        real, drop_everything_but(exclude_titles=["나"], people=["배우 나"]), payload, condition_notice_enabled=True
    )
    data = response.json()
    assert data["messageCode"] == EXCLUDE and data["interpretation"]["filters"]["people"] == ["배우 나"]


@pytest.mark.parametrize("key", ["genres_any", "genres_all", "genres_none"])
def test_genres_the_model_dropped_come_back(real, key):  # noqa: F811
    camel = {"genres_any": "genresAny", "genres_all": "genresAll", "genres_none": "genresNone"}[key]
    previous = interpretation(filters={"excludeTitles": ["나"], camel: [18, 35]})  # 드라마·코미디
    payload = body(query="다른 3편 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = drop_everything_but(exclude_titles=["나"], filters={key: ["드라마"]})  # 코미디를 빠뜨림
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert {18, 35} <= set(data["interpretation"]["filters"][camel])  # 모델이 낸 드라마와 빠뜨린 코미디 모두


def test_genre_named_in_the_sentence_is_not_brought_back(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "genresAny": [18, 35]})
    payload = body(
        query="코미디는 빼고 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE
    )
    output = drop_everything_but(exclude_titles=["나"], filters={"genres_any": ["드라마"]})
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    genres = response.json()["interpretation"]["filters"]["genresAny"]
    assert 18 in genres and 35 not in genres  # 코미디는 문장이 풀었다


def test_whole_genre_release_follows_the_model(real):  # noqa: F811
    previous = interpretation(filters={"excludeTitles": ["나"], "genresAny": [18, 35]})
    payload = body(
        query="장르 조건은 다 빼고 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE
    )
    _, response = run_real(real, drop_everything_but(exclude_titles=["나"]), payload, condition_notice_enabled=True)
    assert "genresAny" not in response.json()["interpretation"]["filters"]


def test_tv_time_change_keeps_tv_even_if_the_model_drops_the_media(real):  # noqa: F811
    payload = follow_up(TV_RUNTIME, query="시간은 60분 이하로 바꿔서 다시 추천해 줘")
    output = drop_everything_but(filters={"runtime_max": 60})  # 매체를 빠뜨림
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["media"] == "tv" and data["interpretation"]["filters"]["runtimeMax"] == 60


@pytest.mark.parametrize("query", ["한 시간 반 이내로만 보여줘", "시간은 90분 이하로 바꿔서 다시 추천해 줘"])
def test_tv_time_change_keeps_tv_when_the_model_switches_to_movie_on_its_own(real, query):  # noqa: F811
    # 실제 Gemini에서 나온 경우: 시간만 바꿨는데 모델이 매체를 movie로 바꿔 냈다. 영화를 말하지 않았으니 TV를 유지한다
    output = drop_everything_but(filters={"media": "movie", "runtime_max": 90})
    _, response = run_real(real, output, follow_up(TV_RUNTIME, query=query), condition_notice_enabled=True)
    data = response.json()
    assert data["messageCode"] == TV_RUNTIME
    assert data["interpretation"]["filters"]["media"] == "tv" and data["interpretation"]["filters"]["runtimeMax"] == 90


@pytest.mark.parametrize("query", ["영화로 바꿔서 90분 이하로 추천해 줘", "극장에서 볼 만한 걸로 90분 이하로 골라줘"])
def test_saying_movie_switches_the_media_and_the_time_applies_to_movies(real, query):  # noqa: F811
    output = drop_everything_but(filters={"media": "movie", "runtime_max": 90})
    _, response = run_real(real, output, follow_up(TV_RUNTIME, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 영화로 바꿨으니 시간 조건은 영화에 적용되고 검색 단계로 간다


@pytest.mark.parametrize("model_keeps_scope", [True, False])
@pytest.mark.parametrize(
    "query", ["이전 회차는 빼고 이번엔 5화로 추천해 줘", "회차 조건은 빼고 에피소드 2로 추천해 줘"]
)
def test_new_episode_after_releasing_the_old_one_still_ends_in_a_notice(real, query, model_keeps_scope):  # noqa: F811
    output = model_output(
        intent="refine", filters={"media": "series"}, **({"scope_note": "episode"} if model_keeps_scope else {})
    )
    _, response = run_real(real, output, follow_up(EPISODE, query=query), condition_notice_enabled=True)
    data = response.json()
    assert response.status_code == 200 and data["messageCode"] == EPISODE
    assert data["interpretation"]["filters"]["scopeNote"] == "episode"


@pytest.mark.parametrize(
    "query", ["회차 조건은 빼고 시리즈 단위로 추천해 줘", "이전 회차는 빼고 다른 시리즈로 추천해 줘"]
)
def test_releasing_the_episode_without_a_new_one_goes_on_to_search_stage(real, query):  # noqa: F811
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(real, output, follow_up(EPISODE, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 새 회차가 없어 미지원 조건이 남지 않고 검색 단계로 간다


def test_existing_requests_still_work_with_notice_off_and_no_new_fields(real):  # noqa: F811
    # 안내 생성과 이어받기 필드가 없는 요청(구 chat)은 기능을 끈 상태에서 기존처럼 처리한다
    _, response = run_real(real, model_output(intent="recommend"), body(query="잔잔한 영화 추천해 줘"))
    assert response.status_code == 503  # 검색은 아직 연결되지 않았다. 안내 응답으로 바뀌지 않는다


# Codex 점검(2026-11-23) 반례: 해제는 해제 동사가 받는 이름만, 새 회차·영화 전환은 부정과 횟수를 구분 -----------


def mixed_previous(**extra):
    return interpretation(
        filters={"excludeTitles": ["나"], "media": "tv", "runtimeMax": 40, "genresAny": [18, 35], **extra}
    )


def run_mixed(real, query, output, **extra):  # noqa: F811
    payload = body(query=query, previousInterpretation=mixed_previous(**extra), previousConditionNoticeCode=EXCLUDE)
    return run_real(real, output, payload, condition_notice_enabled=True)[1]


def test_keeping_the_genres_while_releasing_the_title_exclusion_keeps_the_dropped_genre(real):  # noqa: F811
    # "장르"와 해제어가 한 문장에 있어도 장르를 푼다는 말이 아니다. 모델이 코미디를 빠뜨려도 돌아온다
    output = drop_everything_but(filters={"genres_any": ["드라마"], "media": "tv", "runtime_max": 40})
    data = run_mixed(real, "장르는 그대로 두고 제목 제외만 빼줘", output).json()
    assert data["messageCode"] == TV_RUNTIME and "excludeTitles" not in data["interpretation"]["filters"]
    assert {18, 35} <= set(data["interpretation"]["filters"]["genresAny"])


def test_a_person_named_but_kept_comes_back_when_the_model_drops_everyone(real):  # noqa: F811
    output = drop_everything_but(filters={"media": "tv", "runtime_max": 40})
    data = run_mixed(real, "배우 가는 계속 넣고 제목 제외만 빼줘", output, people=["배우 가", "배우 나"]).json()
    assert data["messageCode"] == TV_RUNTIME
    assert sorted(data["interpretation"]["filters"]["people"]) == ["배우 가", "배우 나"]


def test_a_named_release_removes_the_value_even_if_the_model_kept_it(real):  # noqa: F811
    output = drop_everything_but(
        exclude_titles=["나"], people=["배우 가", "배우 나"], filters={"genres_any": ["드라마", "코미디"]}
    )
    data = run_mixed(real, "배우 가는 빼고 코미디는 빼고 추천해 줘", output, people=["배우 가", "배우 나"]).json()
    assert data["interpretation"]["filters"]["people"] == ["배우 나"]
    genres = data["interpretation"]["filters"]["genresAny"]
    assert 18 in genres and 35 not in genres


@pytest.mark.parametrize(
    "query",
    ["이전 회차는 빼고 5회 이상 본 작품은 제외해 줘", "이전 회차는 빼고, 이번엔 5화 말고 시즌 전체로 추천해 줘"],
)
def test_counts_and_negated_episodes_are_not_a_new_episode(real, query):  # noqa: F811
    output = model_output(intent="refine", filters={"media": "series"})
    _, response = run_real(real, output, follow_up(EPISODE, query=query), condition_notice_enabled=True)
    assert response.status_code == 503  # 새 회차 지정이 아니므로 회차만 풀리고 검색 단계로 간다


@pytest.mark.parametrize(
    "query", ["이전 회차는 빼고 이번엔 최신화로 골라줘", "이전 회차는 빼고 이번엔 마지막 화로 골라줘"]
)
def test_latest_episode_after_releasing_the_old_one_is_a_new_episode(real, query):  # noqa: F811
    output = model_output(intent="refine", scope_note="episode", filters={"media": "series"})
    _, response = run_real(real, output, follow_up(EPISODE, query=query), condition_notice_enabled=True)
    assert response.json()["messageCode"] == EPISODE


def test_a_new_episode_stays_in_the_saved_semantic_query(real):  # noqa: F811
    output = model_output(
        intent="refine", scope_note="episode", semantic_query="5화 분위기 좋은 드라마", filters={"media": "series"}
    )
    payload = follow_up(EPISODE, query="이전 회차는 빼고 이번엔 5화로 추천해 줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert "5화" in response.json()["interpretation"]["semanticQuery"]


def test_replacing_tv_with_cinema_is_a_switch_to_movie(real):  # noqa: F811
    output = drop_everything_but(filters={"media": "movie", "runtime_max": 90})
    payload = follow_up(TV_RUNTIME, query="TV 말고 시네마 작품으로 바꿔서 90분 이하로 골라줘")
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 영화로 바꿨으니 시간 조건은 영화에 적용되고 검색 단계로 간다


def test_excluding_movies_keeps_tv_even_if_the_model_says_movie(real):  # noqa: F811
    output = drop_everything_but(filters={"media": "movie", "runtime_max": 60})
    payload = follow_up(TV_RUNTIME, query="영화는 빼고 TV에서 60분 이하로 추천해 줘")
    data = run_real(real, output, payload, condition_notice_enabled=True)[1].json()
    assert data["messageCode"] == TV_RUNTIME and data["interpretation"]["filters"]["media"] == "tv"


def test_unsupported_genre_names_do_not_count_toward_the_list_limit(real):  # noqa: F811
    # 허용값 밖 장르명 100개와 유효한 장르 하나: 사용자 조건이 잘리는 일이 아니라서 오류가 아니다
    output = model_output(intent="recommend", filters={"genres_any": ["코미디", *[f"없는장르{n}" for n in range(100)]]})
    _, response = run_real(real, output, body(query="코미디 추천해 줘"), condition_notice_enabled=True)
    assert response.status_code == 503  # 검색 단계(아직 미연결)까지 간다


@pytest.mark.parametrize(
    ("query", "name", "released"),
    [
        ("코미디는 빼고 추천해 줘", "코미디", True),
        ("코미디는 이제 빼고 추천해 줘", "코미디", True),
        ("배우 가는 빼줘", "배우 가", True),
        ("장르 조건은 전부 빼고 다시 추천해 줘", "장르", True),
        ("장르는 그대로 두고 제목 제외만 빼줘", "장르", False),
        ("배우 가는 계속 넣고 제목 제외만 빼줘", "배우 가", False),
        ("코미디는 빼지 말고 추천해 줘", "코미디", False),
        ("코미디로 다시 추천해 줘", "코미디", False),
    ],
)
def test_a_value_is_released_only_when_the_release_verb_takes_it(query, name, released):
    from app.interpret import name_released

    assert name_released(query, name) is released


def test_releasing_a_longer_name_does_not_release_the_shorter_name_inside_it(real):  # noqa: F811
    # 이전 인물 "윤가람"과 "가람": "윤가람은 빼고"는 윤가람만 푼다. 모델이 둘 다 남기거나 둘 다 빠뜨려도 가람은 남는다
    for model_people in (["윤가람", "가람"], []):
        output = drop_everything_but(
            exclude_titles=["나"], people=model_people, filters={"media": "tv", "runtime_max": 40}
        )
        data = run_mixed(real, "윤가람은 빼고 추천해 줘", output, people=["윤가람", "가람"]).json()
        assert data["interpretation"]["filters"]["people"] == ["가람"]


@pytest.mark.parametrize(
    ("query", "name", "released"),
    [
        ("윤가람은 빼고 추천해 줘", "가람", False),
        ("윤가람은 빼고 추천해 줘", "윤가람", True),
        ("가람은 빼고 추천해 줘", "가람", True),
    ],
)
def test_a_name_inside_a_longer_name_is_not_a_release(query, name, released):
    from app.interpret import name_released

    assert name_released(query, name) is released


@pytest.mark.parametrize(
    ("query", "name", "released"),
    [
        ("윤서은은 빼고 추천해 줘", "윤서", False),  # "은"은 이름 끝이다. 윤서에 조사 "은"과 또 "은"이 붙은 말이 아니다
        ("윤서은은 빼고 추천해 줘", "윤서은", True),
        ("윤서는 빼고 추천해 줘", "윤서", True),
        ("배우윤가람은 빼고 추천해 줘", "윤가람", True),  # 띄어 쓰지 않은 직함
        ("배우 가는 조건은 빼고 추천해 줘", "배우 가", True),
    ],
)
def test_a_name_ending_in_a_particle_letter_is_read_as_the_longer_name(query, name, released):
    from app.interpret import name_released

    assert name_released(query, name) is released


def test_releasing_a_name_that_ends_like_a_particle_keeps_the_shorter_one(real):  # noqa: F811
    output = drop_everything_but(
        exclude_titles=["나"], people=["윤서", "윤서은"], filters={"media": "tv", "runtime_max": 40}
    )
    data = run_mixed(real, "윤서은은 빼고 추천해 줘", output, people=["윤서", "윤서은"]).json()
    assert data["interpretation"]["filters"]["people"] == ["윤서"]


@pytest.mark.parametrize(
    ("query", "released"),
    [
        ("윤서은 빼고 추천해 줘", {"윤서은"}),  # 조사 없이 말해도 같은 자리에서 더 긴 이름 하나만 푼다
        ("윤서은은 빼고 추천해 줘", {"윤서은"}),
        ("윤서는 빼고 추천해 줘", {"윤서"}),
        ("윤서 빼고 추천해 줘", {"윤서"}),
    ],
)
def test_only_the_longest_name_at_the_same_spot_is_released(query, released):
    from app.interpret import released_names

    assert released_names(query, ["윤서", "윤서은"]) == released


def test_releasing_a_long_name_without_a_particle_keeps_the_shorter_one(real):  # noqa: F811
    for model_people in (["윤서", "윤서은"], []):
        output = drop_everything_but(
            exclude_titles=["나"], people=model_people, filters={"media": "tv", "runtime_max": 40}
        )
        data = run_mixed(real, "윤서은 빼고 추천해 줘", output, people=["윤서", "윤서은"]).json()
        assert data["interpretation"]["filters"]["people"] == ["윤서"]


@pytest.mark.parametrize("query", ["코미디만은 빼고 추천해 줘", "코미디만 빼고 추천해 줘"])
def test_a_genre_released_with_a_compound_particle_is_released(real, query):  # noqa: F811
    output = drop_everything_but(
        exclude_titles=["나"], filters={"genres_any": ["드라마"], "media": "tv", "runtime_max": 40}
    )
    data = run_mixed(real, query, output).json()
    genres = data["interpretation"]["filters"]["genresAny"]
    assert 18 in genres and 35 not in genres


# 제목을 가리킨 해제는 그 제목만 푼다 (박준우 님 리뷰, PR #55) ------------------------------------------------

from app.interpret import strip_titles, title_release  # noqa: E402

DUNE, INTERSTELLAR = "듄", "인터스텔라"


@pytest.mark.parametrize(
    ("query", "named", "whole"),
    [
        ("듄만 제외하는 조건은 빼줘", {DUNE}, False),
        ("듄 제외는 빼줘", {DUNE}, False),
        ("듄을 제외하는 조건은 빼줘", {DUNE}, False),
        ("듄도 제외 조건은 빼줘", {DUNE}, False),
        ("듄만을 제외하는 조건은 빼줘", {DUNE}, False),  # 겹조사
        ("‘듄’을 제외하는 조건은 빼줘", {DUNE}, False),  # 따옴표
        ('"듄"만 제외하는 조건은 빼줘', {DUNE}, False),
        ("듄과 인터스텔라 제외는 빼줘", {DUNE, INTERSTELLAR}, False),
        ("듄, 인터스텔라 제외 조건은 둘 다 빼줘", {DUNE, INTERSTELLAR}, False),
        ("듄은 유지하고 인터스텔라 제외는 빼줘", set(), False),  # 같은 문장의 다른 말: 보존(#53에서 평가)
        ("제외 조건은 빼줘", set(), True),
        ("그럼 기존 제외 조건은 다 빼줘", set(), True),
        ("듄은 재밌었어. 제외 조건은 빼줘", set(), True),  # 앞 문장은 해제 대상이 아니다
        ("아바타만 제외하는 조건은 빼줘", set(), False),  # 저장되지 않은 제목: 대상 불명
        ("듄만 제외하는 조건은 빼지 말고 추천해 줘", set(), True),  # 부정된 해제: 이 종류를 받는 해제가 없다
        ("그 조건은 빼줘", set(), True),
        ("응 그 조건은 빼줘", set(), True),
        ("아바타, 제외 조건은 빼줘", set(), False),  # Codex 재점검: 쉼표 뒤를 새 절로 보지 않는다
        ("듄을 제외하는 그 조건은 빼줘", set(), False),  # 지시어 앞에 설명되지 않는 말
        ("아바타랑 듄 제외는 빼줘", set(), False),  # 저장되지 않은 제목이 섞였다
        ("시카고 제외 조건은 빼줘", set(), False),  # Codex 재점검: 제목 끝 "고"를 절 끝으로 보지 않는다
        ("듄은 유지하고 그 조건은 빼줘", set(), False),  # 유지하라는 말과 함께 온 지시어 해제
        ("그럼, 제외 조건은 빼줘", set(), True),  # 쉼표가 붙은 도입말
        ("그럼, 듄 제외 조건은 빼줘", {DUNE}, False),
    ],
)
def test_title_release_reads_named_whole_or_unclear_targets(query, named, whole):
    assert title_release(query, [DUNE, INTERSTELLAR], EXCLUDE) == (named, whole)


def test_title_release_compares_with_the_same_unicode_normalization():
    assert title_release("ＤＵＮＥ만 제외하는 조건은 빼줘", ["DUNE", INTERSTELLAR], EXCLUDE) == ({"DUNE"}, False)
    assert title_release("DUNE만 제외하는 조건은 빼줘", ["ＤＵＮＥ", INTERSTELLAR], EXCLUDE) == ({"ＤＵＮＥ"}, False)


@pytest.mark.parametrize("order", [["듄", "나의 듄", INTERSTELLAR], ["나의 듄", INTERSTELLAR, "듄"]])
def test_title_release_picks_the_longest_title_ending_at_the_same_place(order):
    assert title_release("나의 듄만 제외하는 조건은 빼줘", order, EXCLUDE) == ({"나의 듄"}, False)


@pytest.mark.parametrize(
    ("query", "named", "whole"),
    [
        ("‘듄만’을 제외하는 조건은 빼줘", {"듄만"}, False),
        ("‘듄’만 제외하는 조건은 빼줘", {"듄"}, False),
        ("듄만 제외하는 조건은 빼줘", set(), False),  # "듄"+"만"인지 "듄만"인지 모른다: 아무것도 풀지 않는다
    ],
)
def test_titles_starting_at_the_same_place_need_quotes_to_be_told_apart(query, named, whole):
    for order in (["듄", "듄만", INTERSTELLAR], ["듄만", INTERSTELLAR, "듄"]):
        assert title_release(query, order, EXCLUDE) == (named, whole)


def test_strip_titles_protects_by_position_even_for_digit_titles():
    assert (
        strip_titles("0번 버스를 제외한 우주 영화. 0 말고", ["0"], ["0번 버스"]) == "0번 버스를 제외한 우주 영화. 말고"
    )


def test_strip_titles_keeps_a_remaining_title_that_contains_the_released_one():
    semantic = "듄: 파트 2를 제외한 우주 영화. 듄 말고"
    assert strip_titles(semantic, ["듄"], ["듄: 파트 2"]) == "듄: 파트 2를 제외한 우주 영화. 말고"


def two_excluded(query):
    previous = interpretation(filters={"excludeTitles": [DUNE, INTERSTELLAR]})
    return body(query=query, previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)


@pytest.mark.parametrize("model_titles", [[INTERSTELLAR], [], [DUNE, INTERSTELLAR]])
def test_releasing_one_named_title_keeps_the_other_and_its_notice(real, model_titles):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=model_titles)
    _, response = run_real(real, output, two_excluded("듄만 제외하는 조건은 빼줘"), condition_notice_enabled=True)
    data = response.json()
    assert data["interpretation"]["filters"]["excludeTitles"] == [INTERSTELLAR]
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == EXCLUDE


def test_releasing_both_named_titles_goes_on_to_search_stage(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[INTERSTELLAR])
    _, response = run_real(real, output, two_excluded("듄과 인터스텔라 제외는 빼줘"), condition_notice_enabled=True)
    assert response.status_code == 503  # 남은 미지원 조건이 없어 검색 단계로 간다(이 시험 환경은 검색을 열지 않는다)


def test_title_kept_by_the_sentence_is_not_released(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[])
    for query in ("듄은 유지하고 인터스텔라 제외는 빼줘", "듄은 유지하고 그 조건은 빼줘", "시카고 제외 조건은 빼줘"):
        _, response = run_real(real, output, two_excluded(query), condition_notice_enabled=True)
        data = response.json()  # 대상이 불분명하면 아무것도 풀지 않고 안내를 다시 한다
        assert data["interpretation"]["filters"]["excludeTitles"] == [DUNE, INTERSTELLAR]
        assert data["messageCode"] == EXCLUDE


def test_release_without_a_title_still_releases_the_whole_kind(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[INTERSTELLAR])
    _, response = run_real(real, output, two_excluded("제외 조건은 빼줘"), condition_notice_enabled=True)
    assert response.status_code == 503  # 제목을 가리키지 않은 해제는 이전처럼 제외 조건 전체를 푼다


def test_named_release_keeps_a_new_title_too(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=["인셉션"])
    query = "듄 제외는 빼고 인셉션을 제외해 줘"
    _, response = run_real(real, output, two_excluded(query), condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == [INTERSTELLAR, "인셉션"]


def test_releasing_one_named_reference_title_keeps_the_other(real):  # noqa: F811
    previous = interpretation(filters={"referenceTitles": [DUNE, INTERSTELLAR]})
    payload = body(
        query="듄 기준 작품 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=REFERENCE
    )
    output = model_output(intent="refine", reference_titles=[])
    _, response = run_real(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    assert data["interpretation"]["filters"]["referenceTitles"] == [INTERSTELLAR] and data["messageCode"] == REFERENCE


def test_unclear_title_target_keeps_the_saved_titles_and_the_notice(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[INTERSTELLAR])
    query = "아바타만 제외하는 조건은 빼줘"
    _, response = run_real(real, output, two_excluded(query), condition_notice_enabled=True)
    data = response.json()
    assert data["interpretation"]["filters"]["excludeTitles"] == [DUNE, INTERSTELLAR] and data["messageCode"] == EXCLUDE


def test_quoted_title_release_keeps_the_other_title(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[INTERSTELLAR])
    _, response = run_real(real, output, two_excluded("‘듄’을 제외하는 조건은 빼줘"), condition_notice_enabled=True)
    assert response.json()["interpretation"]["filters"]["excludeTitles"] == [INTERSTELLAR]


def test_releasing_a_title_keeps_a_longer_remaining_title_in_the_search_sentence(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["듄", "듄: 파트 2"]}, semanticQuery="듄: 파트 2를 제외한 우주 영화"
    )
    payload = body(
        query="듄만 제외하는 조건은 빼줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE
    )
    for semantic in ("듄: 파트 2를 제외한 우주 영화", ""):  # 모델 문장과, 빈 문장일 때의 이전 문장 복구
        output = model_output(intent="refine", exclude_titles=["듄: 파트 2"], semantic_query=semantic)
        _, response = run_real(real, output, payload, condition_notice_enabled=True)
        data = response.json()
        assert data["interpretation"]["filters"]["excludeTitles"] == ["듄: 파트 2"]
        assert data["interpretation"]["semanticQuery"] == "듄: 파트 2를 제외한 우주 영화"


def test_title_before_a_demonstrative_release_keeps_the_saved_titles(real):  # noqa: F811
    output = model_output(intent="refine", exclude_titles=[INTERSTELLAR])
    for query in ("듄을 제외하는 그 조건은 빼줘", "아바타, 제외 조건은 빼줘"):
        _, response = run_real(real, output, two_excluded(query), condition_notice_enabled=True)
        data = response.json()
        assert data["interpretation"]["filters"]["excludeTitles"] == [DUNE, INTERSTELLAR]
        assert data["messageCode"] == EXCLUDE


# 기준 작품·제목 제외의 전환: 안내 코드 두 가지 (공통 스키마 5.1절, 이슈 #80) --------------------------
# ①은 지금 우선순위로 고른 코드, ②는 기준 작품·제목 제외를 건너뛰고 고른 코드다. 받는 쪽은 둘 다 받고,
# 내보내는 쪽은 그 요청에서 고른 쪽만 내보낸다. 이 단계에는 스위치가 없어 recommend가 고르는 쪽은 항상 ①이다.

REFERENCE_AND_TV = {"referenceTitles": ["가"], "media": "tv", "runtimeMax": 40}
EXCLUDE_AND_TV = {"excludeTitles": ["나"], "media": "tv", "runtimeMax": 40}
BOTH_TITLES = {"referenceTitles": ["가"], "excludeTitles": ["나"]}


@pytest.mark.parametrize(
    ("filters", "accepted"),
    [
        (REFERENCE_AND_TV, {REFERENCE, TV_RUNTIME}),
        (EXCLUDE_AND_TV, {EXCLUDE, TV_RUNTIME}),
        (BOTH_TITLES, {REFERENCE}),  # 제목 조건만 있으면 ②로는 안내가 없다
        ({**REFERENCE_AND_TV, "scopeNote": "episode"}, {EPISODE}),  # 특정 회차는 어느 쪽에서도 가장 앞이다
        ({"media": "tv", "runtimeMax": 40}, {TV_RUNTIME}),  # 제목 조건이 없으면 ①과 ②가 같다
        ({"media": "movie"}, set()),
    ],
)
def test_accepted_codes_are_the_two_priorities(filters, accepted):
    assert condition_notice.accepted_codes({"filters": filters}) == accepted


def test_skipping_titles_changes_only_the_two_title_codes():
    everything = {**BOTH_TITLES, "scopeNote": "episode", "media": "tv", "runtimeMax": 40}
    assert unsupported_codes({"filters": everything}, titles_supported=True) == [EPISODE, TV_RUNTIME]
    assert unsupported_codes({"filters": everything}) == CODES  # 기본값은 지금의 동작
    assert first_code({"filters": REFERENCE_AND_TV}, titles_supported=True) == TV_RUNTIME
    assert first_code({"filters": BOTH_TITLES}, titles_supported=True) is None


@pytest.mark.parametrize(
    ("filters", "code"),
    [
        (REFERENCE_AND_TV, REFERENCE),  # ① 끈 상태에서 저장된 안내
        (REFERENCE_AND_TV, TV_RUNTIME),  # ② 켠 상태에서 저장된 안내
        (EXCLUDE_AND_TV, EXCLUDE),
        (EXCLUDE_AND_TV, TV_RUNTIME),
    ],
)
def test_next_request_accepts_either_stored_code(filters, code):
    request = request_with(previousInterpretation=interpretation(filters=filters), previousConditionNoticeCode=code)
    assert request.previousConditionNoticeCode == code


@pytest.mark.parametrize(
    ("filters", "code"),
    [
        (REFERENCE_AND_TV, EXCLUDE),  # ①(기준 작품)도 ②(TV 시간)도 아니다
        (REFERENCE_AND_TV, EPISODE),
        (BOTH_TITLES, EXCLUDE),  # ①은 기준 작품이고 ②는 없다
        (BOTH_TITLES, TV_RUNTIME),
        ({**REFERENCE_AND_TV, "scopeNote": "episode"}, TV_RUNTIME),  # 특정 회차가 있으면 ②도 특정 회차다
        ({**REFERENCE_AND_TV, "scopeNote": "episode"}, REFERENCE),
    ],
)
def test_next_request_rejects_a_code_that_is_neither(filters, code):
    with pytest.raises(ValidationError):
        request_with(previousInterpretation=interpretation(filters=filters), previousConditionNoticeCode=code)


def test_http_accepts_the_second_code_and_rejects_neither(client):  # noqa: F811
    previous = interpretation(filters=REFERENCE_AND_TV)
    accepted = mock_post(client, body(previousInterpretation=previous, previousConditionNoticeCode=TV_RUNTIME))
    assert accepted.status_code == 200, accepted.text
    rejected = mock_post(client, body(previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE))
    assert rejected.status_code == 400 and rejected.json()["error"]["code"] == "COMMON_INVALID_INPUT"


@pytest.mark.parametrize("code", [REFERENCE, TV_RUNTIME])
def test_response_model_accepts_either_code(code):
    RagResponse.model_validate(notice_response(code, interpretation=interpretation(filters=REFERENCE_AND_TV)))


@pytest.mark.parametrize(("filters", "code"), [(REFERENCE_AND_TV, EXCLUDE), (BOTH_TITLES, EXCLUDE)])
def test_response_model_rejects_a_code_that_is_neither(filters, code):
    with pytest.raises(ValidationError):
        RagResponse.model_validate(notice_response(code, interpretation=interpretation(filters=filters)))


def send(code, filters, **options):
    """응답을 내보내기 직전의 검증(pipeline.checked). 통과하면 응답을, 막으면 SearchError를 낸다."""
    from datetime import UTC, datetime, timedelta

    from app.pipeline import checked

    response = notice_response(code, interpretation=interpretation(filters=filters))
    return checked(response, datetime.now(UTC) + timedelta(seconds=30), **options)


def test_send_check_passes_only_the_code_this_request_chose():
    from app.errors import SearchError

    # 두 조건을 검색 함수에 넘기지 않는 요청(지금의 모든 요청)이 고르는 쪽은 ①이다
    assert send(REFERENCE, REFERENCE_AND_TV)["messageCode"] == REFERENCE
    with pytest.raises(SearchError) as blocked:
        send(TV_RUNTIME, REFERENCE_AND_TV)  # 응답 모델은 받는 ②지만 이 요청이 고른 쪽이 아니다
    assert (blocked.value.status, blocked.value.code) == (503, "COMMON_SERVICE_UNAVAILABLE")
    # 두 조건을 넘기는 요청이 고르는 쪽은 ②다
    assert send(TV_RUNTIME, REFERENCE_AND_TV, titles_supported=True)["messageCode"] == TV_RUNTIME
    for code, filters in ((REFERENCE, REFERENCE_AND_TV), (REFERENCE, BOTH_TITLES)):
        with pytest.raises(SearchError):
            send(code, filters, titles_supported=True)  # 넘기는 요청은 제목 안내를 내보내지 않는다


@pytest.mark.parametrize("code", [EPISODE, TV_RUNTIME])
def test_send_check_is_the_same_when_no_title_condition_is_left(code):
    filters = previous_for(code)["filters"]
    assert send(code, filters)["messageCode"] == code
    assert send(code, filters, titles_supported=True)["messageCode"] == code


def stored_second_code(query):
    """켠 상태에서 저장된 안내(② TV 시간)가 다음 요청에 실려 온 경우. 지금 recommend는 두 조건을 넘기지 않는다."""
    return body(
        query=query,
        previousInterpretation=interpretation(filters=REFERENCE_AND_TV),
        previousConditionNoticeCode=TV_RUNTIME,
    )


def test_stored_second_code_is_judged_again_with_the_current_support(real):  # noqa: F811
    # 조건을 그대로 이어가면 지금 미지원인 기준 작품 안내(①)가 다시 나간다. 조건은 하나도 사라지지 않는다
    _, response = run_real(real, lost_everything_output(), stored_second_code("응"), condition_notice_enabled=True)
    data = response.json()
    RagResponse.model_validate(data)
    assert (response.status_code, data["responseType"], data["messageCode"]) == (200, "CONDITION_NOTICE", REFERENCE)
    assert data["interpretation"]["filters"] == REFERENCE_AND_TV


def test_that_condition_after_a_stored_second_code_releases_the_announced_type(real):  # noqa: F811
    # "그 조건"은 사용자가 안내받은 종류(저장된 코드: TV 시간)를 푼다. 기준 작품은 남아 그 안내가 나간다
    _, response = run_real(
        real, lost_everything_output(), stored_second_code("그 조건은 빼줘"), condition_notice_enabled=True
    )
    data = response.json()
    RagResponse.model_validate(data)
    assert data["messageCode"] == REFERENCE
    filters = data["interpretation"]["filters"]
    assert filters["referenceTitles"] == ["가"] and "runtimeMax" not in filters
