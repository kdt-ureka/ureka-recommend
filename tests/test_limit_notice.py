"""상한 초과·대상 불명 안내와 previousChangeNotApplied 시험 (이슈 #56, 공통 스키마 2절·5.1절).

Gemini와 content는 가짜 응답이다(유료 호출 없음). 해석 모델의 출력은 시험이 정한다. 여기서 확인하는 것은 "모델이
이렇게 답했을 때 서비스가 계약대로 처리하는가"이며, 실제 모델이 같은 문장을 이렇게 해석하는지는 따로 확인해야 한다.
검색 스위치는 꺼져 있어, 안내로 끝나지 않고 검색 단계로 가는 요청은 503으로 보인다.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

from app.errors import SearchError
from app.interpret import exceeds_limits, target_unspecified
from app.pipeline import checked_change_notice
from app.schemas import INTERPRETATION_MAX_BYTES, RagRequest, RagResponse
from tests.test_interpret import model_output, post, real  # noqa: F401  (real은 pytest fixture)
from tests.test_rag_api import body, client, interpretation  # noqa: F401
from tests.test_rag_api import post as mock_post

LIMIT = "CONDITION_LIMIT_EXCEEDED"
UNSPECIFIED = "CONDITION_TARGET_UNSPECIFIED"
EXCLUDE = "EXCLUDE_TITLE_UNSUPPORTED"


def titles(count, start=0):
    return [f"작품 {n:03d}" for n in range(start, start + count)]


def previous_with(**filters):
    return interpretation(filters=filters)


def flagged(query, previous=None, **changes):
    return body(
        query=query,
        previousInterpretation=previous if previous is not None else previous_with(excludeTitles=titles(99)),
        previousChangeNotApplied=True,
        **changes,
    )


def run(real, output, payload, **settings):  # noqa: F811
    fakes, http = real([output], **settings)
    return fakes, post(http, payload)


def assert_change_notice(fakes, response, payload, code):
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code
    assert data["notice"] is None and data["recommendations"] is None
    assert data["metadata"]["ignoredConditions"] == [] and set(data["metadata"]["execution"]) == {"interpret"}
    assert data["interpretation"] == payload["previousInterpretation"]  # 이번 변경을 적용하지 않는다
    assert len(fakes.gemini_calls) == 1  # 해석 한 번뿐이다. 임베딩·검색·선택·이유 생성을 부르지 않는다
    return data


# 요청 필드 검증 ------------------------------------------------------------------------------


def test_the_flag_is_accepted_with_a_valid_previous_recommendation(client):  # noqa: F811
    response = mock_post(client, flagged("응"))
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("value", [False, None, 1, 1.0, "true", "True", 0])
def test_the_flag_accepts_only_json_true(client, value):  # noqa: F811
    response = mock_post(client, flagged("응") | {"previousChangeNotApplied": value})
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


@pytest.mark.parametrize(
    "changes",
    [
        {
            "requestKind": "GENRE",
            "query": None,
            "conditions": {"genreIds": [f"00000000-0000-7000-8000-{n:012d}" for n in (111, 112, 115)]},
        },
        {"previousInterpretation": None},
        {"previousInterpretation": interpretation(intent="clarify")},
        {"previousConditionNoticeCode": EXCLUDE},
    ],
    ids=["genre", "no-previous", "previous-clarify", "with-notice-code"],
)
def test_the_flag_is_rejected_where_the_contract_does_not_allow_it(client, changes):  # noqa: F811
    payload = flagged("응") | changes
    assert mock_post(client, payload).status_code == 400


def test_requests_without_the_flag_are_unchanged(client):  # noqa: F811
    assert mock_post(client, body()).status_code == 200


# 상한 초과 ---------------------------------------------------------------------------------


def test_model_output_over_100_titles_is_a_limit_notice_when_the_switch_is_on(real):  # noqa: F811
    payload = body(query="더 빼줘", previousInterpretation=previous_with(excludeTitles=titles(99)))
    output = model_output(intent="refine", exclude_titles=titles(101))
    fakes, response = run(real, output, payload, condition_limit_notice_enabled=True)
    assert_change_notice(fakes, response, payload, LIMIT)


def test_without_the_switch_and_flag_the_first_over_limit_request_still_ends_with_502(real):  # noqa: F811
    payload = body(query="더 빼줘", previousInterpretation=previous_with(excludeTitles=titles(99)))
    output = model_output(intent="refine", exclude_titles=titles(101))
    _, response = run(real, output, payload)
    assert response.status_code == 502  # 롤백 1단계: 새 안내를 만들지 않고 값을 자르지도 않는다


def test_a_flagged_request_gets_the_limit_notice_even_with_the_switch_off(real):  # noqa: F811
    # 롤백 2단계: 이미 안내를 받은 대화는 계속 보호한다
    payload = flagged("이 두 편도 제외해 줘")
    output = model_output(intent="refine", exclude_titles=titles(2, start=500))
    fakes, response = run(real, output, payload)
    assert_change_notice(fakes, response, payload, LIMIT)  # 저장된 99편 + 새 2편 = 101편


BOTH = {"condition_limit_notice_enabled": True, "condition_notice_enabled": True}


@pytest.mark.parametrize(("saved", "code"), [(98, EXCLUDE), (99, LIMIT)])
def test_saved_titles_plus_new_ones_pass_at_100_and_become_a_notice_at_101(real, saved, code):  # noqa: F811
    # 100편은 상한 안이라 최종 조건에 남은 제목 제외로 안내하고, 101편은 상한 안내다. 둘 다 검색하지 않는다
    payload = flagged("이 두 편도 제외해 줘", previous_with(excludeTitles=titles(saved)))
    output = model_output(intent="refine", exclude_titles=titles(2, start=500))
    fakes, response = run(real, output, payload, **BOTH)
    assert response.status_code == 200 and response.json()["messageCode"] == code
    assert len(fakes.gemini_calls) == 1
    if code == LIMIT:
        assert_change_notice(fakes, response, payload, LIMIT)
    else:
        assert len(response.json()["interpretation"]["filters"]["excludeTitles"]) == 100


def test_the_limit_notice_comes_before_the_unsupported_condition_notices(real):  # noqa: F811
    payload = body(query="더 빼줘", previousInterpretation=previous_with(excludeTitles=titles(99)))
    output = model_output(intent="refine", exclude_titles=titles(101))
    fakes, response = run(real, output, payload, condition_limit_notice_enabled=True, condition_notice_enabled=True)
    assert_change_notice(fakes, response, payload, LIMIT)


@pytest.mark.parametrize("previous", [None, interpretation(intent="clarify")], ids=["no-previous", "previous-clarify"])
def test_without_a_valid_previous_recommendation_over_limit_still_ends_with_502(real, previous):  # noqa: F811
    payload = body(query="이 작품들 빼줘", previousInterpretation=previous)
    output = model_output(intent="recommend", exclude_titles=titles(101))
    _, response = run(real, output, payload, condition_limit_notice_enabled=True)
    assert response.status_code == 502


@pytest.mark.parametrize("intent", ["clarify", "out_of_scope", "title_search"])
def test_non_search_intents_keep_the_existing_502_for_over_limit_output(real, intent):  # noqa: F811
    payload = body(query="음", previousInterpretation=previous_with(excludeTitles=titles(10)))
    output = model_output(intent=intent, exclude_titles=titles(101))
    _, response = run(real, output, payload, condition_limit_notice_enabled=True)
    assert response.status_code == 502


def test_interpretation_size_over_the_limit_is_a_limit_notice(real):  # noqa: F811
    long_titles = [f"{n:02d}" + "가" * 198 for n in range(40)]
    payload = body(query="더 빼줘", previousInterpretation=previous_with(excludeTitles=long_titles))
    output = model_output(intent="refine", exclude_titles=[*long_titles, *[f"{n:02d}" + "나" * 198 for n in range(20)]])
    fakes, response = run(real, output, payload, condition_limit_notice_enabled=True)
    assert_change_notice(fakes, response, payload, LIMIT)


def sized(target):
    """compact UTF-8 JSON이 정확히 target 바이트인 해석."""
    base = interpretation(semanticQuery="")
    size = len(json.dumps(base, ensure_ascii=False, separators=(",", ":")).encode())
    return interpretation(semanticQuery="a" * (target - size))


@pytest.mark.parametrize(("size", "over"), [(INTERPRETATION_MAX_BYTES, False), (INTERPRETATION_MAX_BYTES + 1, True)])
def test_size_limit_boundary_is_32768_bytes(size, over):
    state = sized(size)
    assert len(json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()) == size
    assert exceeds_limits(state) is over


def size_of(state):
    return len(json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode())


@pytest.mark.parametrize(
    ("target", "code"), [(INTERPRETATION_MAX_BYTES, EXCLUDE), (INTERPRETATION_MAX_BYTES + 1, LIMIT)]
)
def test_final_interpretation_of_32768_bytes_passes_and_32769_becomes_a_notice(real, target, code):  # noqa: F811
    # 최종 해석 크기를 맞추려고 한 번 재고(제목 제외 안내의 해석 = 최종 해석) 마지막 제목의 길이를 조정한다
    previous = previous_with(excludeTitles=["작품 가"])
    long_titles = [f"{n:02d}" + "가" * 198 for n in range(50)]  # 제목 하나 약 600바이트

    def attempt(length):
        payload = body(query="이 작품들 제외해 줘", previousInterpretation=previous)
        output = model_output(intent="refine", exclude_titles=["작품 가", *long_titles, "z" * length])
        return payload, *run(real, output, payload, **BOTH)

    _, _, probe = attempt(100)
    measured = size_of(probe.json()["interpretation"])
    assert measured < target  # 조정할 여유가 있어야 한다
    payload, fakes, response = attempt(100 + target - measured)
    assert response.status_code == 200 and response.json()["messageCode"] == code
    assert len(fakes.gemini_calls) == 1
    if code == EXCLUDE:
        assert size_of(response.json()["interpretation"]) == target
    else:
        assert_change_notice(fakes, response, payload, LIMIT)


@pytest.mark.parametrize(("count", "over"), [(100, False), (101, True)])
def test_list_limit_boundary_is_100(count, over):
    assert exceeds_limits(interpretation(filters={"people": titles(count)})) is over


# 대상 불명 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["응", "네", "그 조건은 빼줘", "그 조건은 빼고 코미디로 추천해 줘", "조건 좀 빼줘"],
)
def test_short_agreement_or_unclear_release_is_a_target_notice(real, query):  # noqa: F811
    payload = flagged(query)
    output = model_output(intent="refine", exclude_titles=titles(99), filters={"genres_any": ["코미디"]})
    fakes, response = run(real, output, payload)
    data = assert_change_notice(fakes, response, payload, UNSPECIFIED)
    assert "genresAny" not in data["interpretation"]["filters"]  # 함께 온 새 조건도 적용하지 않는다


def test_the_target_notice_comes_first_even_when_the_model_asks_back(real):  # noqa: F811
    payload = flagged("응")
    output = model_output(intent="clarify", semantic_query="", clarify_question="어떤 작품을 원하세요?")
    fakes, response = run(real, output, payload)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


def test_the_target_notice_comes_before_the_limit_check(real):  # noqa: F811
    payload = flagged("그 조건은 빼고 이것들도 빼줘")
    output = model_output(intent="refine", exclude_titles=titles(150))
    fakes, response = run(real, output, payload)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


@pytest.mark.parametrize(
    "query",
    [
        "제목 제외는 빼줘",
        "코미디는 빼줘",
        "배우 가는 빼줘",
        "코미디로 추천해 줘",
        "빼지 말고 추천해 줘",
    ],
)
def test_named_releases_and_plain_additions_are_not_a_target_notice(query):
    previous = previous_with(excludeTitles=["작품 가"], people=["배우 가"], genresAny=[35])
    request = RagRequest.model_validate(flagged(query, previous))
    assert target_unspecified(request) is False


def test_restart_is_not_a_target_notice():
    assert target_unspecified(RagRequest.model_validate(flagged("처음부터 다시 추천해 줘"))) is False


def test_out_of_scope_keeps_the_existing_branch(real):  # noqa: F811
    payload = flagged("오늘 날씨 어때?")
    output = model_output(intent="out_of_scope", semantic_query="")
    _, response = run(real, output, payload)
    assert response.status_code == 200 and response.json()["responseType"] == "OUT_OF_SCOPE"


# 필드가 있는 요청의 조건 보존 -----------------------------------------------------------------------


def test_a_flagged_addition_keeps_every_previous_condition_the_model_dropped(real):  # noqa: F811
    previous = previous_with(excludeTitles=["작품 가"], media="movie", releaseYearMin=2010, countries=["KR"])
    payload = flagged("코미디로 추천해 줘", previous)
    output = model_output(intent="refine", filters={"genres_any": ["코미디"]})  # 모델이 이전 조건을 모두 빠뜨렸다
    _, response = run(real, output, payload, condition_notice_enabled=True)
    data = response.json()
    filters = data["interpretation"]["filters"]
    assert data["messageCode"] == EXCLUDE  # 제목 제외가 보존되어 그 안내가 나온다
    assert filters["excludeTitles"] == ["작품 가"] and filters["media"] == "movie"
    assert filters["releaseYearMin"] == 2010 and filters["countries"] == ["KR"] and 35 in filters["genresAny"]


def test_a_flagged_named_release_removes_only_that_condition(real):  # noqa: F811
    previous = previous_with(excludeTitles=["작품 가"], media="movie")
    payload = flagged("제목 제외는 빼줘", previous)
    output = model_output(intent="refine", exclude_titles=["작품 가"])  # 모델이 남겨도 푼다
    _, response = run(real, output, payload, condition_notice_enabled=True)
    assert response.status_code == 503  # 남은 미지원 조건이 없어 검색 단계로 간다(검색은 꺼져 있다)


# 응답 검증 ---------------------------------------------------------------------------------


def change_response(code, previous, **changes):
    return {
        "contractVersion": "recommend-rag-v1",
        "responseType": "CONDITION_NOTICE",
        "recommendations": None,
        "notice": None,
        "messageCode": code,
        "aiGenerated": False,
        "shortage": False,
        "suggestedGenres": [],
        "interpretation": previous,
        "metadata": {
            "resultCount": 0,
            "promptVersions": {"interpret": "interp-v3.2.1", "generate": None, "backfill": None},
            "modelVersion": "gemini-3.1-flash-lite",
            "mappingVersion": None,
            "policyVersion": None,
            "embeddingProfile": None,
            "mock": False,
            "execution": {"interpret": {"attempts": 1}},
            "ignoredConditions": [],
        },
        **changes,
    }


def deadline():
    return datetime.now(UTC) + timedelta(seconds=10)


def test_a_change_notice_that_differs_from_the_previous_interpretation_is_rejected():
    payload = flagged("응")
    request = RagRequest.model_validate(payload)
    changed = previous_with(excludeTitles=titles(98))
    with pytest.raises(SearchError) as error:
        checked_change_notice(change_response(UNSPECIFIED, changed), request, deadline())
    assert error.value.status == 503


def test_an_explicit_empty_array_and_a_missing_field_are_not_the_same():
    previous = interpretation(effectiveConditions={"genreIds": []})
    request = RagRequest.model_validate(flagged("응", previous))
    missing = interpretation()
    with pytest.raises(SearchError):
        checked_change_notice(change_response(UNSPECIFIED, missing), request, deadline())
    assert checked_change_notice(change_response(UNSPECIFIED, previous), request, deadline())


def test_a_target_notice_without_the_flag_is_rejected():
    payload = body(query="응", previousInterpretation=previous_with(excludeTitles=titles(3)))
    request = RagRequest.model_validate(payload)
    with pytest.raises(SearchError):
        checked_change_notice(change_response(UNSPECIFIED, payload["previousInterpretation"]), request, deadline())


@pytest.mark.parametrize(
    "changes",
    [
        {"notice": "안내"},
        {"aiGenerated": True},
        {"interpretation": interpretation(intent="clarify")},
    ],
)
def test_change_notice_shape_rules(changes):
    with pytest.raises(ValueError):
        RagResponse.model_validate(change_response(LIMIT, interpretation()) | changes)


@pytest.mark.parametrize(
    "metadata",
    [
        {"ignoredConditions": [{"field": "filters.runtimeMax", "reason": "TV_RUNTIME_UNAVAILABLE"}]},
        {"execution": {"interpret": {"attempts": 1}, "search": {"attempts": 1}}},
    ],
)
def test_change_notice_metadata_rules(metadata):
    response = change_response(LIMIT, interpretation())
    response["metadata"] = response["metadata"] | metadata
    with pytest.raises(ValueError):
        RagResponse.model_validate(response)


def test_exclude_more_with_the_release_verb_is_read_as_an_unclear_release(real):  # noqa: F811
    # 알려진 한계: "두 편 더 빼줘"의 "빼줘"는 제외를 더해 달라는 뜻일 수 있지만 해제어로 읽는다. 대상을 말하지 않은
    # 해제로 보아 아무것도 바꾸지 않고 대상 불명 안내를 한다(조건이 몰래 풀리거나 더해지지 않는 쪽). #53에서 평가한다
    payload = flagged("두 편 더 빼줘")
    output = model_output(intent="refine", exclude_titles=titles(2, start=500))
    fakes, response = run(real, output, payload)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


# Codex 1차 점검 반영(F-RLN001~005) ------------------------------------------------------------


def notice_filters(real, query, previous, output):  # noqa: F811
    """최종 해석을 보려고 제목 제외를 남겨 둔 채 미지원 조건 안내로 끝낸다(검색은 꺼져 있다)."""
    _, response = run(real, output, flagged(query, previous), **BOTH)
    assert response.status_code == 200 and response.json()["messageCode"] == EXCLUDE, response.text
    return response.json()["interpretation"]


def test_a_partial_list_from_the_model_keeps_the_other_values(real):  # noqa: F811
    previous = previous_with(excludeTitles=["작품 가"], countries=["KR", "US"], languages=["ko", "en"])
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"country": ["US"], "lang": ["en"]})
    filters = notice_filters(real, "코미디도 추천해 줘", previous, output)["filters"]
    assert filters["countries"] == ["KR", "US"] and filters["languages"] == ["ko", "en"]


def test_a_runtime_kept_only_in_effective_conditions_is_restored(real):  # noqa: F811
    previous = interpretation(
        filters={"excludeTitles": ["작품 가"]},
        effectiveConditions={"maxRuntimeMinutes": 80},
        conditionSources={"effectiveConditions.maxRuntimeMinutes": "SCREEN_SELECTION"},
    )
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"genres_any": ["코미디"]})
    state = notice_filters(real, "코미디도 추천해 줘", previous, output)
    assert state["filters"]["runtimeMax"] == 80 and state["effectiveConditions"]["maxRuntimeMinutes"] == 80


@pytest.mark.parametrize(
    ("query", "previous"),
    [
        ("시간 제한은 빼고 코미디로 추천해 줘", {"media": "movie", "runtimeMax": 90}),
        ("배우 조건은 빼고 코미디로 추천해 줘", {"people": ["배우 가"]}),
        ("장르 조건은 빼고 코미디로 추천해 줘", {"genresAny": [18, 35]}),
        ("연도 조건은 빼고 코미디로 추천해 줘", {"releaseYearMin": 2010}),
        ("국가 조건은 빼줘", {"countries": ["KR"]}),
        ("등급 제한은 빼고 코미디로 추천해 줘", {"ratingMax": "12"}),
    ],
    ids=["runtime", "people", "genre", "year", "country", "rating"],
)
def test_releasing_a_supported_condition_by_name_holds_the_change_as_unclear(real, query, previous):  # noqa: F811
    # 범위를 좁힌 결정(Codex 2차 점검 뒤 사용자 결정): 이 요청에서 지원 조건을 이름으로 푸는 말은 아직 대상으로
    # 인정하지 않는다. 변경 전체를 보류하고 대상 불명 안내를 한다(조건이 몰래 바뀌거나 잘못 지워지지 않는다).
    payload = flagged(query, previous_with(excludeTitles=["작품 가"], **previous))
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"genres_any": ["코미디"]})
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


@pytest.mark.parametrize(
    "query",
    ["아바타만 제외하는 조건은 빼고 코미디로 추천해 줘", "제목 제외는 빼지 말고, 그 조건은 빼고 코미디로 추천해 줘"],
)
def test_an_unclear_part_holds_the_whole_change(real, query):  # noqa: F811
    payload = flagged(query, previous_with(excludeTitles=["듄", "인터스텔라"]))
    output = model_output(intent="refine", exclude_titles=["듄", "인터스텔라"], filters={"genres_any": ["코미디"]})
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


def test_limits_are_measured_after_the_release(real):  # noqa: F811
    # 듄을 풀면 새 제목 100편이 남는다. 모델 목록(101편)이 아니라 최종 조건으로 재므로 상한 안내가 아니다
    new = titles(100, start=500)
    payload = flagged("듄만 제외하는 조건은 빼줘", previous_with(excludeTitles=["듄"]))
    output = model_output(intent="refine", exclude_titles=["듄", *new])
    _, response = run(real, output, payload, **BOTH)
    data = response.json()
    assert data["messageCode"] == EXCLUDE and data["interpretation"]["filters"]["excludeTitles"] == new


def test_limits_are_measured_after_normalising_and_deduplicating(real):  # noqa: F811
    codes = [f"{chr(65 + n // 26)}{chr(65 + n % 26)}" for n in range(51)]
    output = model_output(
        intent="refine", exclude_titles=["작품 가"], filters={"country": [*codes, *[c.lower() for c in codes]]}
    )
    filters = notice_filters(real, "이 나라들 작품으로", previous_with(excludeTitles=["작품 가"]), output)["filters"]
    assert filters["countries"] == codes


def test_the_limit_is_judged_with_the_final_intent_after_a_notice_follow_up(real):  # noqa: F811
    # 직전이 제목 제외 안내이고 "다른 3편 추천해 줘"에 모델이 되묻기로 답했다. refine으로 바꾼 뒤 상한을 판정한다
    previous = previous_with(excludeTitles=titles(99))
    payload = body(query="다른 3편 추천해 줘", previousInterpretation=previous, previousConditionNoticeCode=EXCLUDE)
    output = model_output(intent="clarify", exclude_titles=titles(101), semantic_query="")
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, LIMIT)


def test_a_format_error_wins_over_the_limit(real):  # noqa: F811
    payload = body(query="더 제외해 줘", previousInterpretation=previous_with(excludeTitles=titles(99)))
    output = model_output(intent="refine", exclude_titles=titles(101), semantic_query="a" * 2001)
    _, response = run(real, output, payload, **BOTH)
    assert response.status_code == 502


def test_one_unclear_release_verb_makes_the_whole_request_unclear():
    # 앞 동사는 제목 제외를 받지만 뒤 "저것도 빼줘"는 대상이 없다. 동사마다 대상을 보므로 대상 불명이다
    request = RagRequest.model_validate(
        flagged("제목 제외는 빼고 저것도 빼줘", previous_with(excludeTitles=["작품 가"]))
    )
    assert target_unspecified(request) is True


# Codex 2차 점검 반영(F-RLN003·005·007) --------------------------------------------------------


@pytest.mark.parametrize("flag", [False, True], ids=["notice-code", "change-flag"])
def test_a_title_that_looks_like_a_condition_word_is_released_alone(real, flag):  # noqa: F811
    # F-RLN007: 제외 제목 "나라"를 국가 조건 이름으로 읽어 다른 제목(듄)·국가까지 풀던 회귀
    previous = previous_with(excludeTitles=["나라", "듄"], countries=["KR"])
    extra = {"previousChangeNotApplied": True} if flag else {"previousConditionNoticeCode": EXCLUDE}
    payload = body(query="나라만 제외하는 조건은 빼줘", previousInterpretation=previous, **extra)
    output = model_output(intent="refine", exclude_titles=["듄"], filters={"country": ["KR"]})
    _, response = run(real, output, payload, **BOTH)
    data = response.json()
    assert data["messageCode"] == EXCLUDE
    assert data["interpretation"]["filters"]["excludeTitles"] == ["듄"]
    assert data["interpretation"]["filters"]["countries"] == ["KR"]


@pytest.mark.parametrize(
    "query",
    [
        "제목은 빼고 코미디로 추천해 줘",  # "제목은"은 제외 조건이 아니다(대상 없는 동사)
        "그 조건 없이 코미디로 추천해 줘",
        "코미디로 추천해 줘. " + "잔잔하고 따뜻한 분위기면 좋겠어. " * 20 + "그 조건은 빼고",  # 300자 초과
    ],
    ids=["title-word", "demonstrative-without", "long"],
)
def test_more_unclear_releases_hold_the_change(real, query):  # noqa: F811
    payload = flagged(query, previous_with(excludeTitles=["작품 가"]))
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"genres_any": ["코미디"]})
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


def test_a_non_limit_error_together_with_the_limit_stays_502(real):  # noqa: F811
    # F-RLN005: 뒤집힌 연도 범위(이전 2020 이상 + 이번 2010 이하)는 상한과 별개인 오류다. 크기도 넘었지만 502다
    long_titles = [f"{n:02d}" + "가" * 198 for n in range(60)]
    previous = previous_with(excludeTitles=["작품 가"], releaseYearMin=2020)
    payload = flagged("2010년 이전 작품으로, 이 작품들도 제외해 줘", previous)
    output = model_output(intent="refine", exclude_titles=["작품 가", *long_titles], filters={"release_year_max": 2010})
    _, response = run(real, output, payload, **BOTH)
    assert response.status_code == 502


def test_a_flagged_named_value_release_still_works(real):  # noqa: F811
    # 장르·인물 이름을 직접 말한 해제는 그대로 대상으로 인정한다(모델이 남겨도 뺀다)
    previous = previous_with(excludeTitles=["작품 가"], genresAny=[18, 35])
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"genres_any": ["드라마", "코미디"]})
    _, response = run(real, output, flagged("코미디는 빼줘", previous), **BOTH)
    genres_any = response.json()["interpretation"]["filters"]["genresAny"]
    assert 18 in genres_any and 35 not in genres_any


# Codex 3차 점검 반영(F-RLN002·003·009·010) -----------------------------------------------------


def test_a_value_the_model_changed_is_not_applied_to_an_existing_condition(real):  # noqa: F811
    # F-RLN009: 이전 영화·12세 이하·2010년 이후에 "코미디도 추천해 줘"인데 모델이 TV·19세 이하·2020년 이후를 냈다
    previous = previous_with(excludeTitles=["작품 가"], media="movie", ratingMax="12", releaseYearMin=2010)
    output = model_output(
        intent="refine",
        exclude_titles=["작품 가"],
        filters={"media": "tv", "rating_max": "19", "release_year_min": 2020, "genres_any": ["코미디"]},
    )
    filters = notice_filters(real, "코미디도 추천해 줘", previous, output)["filters"]
    assert filters["media"] == "movie" and filters["ratingMax"] == "12" and filters["releaseYearMin"] == 2010
    assert 35 in filters["genresAny"]  # 새로 더한 조건은 적용된다


def test_a_new_supported_condition_the_model_adds_is_kept(real):  # noqa: F811
    previous = previous_with(excludeTitles=["작품 가"])
    output = model_output(intent="refine", exclude_titles=["작품 가"], filters={"release_year_min": 2015})
    filters = notice_filters(real, "2015년 이후 작품으로", previous, output)["filters"]
    assert filters["releaseYearMin"] == 2015


def test_one_verb_with_an_accepted_and_a_held_target_holds_the_change(real):  # noqa: F811
    # F-RLN003: 한 동사가 받는 대상이 배우(인정하지 않음)와 제목 제외(인정)를 함께 가리킨다
    previous = previous_with(excludeTitles=["작품 가"], people=["배우 가"])
    payload = flagged("배우 조건과 제목 제외를 둘 다 빼고 코미디로 추천해 줘", previous)
    output = model_output(intent="refine", filters={"genres_any": ["코미디"]})
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


def test_tv_time_release_is_held_like_other_supported_conditions(real):  # noqa: F811
    # F-RLN002(가): TV 시간 해제도 대상 불명이다. 모델이 "90분 이하" 표현을 반복해도 검색 문장에 남기지 않는다
    previous = previous_with(media="tv", runtimeMax=90, excludeTitles=["작품 가"])
    payload = flagged("시간 제한은 빼고 코미디로 추천해 줘", previous)
    output = model_output(
        intent="refine",
        exclude_titles=["작품 가"],
        semantic_query="90분 이하 코미디",
        filters={"media": "tv", "genres_any": ["코미디"]},
    )
    fakes, response = run(real, output, payload, **BOTH)
    assert_change_notice(fakes, response, payload, UNSPECIFIED)


def test_text_that_cannot_be_encoded_keeps_the_old_502(real, monkeypatch):  # noqa: F811
    # F-RLN010: 이전에는 502였고, 상한 검사가 같은 값을 다시 인코딩하다 500이 되던 회귀.
    # 가짜 Gemini 응답은 이 문자열을 실을 수 없어 해석 모델 호출 결과를 직접 바꿔 넣는다
    _, http = real([])
    raw = model_output(intent="refine", exclude_titles=["작품 가", "\ud800"])

    async def fake_generate_json(*args, **kwargs):
        return raw, {"attempts": 1}

    monkeypatch.setattr("app.interpret.generate_json", fake_generate_json)
    payload = body(query="더 제외해 줘", previousInterpretation=previous_with(excludeTitles=["작품 가"]))
    assert post(http, payload).status_code == 502


def test_exceeds_limits_is_false_for_unencodable_values():
    assert exceeds_limits(interpretation(filters={"people": ["\ud800"]})) is False


# Codex 4차 점검 반영(F-RLN011) ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected", "source"),
    [
        ({"conditions": {"maxRuntimeMinutes": 100}}, 100, "SCREEN_SELECTION"),
        ({"finalOverrides": {"maxRuntimeMinutes": 70}}, 70, "FINAL_OVERRIDE"),
        ({}, 90, "PREVIOUS_INTERPRETATION"),
    ],
    ids=["screen", "final", "none"],
)
def test_screen_and_final_runtime_win_over_the_restored_previous_value(real, changes, expected, source):  # noqa: F811
    # F-RLN011: 모델이 시간을 빠뜨려도 화면·최종 수정의 시간을 이전 값(90분)으로 되돌리지 않는다(공통 스키마 3절)
    previous = interpretation(
        filters={"excludeTitles": ["작품 가"], "media": "movie", "runtimeMax": 90},
        effectiveConditions={"maxRuntimeMinutes": 90},
        conditionSources={
            "effectiveConditions.maxRuntimeMinutes": "SCREEN_SELECTION",
            "filters.runtimeMax": "SCREEN_SELECTION",
        },
    )
    payload = flagged("코미디도 추천해 줘", previous, **changes)
    output = model_output(
        intent="refine", exclude_titles=["작품 가"], filters={"media": "movie", "genres_any": ["코미디"]}
    )
    _, response = run(real, output, payload, **BOTH)
    state = response.json()["interpretation"]
    assert response.json()["messageCode"] == EXCLUDE
    assert state["effectiveConditions"]["maxRuntimeMinutes"] == expected
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == source
