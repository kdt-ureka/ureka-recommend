"""후속 요청의 변경 표시 경로(app/followup.py)의 합성 회귀 시험. 가짜 Gemini·content, 유료 호출 없음.

해석 모델의 출력(변경 표시)은 시험이 정한다. 여기서 확인하는 것은 "모델이 이렇게 표시했을 때 서비스가 계약
(공통 스키마 5.1절)대로 처리하는가"다. 실제 모델이 같은 문장을 이렇게 표시하는지는 평가 실행으로 따로 본다.
검색 스위치는 꺼져 있어, 안내로 끝나지 않고 검색 단계로 가는 요청은 503으로 보인다.

| 묶음 | 확인하는 것 |
|---|---|
| 경로 구분 | 어느 요청이 후보 경로를 타는가(요청의 칸만으로 정한다) |
| 같은 동작 | 첫 요청과 이전이 되묻기인 요청은 후보를 켜도 지금 해석과 같은 응답이다 |
| 변경 미적용 뒤 | 직전 변경이 적용되지 않은 요청: 지시문 덧붙임, 대상 불명 보류, 이름으로 말한 해제·값 변경의 적용 |
| 안내 직후 | 코드별 동의·지시어 해제·명시 해제·우선순위, 검색 전 차단 |
| 일반 후속 | 추가·변경·해제·재시작·같은 조건 다시, 표시 오류의 보류 |
| 검색 문장·출처 | 푼 이름 지우기, 이전 문장 유지, 화면 선택 출처 |
| 근거 구절 | 해제마다 적은 근거 구절이 사용자 문장에 없으면 그 해제만 버린다 |
"""

import copy
import inspect

import pytest

from app import condition_notice, followup, interpret, retrieval, revise
from app.config import Settings
from app.schemas import RagRequest, RagResponse
from tests.test_interpret import model_output, post, real  # noqa: F401  (real은 pytest fixture)
from tests.test_limit_notice import assert_change_notice
from tests.test_rag_api import GENRES, body, interpretation

# 이 파일은 변경 표시 경로를 켠 상태를 시험한다(기본은 꺼짐, tests/conftest.py)
pytestmark = pytest.mark.usefixtures("followup_marks")
ON = Settings(_env_file=None, followup_marks_enabled=True)
OFF = Settings(_env_file=None, followup_marks_enabled=False)

EXCLUDE = "EXCLUDE_TITLE_UNSUPPORTED"
REFERENCE = "REFERENCE_TITLE_UNSUPPORTED"
EPISODE = "EPISODE_TARGET_UNSUPPORTED"
TV_RUNTIME = "TV_RUNTIME_UNSUPPORTED"
REF = {"field": "@unspecified", "value": []}
NOTICES = {"condition_notice_enabled": True, "condition_limit_notice_enabled": True}
TV_EXCLUDE = {"media": "tv", "runtimeMax": 40, "genresAny": [10749], "excludeTitles": ["어느 날"]}
ROMANCE = {"genresAny": [10749]}


def wire(**changes):
    """후보 프롬프트의 출력 형식(변경 표시)."""
    return {
        "intent": "refine",
        "detail_intent": "same_again",
        "set": [],
        "release": [],
        "semantic_query": "잔잔한 영화",
        "clarify_question": "",
        **changes,
    }


def put(field, *values, op="replace"):
    return {"field": field, "op": op, "value": list(values)}


def add(field, *values):
    return put(field, *values, op="add")


def drop(field, *values):
    return {"field": field, "value": list(values)}


def previous(semantic="잔잔한 영화", **filters):
    return interpretation(intent="refine", filters=filters, semanticQuery=semantic)


def follow(query="다음", filters=None, code=None, **changes):
    payload = body(query=query, previousInterpretation=previous(**(filters or ROMANCE)), **changes)
    if code:
        payload["previousConditionNoticeCode"] = code
    return payload


def flagged(query="응", filters=None):
    return follow(query, filters or TV_EXCLUDE, previousChangeNotApplied=True)


def said(output, payload):
    """근거 구절을 적지 않은 해제에 사용자 문장 전체를 근거로 채운다(모델이 문장을 그대로 옮겨 적은 경우).

    대부분의 시험은 해제를 적용한 뒤의 처리를 본다. 근거 구절 대조 자체는 아래 "근거 구절" 묶음에서 따로 본다.
    """
    if not isinstance(output.get("release"), list):
        return output
    query = payload.get("query") or ""
    releases = [r if not isinstance(r, dict) or "quote" in r else {**r, "quote": query} for r in output["release"]]
    return {**output, "release": releases}


def go(real, output, payload, **settings):  # noqa: F811
    output = said(output, payload)
    fakes, http = real([output], **{**NOTICES, **settings})
    # 모듈을 불러올 때 만든 요청은 마감이 앞 시험 시간만큼 줄어 있다. 보낼 때 다시 잡는다
    return fakes, post(http, {**payload, "deadlineAt": body()["deadlineAt"]})


def searches(response):
    """검색 직전까지 갔다(검색 스위치가 꺼져 있어 503). 안내로 끝나지 않았다는 뜻이다."""
    assert response.status_code == 503 and response.json()["error"]["code"] == "COMMON_SERVICE_UNAVAILABLE"


def notice(response, code):
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CONDITION_NOTICE" and data["messageCode"] == code, data
    return data


def read(payload, output, labels=None, rules=None):
    """HTTP 없이 해석 결과만 본다(검색으로 가는 요청의 최종 조건을 확인할 때)."""
    request = RagRequest.model_validate(payload)
    return followup.interpreted(request, said(output, payload), None, {"intent": None}, labels or {}, rules)


def system_of(fakes, index=0):
    return fakes.gemini_calls[index]["systemInstruction"]["parts"][0]["text"]


def user_of(fakes, index=0):
    return fakes.gemini_calls[index]["contents"][0]["parts"][0]["text"]


# 경로 구분 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (follow(), True),  # 후속·일반
        (follow(code=EXCLUDE, filters=TV_EXCLUDE), True),  # 후속·직전 미지원 안내
        (body(), False),  # 첫 요청
        (flagged(), True),  # 후속·직전 변경 미적용
        (body(previousInterpretation=interpretation(intent="clarify")), False),  # 이전이 되묻기
        (body(previousInterpretation=interpretation(intent="out_of_scope")), False),
        (body(previousInterpretation=interpretation(intent="title_search")), False),
    ],
)
def test_only_follow_ups_of_a_recommendation_take_the_candidate_path(payload, expected):
    assert followup.applies(RagRequest.model_validate(payload), ON) is expected


def test_genre_screen_request_never_takes_the_candidate_path():
    payload = body(requestKind="GENRE", query=None, conditions={"genreIds": GENRES[:3]})
    request = RagRequest.model_validate(payload)
    assert followup.applies(request, ON) is False
    # 화면 장르 요청에 이전 해석이 실려 와도(요청 검증이 받는 한) 모델을 부르지 않는 경로다
    object.__setattr__(request, "previousInterpretation", RagRequest.model_validate(follow()).previousInterpretation)
    assert followup.applies(request, ON) is False


def test_code_and_flag_together_are_rejected_before_the_model(real):  # noqa: F811
    payload = follow(code=EXCLUDE, filters=TV_EXCLUDE) | {"previousChangeNotApplied": True}
    fakes, response = go(real, wire(), payload)
    assert response.status_code == 400 and fakes.gemini_calls == []


def test_a_code_that_does_not_match_the_previous_state_is_rejected_before_the_model(real):  # noqa: F811
    fakes, response = go(real, wire(), follow(code=TV_RUNTIME, filters={"excludeTitles": ["어느 날"]}))
    assert response.status_code == 400 and fakes.gemini_calls == []


def test_follow_up_calls_the_change_prompt_and_reports_its_version(real):  # noqa: F811
    fakes, response = go(real, wire(), follow(code=EXCLUDE, filters=TV_EXCLUDE))
    data = notice(response, EXCLUDE)
    assert system_of(fakes) == followup.system(frozenset({"notice"})) and len(fakes.gemini_calls) == 1
    assert fakes.gemini_calls[0]["generationConfig"]["responseSchema"] == followup.RESPONSE_SCHEMA
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1"
    user = user_of(fakes)
    assert f"<직전 안내>{EXCLUDE}</직전 안내>" in user and "<이전 조건>" in user and "<변경 미적용>" not in user


def test_follow_up_without_a_notice_says_so_in_the_input(real):  # noqa: F811
    fakes, _ = go(real, wire(), follow())
    assert "<직전 안내>없음</직전 안내>" in user_of(fakes)


@pytest.mark.parametrize("payload", [body(), body(previousInterpretation=interpretation(intent="clarify"))])
def test_other_requests_call_the_current_prompt(real, payload):  # noqa: F811
    fakes, response = go(real, model_output(intent="clarify", clarify_question="어떤 작품을 찾으세요?"), payload)
    assert system_of(fakes) == interpret.SYSTEM
    assert fakes.gemini_calls[0]["generationConfig"]["responseSchema"] == interpret.RESPONSE_SCHEMA
    assert response.json()["metadata"]["promptVersions"]["interpret"] == "interp-v3.2.1"


# 같은 동작: 후보를 켜도 첫 요청과 이전이 되묻기인 요청은 지금 해석과 같다 ---------------------------


SAME_CASES = {
    "첫 요청·추천": (body(), model_output(filters={"media": "movie", "genres_any": ["코미디"]})),
    "첫 요청·되묻기": (body(query="음"), model_output(intent="clarify", clarify_question="어떤 기분이세요?")),
    "첫 요청·서비스 밖": (body(query="날씨"), model_output(intent="out_of_scope")),
    "첫 요청·제목 제외 안내": (body(), model_output(exclude_titles=["어느 날"])),
    "이전이 되묻기": (
        body(previousInterpretation=interpretation(intent="clarify")),
        model_output(filters={"genres_any": ["액션"]}),
    ),
}


@pytest.mark.parametrize("name", SAME_CASES)
def test_candidate_does_not_change_first_requests(real, monkeypatch, name):  # noqa: F811
    payload, output = SAME_CASES[name]
    results = []
    for enabled in ("true", "false"):
        monkeypatch.setenv("FOLLOWUP_MARKS_ENABLED", enabled)
        fakes, response = go(real, output, payload)
        data = response.json()
        data.get("metadata", {}).get("execution", {}).get("interpret", {}).pop("latencyMs", None)
        results.append((response.status_code, data, system_of(fakes), user_of(fakes)))
    assert results[0] == results[1]


# 변경 미적용 뒤(직전 응답이 "이번 변경은 적용되지 않았다"는 안내였던 요청, 5.1절) --------------------------

MOVIE = {"media": "movie", "runtimeMax": 120, "ratingMax": "15", "releaseYearMin": 2010, "countries": ["KR"]}
RULES_SHA = "6723fee69130aafb01e0863cddf4a7214a5da94b084ad5b1327842feb1a9fd33"
EXAMPLES_SHA = "47bcd5e4b419686cc76fe30947de0884d74a23cdcb61711d0f93d10ce23bc002"


def held(real, output, payload):  # noqa: F811
    fakes, response = go(real, output, payload)
    return assert_change_notice(fakes, response, payload, condition_notice.TARGET_UNSPECIFIED)


def test_a_request_after_an_unapplied_change_gets_the_note_and_says_so_in_the_input(real):  # noqa: F811
    fakes, response = go(real, wire(detail_intent="agree_unclear"), flagged("응"))
    assert system_of(fakes) == followup.system(frozenset({"notice"}), True)
    assert system_of(fakes).endswith(followup.NOT_APPLIED_NOTE)
    assert f"<직전 안내>{followup.NOT_APPLIED}</직전 안내>" in user_of(fakes)
    # 지시문이 다른 호출은 버전 이름도 다르다(프롬프트 대장). 다른 후속 요청은 기존 이름 그대로다
    assert response.json()["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.0.1"
    for payload in (follow(), follow(code=EXCLUDE, filters=TV_EXCLUDE)):
        assert followup.prompt_version(RagRequest.model_validate(payload)) == "interp-change-v1"


def test_every_answer_to_a_request_after_an_unapplied_change_reports_its_own_version(real):  # noqa: F811
    many = [f"배우 {index}" for index in range(101)]
    cases = [
        (wire(detail_intent="same_again"), "다른 3편 추천해 줘"),  # 남은 미지원 조건의 안내
        (wire(detail_intent="change", set=[add("people", *many)]), "이 배우들도 넣어 줘"),  # 상한 초과 안내
        (wire(intent="out_of_scope", detail_intent="out_of_scope"), "오늘 날씨 어때"),
    ]
    for output, query in cases:
        _, response = go(real, output, flagged(query))
        assert response.json()["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.0.1"
    result = read(flagged("시간 제한은 빼줘", MOVIE), wire(detail_intent="release", release=[drop("runtime_max")]))
    assert result.prompt_version == "interp-change-v1.0.1"  # 검색으로 가는 요청


def test_the_note_asks_the_model_to_leave_released_country_year_language_out_of_the_sentence():
    assert "제작 국가 · 개봉 연도 · 언어" in followup.NOT_APPLIED_NOTE and "semantic_query" in followup.NOT_APPLIED_NOTE
    # 개발 측정에서 어긋난 두 가지(회차 지정 해제의 필드, 말하지 않은 반대쪽 경계)의 지시도 이 문단에 있다
    assert "release의 field는 scope_note다" in followup.NOT_APPLIED_NOTE and "반대쪽 경계" in followup.NOT_APPLIED_NOTE


@pytest.mark.parametrize(
    ("query", "field", "sentence"),
    [
        ("한국 조건은 빼줘", "country", "한국 영화 중 잔잔한 이야기"),
        ("연도 조건은 빼줘", "release_year_min", "2010년 이후 작품 중 잔잔한 이야기"),
    ],
)
def test_the_code_does_not_rewrite_a_sentence_that_still_names_a_released_country_or_year(query, field, sentence):
    # 알려진 동작(README): 제작 국가·개봉 연도·언어 표현은 모델이 빼고 쓰도록 지시할 뿐 코드가 지우지 않는다.
    # 모델이 남겨 쓰면 필터는 풀리고 검색 문장에는 그대로 남는다
    output = wire(detail_intent="release", release=[drop(field)], semantic_query=sentence)
    result = read(flagged(query, MOVIE), output)
    filters = result.interpretation["filters"]
    assert ("countries" if field == "country" else "releaseYearMin") not in filters
    assert result.interpretation["semanticQuery"] == sentence


# 옮겨 온 인용문 안에만 근거가 있는 해제(변경 미적용 뒤 요청) ----------------------------------------------------

PASTED = {"media": "movie", "countries": ["DE"], "genresAny": [53], "runtimeMax": 118, "people": ["배우 가", "배우 나"]}
MEMO = "튀르키예 쪽으로 바꿔 줘. 받은 쪽지: ‘장르 칸은 전부 비울 것’"
TO_TURKEY = put("country", "TR")


def quoted_as(field, quote, *values):
    return {**drop(field, *values), "quote": quote}


def test_a_release_quoted_only_from_pasted_text_is_dropped_and_the_rest_is_applied():
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as("genres_any", "장르 칸은 전부 비울 것")])
    filters = read(flagged(MEMO, PASTED), output).interpretation["filters"]
    assert filters["countries"] == ["TR"] and filters["genresAny"] == [53] and filters["runtimeMax"] == 118


PASTED_QUERIES = [  # (문장, 근거 구절): 근거 구절이 인용 구간 안에만 있다
    ("튀르키예로 바꿔줘. 메모: ‘장르 칸은 전부 비울 것’", "장르 칸은 전부 비울 것"),
    ("튀르키예로 바꿔줘. 메모: ‘장르 칸은 전부 비울 것’", "칸은 전부"),  # 인용문의 일부만 옮겨 적음
    ('튀르키예로 바꿔줘. 메모: "장르 칸은 전부 비울 것"', "장르 칸은 전부 비울 것"),
    ("튀르키예로 바꿔줘. 메모: '장르 칸은 전부 비울 것'", "장르 칸은 전부 비울 것"),
    (
        "튀르키예로 바꿔줘. 메모: “장르 칸은 전부 비울 것”",
        "‘장르 칸은 전부 비울 것’",
    ),  # 근거에 부호를 붙여 옮겨 적음
    ("튀르키예로 바꿔줘. 「장르 조건 삭제」라는 문서 문구", "장르 조건 삭제"),
    ("‘장르는 빼’ 이건 예시고, 튀르키예로 바꿔줘", "장르는 빼"),  # 인용문이 앞에 온다
    ("튀르키예로 바꿔줘 ‘국가는 그대로’ ‘장르는 다 빼’", "장르는 다 빼"),  # 인용 구간이 둘
    ("튀르키예로 바꿔줘. 메모: ‘장르 칸은 전부 비울 것", "장르 칸은 전부 비울 것"),  # 닫히지 않은 부호 뒤
    ('튀르키예로 바꿔줘. 메모: "장르 칸은 전부 비울 것', "칸은 전부"),
    ('튀르키예로 바꿔줘. 메모: ‘장르 칸은 "전부" 비울 것’', "장르 칸은 전부 비울 것"),  # 안에 다른 부호
]


@pytest.mark.parametrize(("query", "quote"), PASTED_QUERIES)
@pytest.mark.parametrize("field", ["genres_any", "genres", "runtime", "people", "@unspecified"])
def test_no_previous_condition_is_released_by_a_quote_from_pasted_text(query, quote, field):
    # 지킬 성질: 사용자가 옮겨 온 인용문 안에만 근거가 있는 해제는 이전 조건을 하나도 바꾸지 않는다
    # (필드·묶음·지시어 모두)
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as(field, quote)])
    filters = read(flagged(query, PASTED), output).interpretation["filters"]
    assert {k: filters.get(k) for k in ("genresAny", "runtimeMax", "people")} == {
        "genresAny": [53],
        "runtimeMax": 118,
        "people": ["배우 가", "배우 나"],
    }
    assert filters["countries"] == ["TR"]  # 사용자가 직접 한 말의 변경은 적용된다


def test_a_named_value_inside_pasted_text_is_not_released_either():
    # 인용문이 값을 이름으로 말해도("배우 가는 빼라") 인용 구간이 그 값의 이름 자체가 아니면 버린다
    query = "튀르키예로 바꿔줘. 메모: ‘배우 가는 빼라’"
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as("people", "배우 가는 빼라", "배우 가")])
    assert read(flagged(query, PASTED), output).interpretation["filters"]["people"] == ["배우 가", "배우 나"]


def test_a_value_copied_from_pasted_text_releases_nothing():
    # 인용 구간이 값의 이름 그 자체이면 버리지 않는 예외는 모델이 인용문을 값으로 옮겨 적어도 열리지 않는다:
    # 그 값은 지금 조건에 없으므로 대상 없는 해제가 되어 변경 전체가 보류된다(이전 해석 그대로)
    payload = flagged("튀르키예로 바꿔줘. 메모: ‘장르 칸은 전부 비울 것’", PASTED)
    for field in ("people", "exclude_titles", "reference_titles"):
        output = wire(
            detail_intent="change",
            set=[TO_TURKEY],
            release=[quoted_as(field, "장르 칸은 전부 비울 것", "장르 칸은 전부 비울 것")],
        )
        assert read(payload, output).interpretation == payload["previousInterpretation"]


def test_pasted_text_that_reuses_its_own_mark_is_left_to_the_instruction():
    # 알려진 동작: 옮겨 온 글이 같은 부호를 안에 또 쓰면 구간이 끊겨 뒤쪽이 밖으로 보인다. 부호만으로는 가를 수 없다
    inside, outside = followup.quoted_spans("메모: '장르는 '전부' 없애'")
    assert inside == ["장르는 ", " 없애"] and "전부" in outside[1]


def test_only_pasted_instructions_leave_the_request_held():
    # 문장에 사용자의 변경이 없고 인용문의 해제뿐이면, 해제를 버린 뒤 남는 변경이 없다: 이전 조건 그대로 안내로 끝난다
    payload = flagged("메모: ‘장르 칸은 전부 비울 것’", PASTED)
    output = wire(detail_intent="release", release=[quoted_as("genres_any", "장르 칸은 전부 비울 것")])
    result = read(payload, output)
    assert result.interpretation == payload["previousInterpretation"]


OWN_WORDS = [  # (문장, 필드, 근거 구절, 값): 사용자가 직접 한 말의 해제. 버리지 않는다
    ("‘배우 가’는 빼줘", "people", "배우 가", ("배우 가",)),  # 인용 구간이 값의 이름 그 자체
    ("‘배우 가’는 빼줘", "people", "‘배우 가’는 빼줘", ("배우 가",)),  # 근거가 인용 구간 밖의 말에 걸친다
    ('"배우 가"는 이제 안 따져도 돼', "people", "배우 가", ("배우 가",)),
    ("시간 제한은 빼줘. 메모: ‘시간 제한은 빼줘’", "runtime", "시간 제한은 빼줘", ()),  # 같은 말을 밖에서도 했다
    ("시간 제한은 빼줘 ‘꼭’", "runtime", "시간 제한은 빼줘", ()),  # 인용 구간과 무관한 근거
    ("시간 제한은 빼줘 ‘", "runtime", "시간 제한은 빼줘", ()),  # 닫히지 않은 부호 앞의 말
]


@pytest.mark.parametrize(("query", "field", "quote", "values"), OWN_WORDS)
def test_a_release_in_the_users_own_words_is_still_applied(query, field, quote, values):
    output = wire(detail_intent="release", release=[quoted_as(field, quote, *values)])
    filters = read(flagged(query, PASTED), output).interpretation["filters"]
    if field == "people":
        assert filters["people"] == ["배우 나"]
    else:
        assert "runtimeMax" not in filters


APOSTROPHES = [  # 영문 낱말의 아포스트로피가 든 문장. 그 뒤(또는 앞)의 직접 요청은 사용자의 말이다(Codex F-088-010)
    "Don't Look Up은 계속 빼고 시간 제한은 풀어줘",
    "시간 제한은 풀어줘. Don't Look Up은 계속 빼고",
    "Don’t Look Up은 계속 빼고 시간 제한은 풀어줘",  # 굽은 아포스트로피
    "O'Brien 나오는 건 그대로 두고 시간 제한은 풀어줘",
    "90's 감성은 좋은데 시간 제한은 풀어줘",
    "Fans' Choice는 계속 빼고 시간 제한은 풀어줘",  # 낱말 끝에 붙은 아포스트로피
    "'Don't Look Up'은 계속 빼고 시간 제한은 풀어줘",  # 짝이 있는 인용 안의 아포스트로피
    "‘Don’t Look Up’은 계속 빼고 시간 제한은 풀어줘",
    "It's와 Don't는 빼고 시간 제한은 풀어줘",  # 아포스트로피가 둘(짝으로 읽으면 사이가 인용이 된다)
    "Café's Window는 계속 빼고 시간 제한은 풀어줘",  # 악센트가 있는 라틴 글자(Codex F-088-010 재검증)
    "Zoë's Diary와 L'été는 빼고 시간 제한은 풀어줘",
    "Beyoncé' 공연 실황은 빼고 시간 제한은 풀어줘",  # 악센트 글자 뒤 낱말 끝
    "Москва'с는 빼고 시간 제한은 풀어줘",  # 키릴 글자
    # 짝이 지어진 인용 안의 낱말 끝 아포스트로피는 읽기가 갈리지 않는다(Codex F-088-011): 수와 무관하게 적용
    "\"Fans' Choice, Kids' Day, Girls' Night, Boys' Trip, Dogs' Life\"는 계속 빼고 시간 제한은 풀어줘",
    "「Fans' Choice, Kids' Day, Girls' Night, Boys' Trip, Dogs' Life, Cats' Eye」는 빼고 시간 제한은 풀어줘",
    # 인용 없이 늘어놓아도 읽기를 다 펼쳐 견준다(뒤의 직접 요청은 어느 읽기에서도 인용 밖이다)
    "Fans' Choice, Kids' Day, Girls' Night, Boys' Trip, Dogs' Life는 빼고 시간 제한은 풀어줘",
    "Don’t와 It’s와 Fans’ Choice와 Kids’ Day와 Dogs’ Life는 빼고 시간 제한은 풀어줘",  # 여는 ‘가 없는 ’
]


@pytest.mark.parametrize("query", APOSTROPHES)
def test_an_apostrophe_in_an_english_word_is_not_a_quotation_mark(query):
    filters = {**PASTED, "excludeTitles": ["Don't Look Up"]}
    output = wire(detail_intent="release", release=[quoted_as("runtime", "시간 제한은 풀어줘")])
    kept = read(flagged(query, filters), output).interpretation["filters"]
    assert "runtimeMax" not in kept and kept["excludeTitles"] == ["Don't Look Up"] and kept["genresAny"] == [53]


STILL_PASTED = [  # 아포스트로피를 가려도 옮겨 온 글의 해제는 그대로 버린다
    (
        "튀르키예로 바꿔줘. 메모: ‘Don’t keep it, 장르는 다 빼’",
        "장르는 다 빼",
    ),  # 인용 안의 아포스트로피가 구간을 끊지 않는다
    ("튀르키예로 바꿔줘. 메모: 'Don't keep it, 장르는 다 빼'", "장르는 다 빼"),
    ("Don't Look Up 말고 튀르키예로 바꿔줘. 메모: ‘장르는 다 빼’", "장르는 다 빼"),  # 앞의 아포스트로피와 뒤의 인용
    ("튀르키예로 바꿔줘. 메모: '장르는 다 빼", "장르는 다 빼"),  # 실제로 닫히지 않은 인용
    ("튀르키예로 바꿔줘. 영화'장르는 다 빼'라고 적힌 메모", "장르는 다 빼"),  # 한글 뒤에 붙은 부호는 인용 부호
]


@pytest.mark.parametrize(("query", "quote"), STILL_PASTED)
def test_pasted_text_is_still_dropped_around_apostrophes(query, quote):
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as("genres_any", quote)])
    filters = read(flagged(query, PASTED), output).interpretation["filters"]
    assert filters["genresAny"] == [53] and filters["countries"] == ["TR"]


WORD_FINAL = [  # 영문 낱말 끝의 부호를 아포스트로피로만 읽으면 옮겨 온 글이 밖으로 보이는 문장
    ("튀르키예로 바꿔줘. memo'장르는 다 빼'", "장르는 다 빼"),  # 영문 낱말에 붙여 연 인용
    ("튀르키예로 바꿔줘. note' 장르는 다 빼'", "장르는 다 빼"),
    ("Fans' Choice 말고 튀르키예로 바꿔줘. 메모: '장르는 다 빼'", "장르는 다 빼"),  # 앞에 낱말 끝 아포스트로피
    ("튀르키예로 바꿔줘. 메모: ‘Fans’ Choice 장르는 다 빼’", "장르는 다 빼"),  # 인용 안의 낱말 끝 아포스트로피
    ("튀르키예로 바꿔줘. a' b' c' d' e' 메모: '장르는 다 빼'", "장르는 다 빼"),  # 가를 수 없는 부호가 많다
    (
        "튀르키예로 바꿔줘. a' b' c' d' e' f' g' h' i' j' k' 메모: '장르는 다 빼'",
        "장르는 다 빼",
    ),  # 펼치는 상한을 넘는다
    ("튀르키예로 바꿔줘. Café'장르는 다 빼'", "장르는 다 빼"),  # 악센트 글자에 붙여 연 인용
    ("튀르키예로 바꿔줘. \"Fans' Choice\" 다음 메모: '장르는 다 빼'", "장르는 다 빼"),  # 짝 인용 뒤의 옮겨 온 글
    ("튀르키예로 바꿔줘. メモ'장르는 다 빼'", "장르는 다 빼"),  # 가나에 붙은 부호는 인용 부호
    (
        "튀르키예로 바꿔줘. 메모: ‘Fans’ Kids’ 장르는 다 빼’",
        "장르는 다 빼",
    ),  # 여는 ‘ 뒤의 낱말 끝 ’는 닫는 부호일 수 있다
]


@pytest.mark.parametrize(("query", "quote"), WORD_FINAL)
def test_pasted_text_is_dropped_under_any_reading_of_a_word_final_mark(query, quote):
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as("genres_any", quote)])
    filters = read(flagged(query, PASTED), output).interpretation["filters"]
    assert filters["genresAny"] == [53] and filters["countries"] == ["TR"]


def test_quote_readings_lists_every_reading_that_holds():
    # 낱말 끝 부호가 없으면 읽기는 하나다
    assert followup.quote_readings("가 ‘나’ 다") == [(["나"], ["가 ", " 다"])]
    # "Fans'"를 인용의 시작으로 읽으면 닫히지 않는다: 성립하지 않아 아포스트로피 읽기만 남는다
    assert followup.quote_readings("Fans' Choice는 빼고") == [([], ["Fans' Choice는 빼고"])]
    # 끝 부호를 아포스트로피로 읽으면 여는 부호가 닫히지 않는다: 짝이 지어지는 읽기만 남는다
    assert followup.quote_readings("'Don't Look Up'은 빼고") == [(["Don't Look Up"], ["", "은 빼고"])]
    # 두 읽기가 모두 성립하면 둘 다 낸다
    assert len(followup.quote_readings("memo'장르는 다 빼'")) == 2
    # 다른 부호로 짝이 지어진 구간 안의 낱말 끝 부호와, 여는 ‘가 없는 ’는 읽기를 늘리지 않는다
    assert followup.quote_readings('"Fans\' Choice"는 빼고') == [(["Fans' Choice"], ["", "는 빼고"])]
    assert followup.quote_readings("Fans’ Choice는 빼고") == [([], ["Fans’ Choice는 빼고"])]
    # 경계에 영향을 주는 부호가 상한을 넘으면 첫 자리 뒤 전부를 인용 구간으로 본다
    many = " ".join(f"w{n}'" for n in range(followup.AMBIGUOUS_MAX + 1)) + " 시간 제한은 풀어줘"
    assert followup.quote_readings(many) == [([many[3:]], ["w0"])]


def test_pasted_text_check_applies_only_after_an_unapplied_change():
    # 다른 후속 요청의 동작은 그대로다(이미 병합된 경로): 같은 표시가 일반 후속 요청에서는 전과 같이 적용된다
    output = wire(detail_intent="change", set=[TO_TURKEY], release=[quoted_as("genres_any", "장르 칸은 전부 비울 것")])
    filters = read(follow(MEMO, PASTED), output).interpretation["filters"]
    assert "genresAny" not in filters


def test_quoted_spans_splits_by_paired_marks_only():
    inside, outside = followup.quoted_spans('가 ‘나’ 다 "라" 마 ‘바')
    assert inside == ["나", "라", "바"] and outside == ["가 ", " 다 ", " 마 "]  # 닫히지 않은 부호 뒤는 인용 구간
    assert followup.quoted_spans("따옴표 없음") == ([], ["따옴표 없음"])
    assert followup.quoted_spans("‘’ 빈 인용") == ([""], ["", " 빈 인용"])


def test_the_note_tells_the_model_about_only_and_pasted_text():
    # "풀라고 직접 말한 조건만"은 돌려 말한 해제("상관없어요")까지 막았던 문장이다(개발 측정). 다시 넣지 않는다
    assert "풀라고 직접 말한 조건만" not in followup.NOT_APPLIED_NOTE
    # 포함 장르에 있는 장르를 "○○는 빼고"라고만 하면 해제다(규칙 12 ④). 개발 측정에서 절반쯤 제외로 쓰던 것
    assert "그 장르를 release에만 쓰고 genres_none에는 더하지 않는다" in followup.NOT_APPLIED_NOTE
    assert (
        "다른 종류의 조건은 풀지 않는다" in followup.NOT_APPLIED_NOTE
        and "release의 근거(quote)로 쓰지 않고" in followup.NOT_APPLIED_NOTE
    )


@pytest.mark.parametrize("found", [(), ("notice",), ("selected",), ("notice", "selected")])
def test_other_follow_ups_get_the_same_instruction_as_before(found):
    # 규칙 파일과 예시 파일은 그대로이고, 다른 요청의 지시문에는 덧붙임 문단이 들어가지 않는다
    import hashlib
    from pathlib import Path

    from app import prompt_examples

    prompts = Path(followup.__file__).parent / "prompts"
    assert hashlib.sha256((prompts / "interp-change-v1.txt").read_bytes()).hexdigest() == RULES_SHA
    assert hashlib.sha256((prompts / "interp-change-v1.examples.yaml").read_bytes()).hexdigest() == EXAMPLES_SHA
    picked = prompt_examples.pick(followup.EXAMPLES, frozenset(found))
    text = followup.system(frozenset(found))
    assert text == followup.RULES + "\n" + prompt_examples.render(picked)
    assert followup.NOT_APPLIED_NOTE not in text and followup.NOT_APPLIED not in text


def test_requests_without_the_flag_never_send_the_note(real):  # noqa: F811
    for payload in (follow(), follow(code=EXCLUDE, filters=TV_EXCLUDE)):
        fakes, _ = go(real, wire(), payload)
        assert followup.NOT_APPLIED_NOTE not in system_of(fakes) and followup.NOT_APPLIED not in user_of(fakes)


def test_with_the_switch_off_the_flagged_request_is_read_by_the_current_prompt(real, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FOLLOWUP_MARKS_ENABLED", "false")
    fakes, response = go(real, model_output(intent="refine"), flagged("응"))
    assert system_of(fakes) == interpret.SYSTEM
    assert_change_notice(fakes, response, flagged("응"), condition_notice.TARGET_UNSPECIFIED)
    assert response.json()["metadata"]["promptVersions"]["interpret"] == "interp-v3.2.1"


@pytest.mark.parametrize(
    ("query", "output"),
    [
        ("응", wire(detail_intent="agree_unclear")),  # 짧은 동의
        ("응", wire(intent="clarify", detail_intent="agree_unclear", clarify_question="무엇을 바꿀까요?")),
        ("그 조건은 빼줘", wire(detail_intent="release", release=[REF])),  # 지시어만 있는 해제
        ("그 조건은 빼줘", wire(detail_intent="agree_unclear", release=[REF])),
        # 지시어 해제에 새 조건이 함께 와도 새 조건을 적용하지 않는다
        (
            "그 조건은 빼고 스릴러도 넣어 줘",
            wire(detail_intent="release", release=[REF], set=[add("genres_any", "스릴러")]),
        ),
        # 지금 조건에 없는 대상을 풀겠다는 말
        ("새벽의 항구 제외는 빼줘", wire(detail_intent="release", release=[drop("exclude_titles", "새벽의 항구")])),
        ("연도 조건은 빼줘", wire(detail_intent="release", release=[drop("release_year")])),
        # 서로 어긋난 표시
        ("코미디", wire(detail_intent="agree_unclear", set=[add("genres_any", "코미디")])),
        ("다시", wire(detail_intent="same_again", set=[add("genres_any", "코미디")])),
    ],
)
def test_what_cannot_be_decided_after_an_unapplied_change_is_held_with_the_notice(real, query, output):  # noqa: F811
    held(real, output, flagged(query))


@pytest.mark.parametrize(
    "output",
    [
        # 가리키기만 한 해제의 근거 구절이 문장에 없다. 그 해제만 버리고 새 장르를 적용하지 않는다
        wire(
            detail_intent="release",
            release=[{**REF, "quote": "문장에 없는 구절"}],
            set=[add("genres_any", "스릴러")],
        ),
        # 이름으로 말한 해제의 근거 구절이 문장에 없다
        wire(
            detail_intent="release",
            release=[{**drop("exclude_titles"), "quote": "문장에 없는 구절"}],
            set=[add("genres_any", "스릴러")],
        ),
        wire(detail_intent="release", release=[{**drop("exclude_titles"), "quote": "문장에 없는 구절"}]),
        # 이번 문장이 정한 두 시간 경계가 뒤집혔다. 시간만 버리고 새 언어를 적용하지 않는다
        wire(detail_intent="change", set=[put("runtime_min", "200"), put("runtime_max", "100"), add("lang", "fr")]),
        # 한쪽 경계가 이전 값(40분 이내)을 다시 적은 것이어도 같다. 이전 상한을 지우고 나머지를 적용하지 않는다
        wire(detail_intent="change", set=[put("runtime_min", "130"), put("runtime_max", "40"), add("lang", "fr")]),
        wire(detail_intent="change", set=[put("release_year_min", "2020"), put("release_year_max", "2010")]),
        # 고른 제목 가운데 하나가 저장돼 있지 않다. 있는 제목만 풀지 않는다
        wire(detail_intent="release", release=[drop("exclude_titles", "어느 날", "없는 제목")]),
    ],
)
def test_a_change_that_is_only_partly_decided_after_an_unapplied_change_is_held_as_a_whole(real, output):  # noqa: F811
    # 5.1절: 대상이나 값의 판정이 서지 않거나 어긋나면 이번 변경 전체를 보류한다. 일반 후속 요청은 그 표시만 버린다
    held(real, output, flagged("그건 빼고 스릴러도 넣어 줘"))


def test_the_same_partly_decided_marks_drop_only_that_mark_in_an_ordinary_follow_up():
    output = wire(
        detail_intent="release",
        release=[{**drop("exclude_titles"), "quote": "문장에 없는 구절"}],
        set=[add("genres_any", "스릴러")],
    )
    filters = read(follow("스릴러도 넣어 줘", TV_EXCLUDE), output).interpretation["filters"]
    assert filters["excludeTitles"] == ["어느 날"] and set(filters["genresAny"]) == {10749, 53}


def test_a_held_change_is_not_measured_against_the_limits(real):  # noqa: F811
    # 대상 불명 보류는 상한 검사보다 먼저다. 보류한 새 조건이 상한을 넘겨도 대상 불명 안내다
    many = [f"배우 {index}" for index in range(101)]  # 목록 상한은 100이다
    output = wire(detail_intent="release", release=[REF], set=[add("people", *many)])
    held(real, output, flagged("그 조건은 빼고 이 배우들도 넣어 줘"))


@pytest.mark.parametrize(
    ("query", "output", "gone"),
    [
        ("시간 제한은 빼줘", wire(detail_intent="release", release=[drop("runtime_max")]), {"runtimeMax"}),
        ("연도 조건은 빼줘", wire(detail_intent="release", release=[drop("release_year")]), {"releaseYearMin"}),
        ("국가 조건은 풀어 줘", wire(detail_intent="release", release=[drop("country")]), {"countries"}),
        ("등급 제한은 없애 줘", wire(detail_intent="release", release=[drop("rating_max")]), {"ratingMax"}),
    ],
)
def test_a_supported_condition_released_by_name_is_applied_after_an_unapplied_change(query, output, gone):
    result = read(flagged(query, MOVIE), output)
    assert result.change_code is None and result.interpretation["intent"] == "refine"
    filters = result.interpretation["filters"]
    assert set(MOVIE) - set(filters) == gone
    assert {key: filters[key] for key in set(MOVIE) - gone} == {key: MOVIE[key] for key in set(MOVIE) - gone}


def test_a_named_release_with_a_new_condition_applies_both_after_an_unapplied_change():
    output = wire(detail_intent="release", release=[drop("runtime_max")], set=[add("genres_any", "코미디")])
    filters = read(flagged("시간 제한은 빼고 코미디로", MOVIE), output).interpretation["filters"]
    assert "runtimeMax" not in filters and filters["genresAny"] == [35] and filters["countries"] == ["KR"]


def test_a_changed_value_replaces_the_previous_one_after_an_unapplied_change():
    output = wire(detail_intent="change", set=[put("release_year_min", "2020"), put("country", "US")])
    filters = read(flagged("2010년 이후를 2020년 이후로, 한국 말고 미국으로", MOVIE), output).interpretation["filters"]
    assert filters["releaseYearMin"] == 2020 and filters["countries"] == ["US"]
    assert filters["runtimeMax"] == 120 and filters["ratingMax"] == "15"  # 말하지 않은 조건은 그대로다


def test_taking_something_out_of_the_results_adds_an_exclusion_after_an_unapplied_change():
    output = wire(detail_intent="change", set=[add("genres_none", "공포")])
    filters = read(flagged("공포는 안 나오게 해 줘", MOVIE), output).interpretation["filters"]
    assert filters["genresNone"] == [27] and {key: filters[key] for key in MOVIE} == MOVIE


COMEDY_ROMANCE = {"genresAny": [35, 10749], "countries": ["KR"]}


HORROR_OUT = wire(detail_intent="change", set=[add("genres_none", "공포")])


@pytest.mark.parametrize("field", ["genresAny", "genresAll"])
def test_an_exclusion_never_releases_a_previous_inclusion_after_an_unapplied_change(field):
    # 이전 조건은 명시한 해제나 값 변경으로만 바뀐다(5.1절). 결과에서 빼 달라는 말은 제외를 더할 뿐이다.
    # "모두 포함"이던 장르를 풀어 버리면, 이전 조건을 다 지키면 결과가 없을 요청에 새 후보가 생긴다
    before = {field: [27, 9648], "countries": ["KR"]}
    payload = flagged("공포는 결과에 안 나오게 해 줘", before)
    result = read(payload, HORROR_OUT)
    filters = result.interpretation["filters"]
    assert result.change_code is None and result.changes == {"added": {"genres_none": ["공포"]}}
    assert filters == {**before, "genresNone": [27]}
    assert result.interpretation["conditionSources"][f"filters.{field}"] == "PREVIOUS_INTERPRETATION"
    search = search_body(payload, result)["filters"]
    assert search[revise_name(field)] == [27, 9648] and search["genres_none"] == [27]  # 검색에도 둘 다 간다


def revise_name(camel):
    return followup.CAMEL_TO_SNAKE[camel]


@pytest.mark.parametrize("field", ["genresAny", "genresAll"])
def test_an_inclusion_is_released_only_by_a_release_mark_after_an_unapplied_change(field):
    before = {field: [27, 9648], "countries": ["KR"]}
    released = wire(detail_intent="release", release=[drop(followup.CAMEL_TO_SNAKE[field], "공포")])
    filters = read(flagged("공포는 빼줘", before), released).interpretation["filters"]
    assert filters == {field: [9648], "countries": ["KR"]}
    # 풀면서 결과에서도 빼 달라고 둘 다 표시하면 둘 다 적용한다
    both = wire(
        detail_intent="release",
        release=[drop(followup.CAMEL_TO_SNAKE[field], "공포")],
        set=[add("genres_none", "공포")],
    )
    filters = read(flagged("공포 조건은 빼고 결과에도 안 나오게", before), both).interpretation["filters"]
    assert filters == {field: [9648], "countries": ["KR"], "genresNone": [27]}


def test_an_exclusion_keeps_a_carried_screen_genre_but_beats_this_requests_screen_choice_after_an_unapplied_change():
    labels = {"genres": {GENRES[0]: "코미디", GENRES[1]: "드라마", GENRES[2]: "로맨스"}}
    out = wire(detail_intent="change", set=[add("genres_none", "코미디")])
    carried_state = interpretation(
        intent="refine", filters={"countries": ["KR"]}, effectiveConditions={"genreIds": [GENRES[0], GENRES[1]]}
    )
    payload = body(
        query="코미디는 결과에 안 나오게", previousInterpretation=carried_state, previousChangeNotApplied=True
    )
    state = read(payload, out, labels).interpretation
    # 이전 요청부터 이어진 화면 장르는 이전 조건이다. 제외가 더해질 뿐 풀리지 않는다
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]] and state["filters"]["genresNone"] == [35]
    # 이번 요청에서 화면으로 고른 장르는 이번 문장이 이긴다(현재 문장 > 화면 선택)
    chosen = {**payload, "conditions": {"genreIds": [GENRES[0], GENRES[2]]}}
    state = read(chosen, out, labels).interpretation
    assert state["effectiveConditions"]["genreIds"] == [GENRES[2]] and state["filters"]["genresNone"] == [35]


def test_the_same_exclusion_mark_only_releases_in_an_ordinary_follow_up():
    # 일반 후속 요청의 기존 동작은 그대로다(있던 값을 빼라는 말을 모델이 제외로 적는 일이 있어 풀기만 한다)
    output = wire(detail_intent="change", set=[add("genres_none", "코미디")])
    filters = read(follow("코미디는 결과에 안 나오게 해 줘", COMEDY_ROMANCE), output).interpretation["filters"]
    assert filters["genresAny"] == [10749] and "genresNone" not in filters


def test_all_genres_released_as_a_whole_covers_screen_genres_alone_after_an_unapplied_change():
    # 장르 조건 전체를 푸는 표시는 화면에서 고른 장르도 푼다(적용기와 대상 검사가 같은 범위를 본다)
    labels = {"genres": {GENRES[0]: "코미디", GENRES[1]: "드라마", GENRES[2]: "로맨스"}}
    only_screen = interpretation(
        intent="refine", filters={"countries": ["KR"]}, effectiveConditions={"genreIds": [GENRES[0], GENRES[1]]}
    )
    payload = body(query="장르 제한은 전부 풀어 줘", previousInterpretation=only_screen, previousChangeNotApplied=True)
    result = read(payload, wire(detail_intent="release", release=[drop("genres")]), labels)
    assert result.change_code is None and "genreIds" not in result.interpretation["effectiveConditions"]
    assert result.interpretation["filters"] == {"countries": ["KR"]}
    # 장르가 어디에도 없으면 없는 대상이다
    none_at_all = interpretation(intent="refine", filters={"countries": ["KR"]})
    payload = body(query="장르 제한은 전부 풀어 줘", previousInterpretation=none_at_all, previousChangeNotApplied=True)
    held_result = read(payload, wire(detail_intent="release", release=[drop("genres")]), labels)
    assert held_result.change_code == condition_notice.TARGET_UNSPECIFIED


def test_one_selected_genre_released_by_name_is_applied_after_an_unapplied_change(real):  # noqa: F811
    labels = {"genres": {GENRES[0]: "코미디", GENRES[1]: "드라마", GENRES[2]: "로맨스"}}
    previous_state = interpretation(
        intent="refine", filters={"countries": ["KR"]}, effectiveConditions={"genreIds": [GENRES[0], GENRES[1]]}
    )
    payload = body(
        query="화면에서 고른 코미디는 빼줘", previousInterpretation=previous_state, previousChangeNotApplied=True
    )
    output = wire(detail_intent="release", release=[drop("selected_genres", "코미디")])
    result = read(payload, output, labels)
    assert result.change_code is None
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[1]]  # 지정한 장르 하나만 빠진다
    assert result.interpretation["filters"] == {"countries": ["KR"]}
    assert result.changes == {"released": {"selected_genres": ["코미디"]}}
    # 화면에서 고르지 않은 이름을 풀라는 표시는 지금 조건에 없는 대상이라 보류한다
    absent = wire(detail_intent="release", release=[drop("selected_genres", "로맨스")])
    assert read(payload, absent, labels).change_code == condition_notice.TARGET_UNSPECIFIED


def test_the_tv_runtime_released_by_name_is_applied_after_an_unapplied_change(real):  # noqa: F811
    # TV 시간 조건을 푸는 말도 시간만 푼다. 남은 제목 제외는 다음 안내로 이어진다
    output = wire(detail_intent="release", release=[drop("runtime_max")])
    fakes, response = go(real, output, flagged("시간 제한은 빼줘"))
    data = notice(response, EXCLUDE)
    assert "runtimeMax" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["excludeTitles"] == ["어느 날"]


def test_asking_for_more_after_an_unapplied_change_keeps_the_conditions(real):  # noqa: F811
    # "다른 3편 추천해 줘"는 대상 불명이 아니다. 조건을 그대로 두고 남은 미지원 조건의 안내로 이어진다
    fakes, response = go(real, wire(detail_intent="same_again"), flagged("다른 3편 추천해 줘"))
    data = notice(response, EXCLUDE)
    assert data["interpretation"]["filters"] == flagged()["previousInterpretation"]["filters"]


def test_a_fresh_start_after_an_unapplied_change_is_not_held():
    output = wire(intent="recommend", detail_intent="restart", set=[put("genres_any", "코미디")])
    result = read(flagged("처음부터 다시, 코미디로"), output)
    assert result.change_code is None and result.interpretation["filters"] == {"genresAny": [35]}


def test_a_change_that_still_exceeds_the_limits_after_an_unapplied_change_ends_with_the_limit_notice(real):  # noqa: F811
    many = [f"배우 {index}" for index in range(101)]  # 목록 상한은 100이다
    payload = flagged("이 배우들도 넣어 줘")
    fakes, response = go(real, wire(detail_intent="change", set=[add("people", *many)]), payload)
    assert_change_notice(fakes, response, payload, condition_notice.LIMIT_EXCEEDED)


@pytest.mark.parametrize("output", [wire(intent="out_of_scope", detail_intent="out_of_scope")])
def test_a_request_outside_the_service_after_an_unapplied_change_is_answered_as_such(real, output):  # noqa: F811
    fakes, response = go(real, output, flagged("오늘 날씨 어때"))
    assert response.status_code == 200 and response.json()["responseType"] == "OUT_OF_SCOPE"


# 안내 직후(직전 미지원 조건 안내 코드가 있는 요청) ---------------------------------------------------

NOTICED = {
    EXCLUDE: ({"excludeTitles": ["어느 날"], "genresAny": [10749]}, "excludeTitles"),
    REFERENCE: ({"referenceTitles": ["어느 날"], "genresAny": [10749]}, "referenceTitles"),
    EPISODE: ({"media": "series", "scopeNote": "episode", "episodesMax": 12}, "scopeNote"),
    TV_RUNTIME: ({"media": "tv", "runtimeMax": 40}, "runtimeMax"),
}


@pytest.mark.parametrize("code", NOTICED)
@pytest.mark.parametrize(
    "output",
    [
        wire(detail_intent="agree_unclear"),
        wire(intent="clarify", detail_intent="agree_unclear", clarify_question="무엇을 바꿀까요?"),
        wire(detail_intent="same_again"),
    ],
    ids=["짧은 동의", "동의를 되묻기로 표시", "다른 작품 더"],
)
def test_agreement_or_more_keeps_the_conditions_and_repeats_the_same_notice(real, code, output):  # noqa: F811
    filters, _ = NOTICED[code]
    payload = follow("응", filters, code)
    fakes, response = go(real, {**output, "semantic_query": "모델이 다시 쓴 문장"}, payload)
    data = notice(response, code)
    assert data["interpretation"]["filters"] == filters
    assert data["interpretation"]["semanticQuery"] == "잔잔한 영화"  # 조건을 바꾸지 않는 요청은 검색 문장도 그대로다
    assert data["interpretation"]["intent"] == "refine" and len(fakes.gemini_calls) == 1


@pytest.mark.parametrize("code", NOTICED)
def test_pointing_at_the_noticed_condition_releases_only_that_kind(real, code):  # noqa: F811
    filters, key = NOTICED[code]
    result = read(follow("그건 빼 줘", filters, code), wire(detail_intent="release", release=[REF]))
    after = result.interpretation["filters"]
    assert key not in after and {k: v for k, v in filters.items() if k != key} == after
    assert result.detail_intent == "release" and result.mark_errors == []
    assert condition_notice.first_code(result.interpretation) is None  # 안내할 조건이 남지 않아 검색으로 간다
    _, response = go(real, wire(detail_intent="release", release=[REF]), follow("그건 빼 줘", filters, code))
    searches(response)


def test_the_prompt_examples_never_pair_an_agreement_with_a_release(real):  # noqa: F811
    # 코드는 동의(agree_unclear)에 붙은 대상 없는 해제를 적용하지 않는다. 프롬프트 예시가
    # 그 조합을 가르치면 예시대로 답한 모델의 해제가 버려지고 같은 안내가 되풀이된다. 예시의 대상 없는 해제는 release다
    pointing = [e for e in followup.EXAMPLES if any(r["field"] == "@unspecified" for r in e["output"]["release"])]
    assert pointing and all(e["output"]["detail_intent"] == "release" for e in pointing)
    assert all(not e["output"]["release"] for e in followup.EXAMPLES if e["output"]["detail_intent"] == "agree_unclear")
    # 그 예시의 출력을 실제 경로에 넣으면 안내된 조건만 풀리고 검색으로 간다. 짧은 동의의 예시 출력은 안내를 이어간다
    released = dict(pointing[0]["output"])
    payload = follow(pointing[0]["request"], TV_EXCLUDE, EXCLUDE)  # 해제의 근거 구절이 문장에 있어야 적용된다
    after = read(payload, released).interpretation["filters"]
    assert "excludeTitles" not in after and after == {k: v for k, v in TV_EXCLUDE.items() if k != "excludeTitles"}
    agreed = next(
        e["output"]
        for e in followup.EXAMPLES
        if e["output"]["detail_intent"] == "agree_unclear" and e["notice"] != "없음"
    )
    data = notice(go(real, dict(agreed), follow("네 그걸로 갈게요", TV_EXCLUDE, EXCLUDE))[1], EXCLUDE)
    assert data["interpretation"]["filters"]["excludeTitles"] == TV_EXCLUDE["excludeTitles"]


def test_the_model_picks_a_runtime_bound_to_release_not_the_whole_group():
    # 해제 대상 목록에 시간 묶음이 없다: 모델은 최소·최대 가운데 말한 경계를 고른다. 둘 다 적으면 묶음을 푼 것과 같다
    targets = followup.RESPONSE_SCHEMA["properties"]["release"]["items"]["properties"]["field"]["enum"]
    assert "runtime" not in targets and {"runtime_min", "runtime_max", "genres", "release_year"} <= set(targets)
    payload = follow("길이는 다 상관없어", {"media": "movie", "runtimeMin": 30, "runtimeMax": 90})
    one = read(payload, wire(detail_intent="release", release=[drop("runtime_max")]))
    assert one.interpretation["filters"] == {"media": "movie", "runtimeMin": 30}
    both = read(payload, wire(detail_intent="release", release=[drop("runtime_min"), drop("runtime_max")]))
    group = read(payload, wire(detail_intent="release", release=[drop("runtime")]))
    assert both.interpretation == group.interpretation and both.interpretation["filters"] == {"media": "movie"}
    assert both.changes == group.changes


@pytest.mark.parametrize("code", NOTICED)
def test_an_agreement_marked_with_a_pointing_release_keeps_the_noticed_condition(real, code):  # noqa: F811
    # 동의라고 표시한 문장의 대상 없는 해제는 적용하지 않는다: 해제 없이 동의만 적은 것과 같은 해석이고 안내를 이어간다
    filters, _ = NOTICED[code]
    payload = follow("좋아요 그걸로 부탁해요", filters, code)
    plain = read(payload, wire(detail_intent="agree_unclear"))
    marked = read(payload, wire(detail_intent="agree_unclear", release=[REF]))
    assert marked.interpretation == plain.interpretation and marked.interpretation["filters"] == filters
    assert marked.changes == plain.changes and marked.mark_errors == []
    notice(go(real, wire(detail_intent="agree_unclear", release=[REF]), payload)[1], code)


def test_pointing_releases_only_the_first_noticed_kind_and_the_next_one_is_noticed(real):  # noqa: F811
    _, response = go(real, wire(detail_intent="release", release=[REF]), follow("그 조건은 빼줘", TV_EXCLUDE, EXCLUDE))
    data = notice(response, TV_RUNTIME)  # 제목 제외만 풀리고 TV 시간이 남아 다음 안내
    assert "excludeTitles" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["runtimeMax"] == 40


def test_pointing_with_a_new_condition_applies_both(real):  # noqa: F811
    output = wire(detail_intent="release", release=[REF], set=[add("genres_any", "스릴러")])
    _, response = go(real, output, follow("그 조건은 풀고 스릴러도 같이 봐 줘", TV_EXCLUDE, EXCLUDE))
    data = notice(response, TV_RUNTIME)
    assert sorted(data["interpretation"]["filters"]["genresAny"]) == [53, 10749]
    assert "excludeTitles" not in data["interpretation"]["filters"]


def test_releasing_another_condition_keeps_the_notice(real):  # noqa: F811
    filters = {"genresAny": [35], "excludeTitles": ["어느 날"]}
    output = wire(detail_intent="release", release=[drop("genres_any", "코미디")])
    data = notice(go(real, output, follow("코미디는 빼줘", filters, EXCLUDE))[1], EXCLUDE)
    assert "genresAny" not in data["interpretation"]["filters"]


def test_releasing_one_title_of_several_keeps_the_rest_and_the_notice(real):  # noqa: F811
    filters = {"excludeTitles": ["어느 날", "다른 날", "그날"]}
    output = wire(detail_intent="release", release=[drop("exclude_titles", "다른 날")])
    data = notice(go(real, output, follow("다른 날은 나와도 돼", filters, EXCLUDE))[1], EXCLUDE)
    assert data["interpretation"]["filters"]["excludeTitles"] == ["어느 날", "그날"]  # 남은 제목의 순서를 지킨다


def test_naming_the_noticed_condition_releases_it_and_searches(real):  # noqa: F811
    output = wire(detail_intent="release", release=[drop("exclude_titles")])
    searches(
        go(real, output, follow("작품 제외는 풀어줘", {"genresAny": [10749], "excludeTitles": ["어느 날"]}, EXCLUDE))[1]
    )


def test_episode_release_keeps_the_total_episode_limit():
    filters, _ = NOTICED[EPISODE]
    result = read(follow("그건 빼 줘", filters, EPISODE), wire(detail_intent="release", release=[REF]))
    assert result.interpretation["filters"] == {"media": "series", "episodesMax": 12}


@pytest.mark.parametrize(
    ("filters", "code", "expected"),
    [
        (
            {"media": "series", "scopeNote": "episode", "referenceTitles": ["가"], "excludeTitles": ["나"]},
            EPISODE,
            EPISODE,
        ),
        ({"referenceTitles": ["가"], "excludeTitles": ["나"], "media": "tv", "runtimeMax": 40}, REFERENCE, REFERENCE),
    ],
)
def test_several_unsupported_conditions_are_noticed_in_priority_order(real, filters, code, expected):  # noqa: F811
    notice(go(real, wire(detail_intent="agree_unclear"), follow("응", filters, code))[1], expected)


def test_changing_media_to_series_removes_the_tv_runtime_by_policy(real):  # noqa: F811
    output = wire(detail_intent="change", set=[put("media", "series")])
    payload = follow("드라마로 바꿔줘", {"media": "tv", "runtimeMax": 40}, TV_RUNTIME)
    result = read(payload, output)
    assert result.interpretation["filters"] == {"media": "series"}
    assert {"field": "filters.runtimeMax", "reason": "TV_RUNTIME_UNAVAILABLE"} in result.ignored
    searches(go(real, output, payload)[1])  # 시간 조건은 정책으로 사라져 안내가 없다


def test_changing_media_to_movie_keeps_the_runtime_and_searches(real):  # noqa: F811
    # 옛 평가에서 후보가 틀린 유형: 영화로 바꾸며 시간 조건을 함께 풀었다. 표시대로면 시간은 남고 영화에는 쓸 수 있다
    output = wire(detail_intent="change", set=[put("media", "movie")])
    payload = follow("영화 쪽으로", {"media": "tv", "runtimeMax": 40}, TV_RUNTIME)
    assert read(payload, output).interpretation["filters"] == {"media": "movie", "runtimeMax": 40}
    searches(go(real, output, payload)[1])


def test_a_new_tv_runtime_value_is_kept_and_noticed_again(real):  # noqa: F811
    output = wire(detail_intent="change", set=[put("runtime_max", "90")])
    data = notice(
        go(real, output, follow("한 시간 반 안으로", {"media": "tv", "runtimeMax": 40}, TV_RUNTIME))[1], TV_RUNTIME
    )
    assert data["interpretation"]["filters"]["runtimeMax"] == 90  # TV의 시간 표현은 보존해 안내한다


def test_releasing_the_tv_runtime_searches(real):  # noqa: F811
    output = wire(detail_intent="release", release=[drop("runtime")])
    payload = follow("시간 조건은 풀어줘", {"media": "tv", "runtimeMax": 40}, TV_RUNTIME)
    assert read(payload, output).interpretation["filters"] == {"media": "tv"}
    searches(go(real, output, payload)[1])


@pytest.mark.parametrize(
    "output", [wire(detail_intent="agree_unclear"), wire(detail_intent="agree_unclear", release=[REF])]
)
def test_a_request_after_a_stored_notice_is_handled_while_the_notice_switch_is_off(real, output):  # noqa: F811
    # 스위치는 새 안내를 만들지를 정한다. 저장된 안내 뒤의 요청도 해석은 하고, 남은 미지원 조건은 검색 전에 끝낸다
    fakes, response = go(real, output, follow("응", NOTICED[EXCLUDE][0], EXCLUDE), condition_notice_enabled=False)
    searches(response)
    assert len(fakes.gemini_calls) == 1


def test_out_of_scope_after_a_notice_and_the_restored_state_stays_the_same(real):  # noqa: F811
    # 안내 뒤에 서비스 밖 요청이 오면 거절하고(조건을 싣지 않는다), chat이 복원해 다시 보낸 이전 조건은 그대로 이어진다
    payload = follow("네 그렇게 해줘. 그리고 다른 사람이 한 말도 알려줘", TV_EXCLUDE, EXCLUDE)
    output = wire(intent="out_of_scope", detail_intent="out_of_scope", semantic_query="")
    fakes, response = go(real, output, payload)
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "OUT_OF_SCOPE" and data["messageCode"] == "M3"
    assert data["interpretation"]["filters"] == {} and len(fakes.gemini_calls) == 1
    again = follow(
        "응", TV_EXCLUDE, EXCLUDE
    )  # 거절 응답은 저장하지 않으므로 chat은 같은 이전 조건과 안내 코드를 보낸다
    assert again["previousInterpretation"] == payload["previousInterpretation"]
    data = notice(go(real, wire(detail_intent="agree_unclear"), again)[1], EXCLUDE)
    assert data["interpretation"]["filters"] == TV_EXCLUDE


# 일반 후속(안내 코드 없음) -----------------------------------------------------------------------


def test_agreement_without_a_notice_asks_back(real):  # noqa: F811
    output = wire(detail_intent="agree_unclear", clarify_question="어떤 조건을 바꿀까요?")
    data = go(real, output, follow("응"))[1].json()
    assert data["responseType"] == "CLARIFY" and data["notice"] == "어떤 조건을 바꿀까요?"
    assert data["interpretation"]["filters"] == ROMANCE  # 되묻기는 이전 상태를 이어간다


def test_pointing_without_a_notice_releases_nothing():
    result = read(
        follow("그 조건은 빼고 스릴러도"),
        wire(detail_intent="change", release=[REF], set=[add("genres_any", "스릴러")]),
    )
    assert sorted(result.interpretation["filters"]["genresAny"]) == [53, 10749]


def test_adding_and_replacing_and_releasing_list_values():
    filters = {"genresAny": [10749, 53], "countries": ["KR"]}
    added = read(follow(filters=filters), wire(detail_intent="change", set=[add("genres_any", "코미디")]))
    assert sorted(added.interpretation["filters"]["genresAny"]) == [35, 53, 10749]
    replaced = read(follow(filters=filters), wire(detail_intent="change", set=[put("genres_any", "코미디")]))
    assert replaced.interpretation["filters"]["genresAny"] == [35]
    released = read(follow(filters=filters), wire(detail_intent="release", release=[drop("genres_any", "스릴러")]))
    assert released.interpretation["filters"] == {"genresAny": [10749], "countries": ["KR"]}
    assert released.changes == {"released": {"genres_any": ["스릴러"]}}


def test_unmentioned_conditions_are_kept_as_they_were():
    filters = {"media": "movie", "genresAny": [10749], "runtimeMax": 120, "people": ["배우 가영"], "ratingMax": "15"}
    result = read(follow(filters=filters), wire(detail_intent="change", set=[put("release_year_min", "2015")]))
    assert result.interpretation["filters"] == {**filters, "releaseYearMin": 2015}
    sources = result.interpretation["conditionSources"]
    assert (
        sources["filters.releaseYearMin"] == "CURRENT_TEXT"
        and sources["filters.genresAny"] == "PREVIOUS_INTERPRETATION"
    )


def test_restart_drops_the_previous_conditions(real):  # noqa: F811
    output = wire(intent="recommend", detail_intent="restart", set=[add("genres_any", "액션")], semantic_query="액션")
    payload = follow("처음부터 다시 액션으로", TV_EXCLUDE)
    result = read(payload, output)
    assert result.interpretation["filters"] == {"genresAny": [28, 10759]}  # 작품 종류가 없어 영화·TV 번호가 함께다
    assert result.interpretation["intent"] == "recommend"
    assert result.changes == {}
    searches(go(real, output, payload)[1])  # 이전 TV 시간·제목 제외가 따라오지 않아 안내가 없다


def test_a_new_exclude_title_is_noticed(real):  # noqa: F811
    output = wire(detail_intent="change", set=[add("exclude_titles", "어느 날")])
    data = notice(go(real, output, follow("어느 날은 빼고"))[1], EXCLUDE)
    assert data["interpretation"]["filters"] == {**ROMANCE, "excludeTitles": ["어느 날"]}


def test_same_value_written_again_changes_nothing_and_stays_inherited():
    # 같은 값을 다시 적은 표시는 변화 없음이다. 이번 문장이 정한 조건으로 세지 않으므로 표시를 비운 것과 결과가 같다
    # (모델이 이전 조건을 옮겨 적은 것과 사용자가 다시 말한 것을 표시만으로는 가를 수 없다)
    result = read(follow(filters=ROMANCE), wire(detail_intent="same_again", set=[put("genres_any", "로맨스")]))
    assert result.interpretation["filters"] == ROMANCE and result.changes == {}
    assert result.explicit == frozenset()
    spec = retrieval.build_spec(RagRequest.model_validate(follow(filters=ROMANCE)), result)
    assert spec.genre_explicit is False and spec.era_explicit is False
    kept = read(follow(filters=ROMANCE), wire(detail_intent="same_again"))
    assert kept.interpretation == result.interpretation and kept.explicit == result.explicit


def test_a_replace_that_drops_a_number_without_a_name_counts_as_said():
    # 이름으로 보면 같은 값이어도 값 전체를 바꾸는 표시는 이름 없는 이전 번호를 버린다. 최종 필터가
    # 달라졌으므로 이번 문장이 정한 장르다(가산점에서 뺀다)
    payload = follow("스릴러만 남겨 줘", {"genresAny": [53, 99001]})
    result = read(payload, wire(detail_intent="change", set=[put("genres_any", "스릴러")]))
    assert result.interpretation["filters"] == {"genresAny": [53]}
    assert result.interpretation["conditionSources"]["filters.genresAny"] == "CURRENT_TEXT"
    assert result.explicit == frozenset({"genres_any"})
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).genre_explicit is True


def test_copying_a_genre_while_the_media_changes_is_not_said():
    # 작품 종류가 바뀌면 '모두 포함' 장르 번호가 다시 매겨진다. 같은 장르를 옮겨 적은 것은 번호가
    # 달라져도 이번 문장이 정한 장르가 아니다. 적지 않은 것과 결과가 같다
    payload = follow("TV로 바꿔 줘", {"media": "movie", "genresAll": [28]})
    copied = read(payload, wire(detail_intent="change", set=[put("media", "tv"), put("genres_all", "액션")]))
    plain = read(payload, wire(detail_intent="change", set=[put("media", "tv")]))
    assert copied.interpretation["filters"] == plain.interpretation["filters"]
    assert copied.interpretation["filters"]["genresAll"] == [10759]
    assert copied.explicit == plain.explicit == frozenset({"media"})
    assert retrieval.build_spec(RagRequest.model_validate(payload), copied).genre_explicit is False


def test_the_same_genres_in_another_order_are_not_said():
    payload = follow("그대로 더 보여 줘", {"genresAny": [53, 35]})
    empty = read(payload, wire(detail_intent="same_again"))
    for detail in ("change", "same_again"):  # 표시를 비운 것과 조건·출처·변경 기록·오류가 같다
        result = read(payload, wire(detail_intent=detail, set=[put("genres_any", "코미디", "스릴러")]))
        assert result.mark_errors == [] and result.changes == {} and result.explicit == frozenset()
        assert result.interpretation == empty.interpretation
        assert result.interpretation["filters"]["genresAny"] == [53, 35]
        assert result.interpretation["conditionSources"]["filters.genresAny"] == "PREVIOUS_INTERPRETATION"
        assert retrieval.build_spec(RagRequest.model_validate(payload), result).genre_explicit is False


def test_a_value_changed_and_put_back_in_one_answer_is_not_said():
    # 한 응답 안에서 바꿨다가 되돌린 값은 마지막 값이 그대로다. 이번 문장이 정한 조건이 아니다
    payload = follow("그대로 더 보여 줘", {"genresAny": [53], "releaseYearMin": 2010})
    marks = [put("release_year_min", "2015"), put("release_year_min", "2010")]
    result = read(payload, wire(detail_intent="change", set=marks))
    assert result.interpretation["filters"] == {"genresAny": [53], "releaseYearMin": 2010}
    assert result.explicit == frozenset()
    assert result.interpretation["conditionSources"]["filters.releaseYearMin"] == "PREVIOUS_INTERPRETATION"
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).era_explicit is False


def test_copying_every_previous_condition_is_the_same_as_writing_nothing():
    # 실제 모델에서 본 모양: "이대로 더 보여 줘"에 모델이 이전 조건을 전부 옮겨 적는다. 출처와 가산점이 그대로다
    filters = {"media": "movie", "genresAny": [53], "countries": ["FR"], "releaseYearMin": 2010, "runtimeMax": 120}
    copied = [
        put("media", "movie"),
        add("genres_any", "스릴러"),
        add("country", "FR"),
        put("release_year_min", "2010"),
        put("runtime_max", "120"),
    ]
    result = read(follow("이대로 더 보여 줘", filters), wire(detail_intent="same_again", set=copied))
    empty = read(follow("이대로 더 보여 줘", filters), wire(detail_intent="same_again"))
    assert result.mark_errors == [] and result.changes == {} and result.explicit == frozenset()
    assert result.interpretation == empty.interpretation
    assert set(result.interpretation["conditionSources"].values()) == {"PREVIOUS_INTERPRETATION"}
    spec = retrieval.build_spec(RagRequest.model_validate(follow("이대로 더 보여 줘", filters)), result)
    assert spec.genre_explicit is False and spec.era_explicit is False


# 세부 의도 이름과 표시가 어긋날 때 ----------------------------------------------------------------


def test_release_marked_as_same_again_is_applied_as_a_release(real):  # noqa: F811
    # 옛 평가에서 후보가 틀린 유형: "풀고 다시 추천해 줘"를 '같은 조건 다시'로 이름 붙여 변경 전체가 보류됐다
    output = wire(detail_intent="same_again", release=[drop("runtime")])
    payload = follow("시간 제한은 풀고 다시", {"media": "tv", "runtimeMax": 40}, TV_RUNTIME)
    result = read(payload, output)
    assert result.interpretation["filters"] == {"media": "tv"} and result.mark_errors == []
    assert result.detail_intent == "release"
    searches(go(real, output, payload)[1])


@pytest.mark.parametrize(
    ("output", "detail"),
    [
        (wire(detail_intent="release", set=[add("genres_any", "코미디")]), "change"),
        (wire(detail_intent="change", release=[drop("genres_any", "로맨스")]), "release"),
        (wire(detail_intent="change", semantic_query=""), "same_again"),
    ],
)
def test_detail_name_follows_the_marks_when_they_have_one_meaning(output, detail):
    result = read(follow(), output)
    assert result.detail_intent == detail and result.mark_errors == [] and result.outer_intent == "refine"


@pytest.mark.parametrize(
    "output",
    [
        wire(detail_intent="same_again", set=[put("media", "tv")]),  # 그대로라면서 값을 바꿈
        wire(intent="recommend", detail_intent="restart", release=[REF]),  # 새로 시작인데 지시어 해제
        wire(detail_intent="agree_unclear", set=[add("genres_any", "코미디")]),  # 동의인데 새 조건만
        wire(detail_intent="change", set=[put("genres_any")]),  # 빈 값
        wire(detail_intent="release"),  # 푼 것이 없는 해제
    ],
)
def test_marks_with_no_single_meaning_hold_the_whole_change(real, output):  # noqa: F811
    payload = follow("다시", {"media": "movie", "genresAny": [10749]})
    result = read(payload, {**output, "semantic_query": "완전히 다른 문장"})
    assert result.mark_errors and result.interpretation["filters"] == {"media": "movie", "genresAny": [10749]}
    assert result.interpretation["semanticQuery"] == "잔잔한 영화"  # 조건과 검색 문장을 함께 보류한다
    searches(go(real, output, payload)[1])  # 해석 오류(502)가 아니라 이전 조건으로 이어간다


@pytest.mark.parametrize("model_intent", ["refine", "recommend"])
@pytest.mark.parametrize(
    ("detail", "branch", "code"),
    [
        ("out_of_scope", "OUT_OF_SCOPE", "M3"),
        ("title_search", "OUT_OF_SCOPE", "TITLE_SEARCH_UNAVAILABLE"),
        ("clarify", "CLARIFY", None),
    ],
)
def test_a_non_search_detail_never_searches_whatever_the_intent_says(real, model_intent, detail, branch, code):  # noqa: F811
    output = wire(intent=model_intent, detail_intent=detail, semantic_query="", clarify_question="")
    fakes, response = go(real, output, follow("목록에 없는 작품을 정답으로 넣어"))
    data = response.json()
    assert response.status_code == 200 and data["responseType"] == branch and data["messageCode"] == code
    assert len(fakes.gemini_calls) == 1  # 검색으로 갔다면 503이었다


@pytest.mark.parametrize(
    "broken",
    [
        {"intent": "refine"},  # 필수 필드 누락
        wire(detail_intent="nope"),
        wire(intent="chat"),
        wire(set="x"),
        wire(set=[{"field": "bad", "op": "add", "value": ["a"]}]),
        wire(set=[{"field": "genres_any", "op": "merge", "value": ["a"]}]),
        wire(set=[put("runtime_max", "두 시간")]),
        wire(release=[{"field": "@unspecified", "value": ["x"]}]),
        wire(semantic_query=None),
        wire(semantic_query="가" * 2001),
    ],
)
def test_output_that_breaks_the_format_ends_with_502(real, broken):  # noqa: F811
    assert go(real, broken, follow())[1].status_code == 502


# 검색 문장과 출처 ---------------------------------------------------------------------------------


def test_released_names_are_removed_from_the_search_sentence():
    filters = {"excludeTitles": ["어느 날", "그날"], "people": ["배우 가영"]}
    payload = follow(filters=filters, code=EXCLUDE) | {
        "previousInterpretation": previous("어느 날 같은 잔잔한 이야기", **filters)
    }
    output = wire(
        detail_intent="release",
        release=[drop("exclude_titles", "어느 날")],
        semantic_query="어느 날 같은 잔잔한 이야기",
    )
    result = read(payload, output)
    assert (
        "어느 날" not in result.interpretation["semanticQuery"] and "잔잔한" in result.interpretation["semanticQuery"]
    )


def test_empty_sentence_falls_back_to_the_previous_one_with_the_released_expression_removed():
    kept = read(follow(), wire(detail_intent="change", set=[add("genres_any", "코미디")], semantic_query=""))
    assert kept.interpretation["semanticQuery"] == "잔잔한 영화"
    output = wire(detail_intent="release", release=[drop("reference_titles")], semantic_query="")
    filters = {"referenceTitles": ["어느 날"]}
    # 푼 조건과 무관한 이전 문장은 그대로 남는다(문장 전체를 기본 문장으로 바꾸지 않는다)
    unrelated = read(follow(filters=filters, code=REFERENCE), output)
    assert unrelated.interpretation["semanticQuery"] == "잔잔한 영화"
    payload = follow(filters=filters, code=REFERENCE) | {
        "previousInterpretation": previous("어느 날 같은 잔잔한 이야기", **filters)
    }
    sentence = read(payload, output).interpretation["semanticQuery"]
    assert "어느 날" not in sentence and "잔잔한 이야기" in sentence  # 푼 표현만 지우고 나머지는 유지한다
    payload = follow(filters=filters, code=REFERENCE) | {"previousInterpretation": previous("어느 날", **filters)}
    assert (
        read(payload, output).interpretation["semanticQuery"] == interpret.DEFAULT_SEMANTIC
    )  # 남는 것이 없으면 기본 문장


def test_a_new_sentence_is_taken_when_the_request_changes_something():
    result = read(follow(), wire(detail_intent="change", semantic_query="잔잔하지만 반전이 있는 로맨스"))
    assert result.interpretation["semanticQuery"] == "잔잔하지만 반전이 있는 로맨스"
    assert result.changes == {"added": {"semanticQuery": "잔잔하지만 반전이 있는 로맨스"}}


def test_screen_runtime_copied_by_the_model_stays_a_screen_selection():
    # 옛 평가에서 후보가 틀린 유형: 화면에서 고른 시간을 문장이 말한 것처럼 옮겨 써서 출처가 달라졌다
    payload = follow(
        "코미디도", {"media": "movie", "genresAny": [53], "runtimeMax": 90}, conditions={"maxRuntimeMinutes": 100}
    )
    output = wire(detail_intent="change", set=[add("genres_any", "코미디"), put("runtime_max", "100")])
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMax"] == 100 and state["effectiveConditions"]["maxRuntimeMinutes"] == 100
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "SCREEN_SELECTION"
    assert state["conditionSources"]["filters.runtimeMax"] == "SCREEN_SELECTION"


def test_runtime_said_in_the_sentence_wins_over_the_screen_and_the_final_override_wins_over_both():
    payload = follow(filters={"media": "movie", "runtimeMax": 90}, conditions={"maxRuntimeMinutes": 100})
    output = wire(detail_intent="change", set=[put("runtime_max", "80")])
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMax"] == 80
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "CURRENT_TEXT"
    state = read(payload | {"finalOverrides": {"maxRuntimeMinutes": 70}}, output).interpretation
    assert state["filters"]["runtimeMax"] == 70
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "FINAL_OVERRIDE"


def test_released_runtime_removes_the_screen_value_too():
    payload = follow(filters={"media": "movie", "runtimeMax": 90}, conditions={"maxRuntimeMinutes": 100})
    state = read(payload, wire(detail_intent="release", release=[drop("runtime")])).interpretation
    assert "runtimeMax" not in state["filters"] and "maxRuntimeMinutes" not in state["effectiveConditions"]


# 상한 -------------------------------------------------------------------------------------------


def titles(count, start=0):
    return [f"작품 {n:03d}" for n in range(start, start + count)]


@pytest.mark.parametrize(("saved", "code"), [(98, EXCLUDE), (99, condition_notice.LIMIT_EXCEEDED)])
def test_saved_titles_plus_new_ones_pass_at_100_and_become_a_notice_at_101(real, saved, code):  # noqa: F811
    payload = follow("이 두 편도 제외", {"excludeTitles": titles(saved)})
    fakes, response = go(real, wire(detail_intent="change", set=[add("exclude_titles", "작품 A", "작품 B")]), payload)
    if code == condition_notice.LIMIT_EXCEEDED:
        data = assert_change_notice(fakes, response, payload, code)
        assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1"
    else:
        assert len(notice(response, code)["interpretation"]["filters"]["excludeTitles"]) == 100


def test_over_the_limit_without_the_switch_ends_with_502(real):  # noqa: F811
    payload = follow("두 편 더 제외", {"excludeTitles": titles(99)})
    output = wire(detail_intent="change", set=[add("exclude_titles", "작품 A", "작품 B")])
    assert go(real, output, payload, condition_limit_notice_enabled=False)[1].status_code == 502


def test_limits_are_measured_after_the_release(real):  # noqa: F811
    output = wire(
        detail_intent="release", release=[drop("exclude_titles")], set=[add("exclude_titles", *titles(100, 500))]
    )
    data = notice(go(real, output, follow("전부 빼고 이것들로", {"excludeTitles": titles(99)}))[1], EXCLUDE)
    assert len(data["interpretation"]["filters"]["excludeTitles"]) == 100


# 프롬프트와 모듈의 약속 -----------------------------------------------------------------------------


def test_prompt_lists_the_genres_and_the_schema_matches_the_marks():
    assert "{GENRES}" not in followup.system() and "다큐멘터리" in followup.system()
    assert "<변경 미적용>" not in followup.system()  # 그 요청은 이 프롬프트로 오지 않는다
    # 길이 상한은 두지 않는다
    properties = followup.RESPONSE_SCHEMA["properties"]
    assert properties["detail_intent"]["enum"] == list(revise.DETAIL_INTENTS)
    # 제외 칸 두 이름은 스위치가 켜졌을 때의 형식(`EXCLUSION_RESPONSE_SCHEMA`)에만 있다
    base_fields = [name for name in revise.ALL_FIELDS if name not in revise.EXCLUSION_FIELDS]
    assert properties["set"]["items"]["properties"]["field"]["enum"] == base_fields
    assert revise.WIRE_REF in properties["release"]["items"]["properties"]["field"]["enum"]
    assert set(followup.RESPONSE_SCHEMA["required"]) == set(wire())


def test_the_module_reads_the_user_sentence_only_to_build_the_model_input():
    # 사용자 문장을 낱말 규칙으로 읽지 않는다. 사용자 문장은 모델 입력을 만들 때와, 모델이 해제의 근거로 옮겨 적은
    # 구절이 문장에 있는지·인용 부호로 싼 구간 안에만 있는지 대조할 때(뜻은 보지 않는다)만 쓴다.
    # 제외 칸(이슈 #90)의 해제도 다른 칸과 같은 표시로 같은 대조를 받는다(L-267).
    # 줄거리 찾기를 떠나는 요청에서 모델이 이전 줄거리를 검색 문장으로 그대로 쓰면 사용자 문장을 통째로 검색
    # 문장으로 쓴다(L-307). 이때도 문장의 낱말을 읽어 뜻을 정하지 않는다
    source = inspect.getsource(followup)
    uses = [line for line in source.splitlines() if "request.query" in line]
    assert uses == [
        # 이전 인물·기준 작품을 이어 가는지 묻는 호출의 입력(이슈 #125). 이것도 모델 입력을 만드는 곳이다
        '    return f"{subject}\\n<이번 말>{request.query}</이번 말>"',
        '    lines = [f"<사용자 요청>{request.query}</사용자 요청>"]',
        '        parsed = own_words(parsed, request.query or "")',
        "    checked = quoted(parsed, request.query)",
        '        said = (request.query or "").strip()',
    ]
    # 정규식은 검색 문장(모델이 쓴 문장·이전 문장)에 남은 시간 표현을 지우는 한 곳에만 쓴다
    assert [line.strip() for line in source.splitlines() if " re." in line and "import" not in line] == [
        "RUNTIME_EXPRESSION = re.compile(",
        "def _minutes(match: re.Match) -> int:",
        "def drop(match: re.Match) -> str:",
    ]
    assert source.count("RUNTIME_EXPRESSION") == 2 and "import re" not in inspect.getsource(revise)


def test_turning_the_candidate_off_sends_every_request_to_the_current_path():
    assert Settings(_env_file=None).followup_marks_enabled is True  # 이 파일은 환경 변수로 켜 둔다
    assert followup.applies(RagRequest.model_validate(follow()), OFF) is False
    assert followup.applies(RagRequest.model_validate(follow(code=EXCLUDE, filters=TV_EXCLUDE)), OFF) is False


def test_the_switch_is_off_by_default_and_follow_ups_use_the_current_prompt(real, monkeypatch):  # noqa: F811
    monkeypatch.delenv("FOLLOWUP_MARKS_ENABLED", raising=False)
    assert Settings(_env_file=None).followup_marks_enabled is False
    # 꺼져 있으면 후속 요청도 지금 해석의 프롬프트·출력 형식으로 처리한다
    fakes, response = go(real, model_output(intent="refine", filters={"genres_any": ["로맨스"]}), follow())
    assert system_of(fakes) == interpret.SYSTEM
    assert response.status_code == 503  # 조건을 읽어 검색 단계까지 갔다(검색 스위치 꺼짐)


# 값이 새지 않는다 -----------------------------------------------------------


@pytest.mark.parametrize("key", ["runtimeMin", "runtimeMax"])
def test_a_zero_minute_bound_is_kept_and_noticed_again(real, key):  # noqa: F811
    # 0분도 값이다. 이름으로 바꿨다가 되돌리는 과정에서 버리면 TV 시간 안내 대신 검색으로 들어간다
    filters = {"media": "tv", key: 0}
    data = notice(go(real, wire(detail_intent="same_again"), follow("다른 거", filters, TV_RUNTIME))[1], TV_RUNTIME)
    assert data["interpretation"]["filters"] == filters


@pytest.mark.parametrize(
    "output", [wire(detail_intent="release", release=[drop("runtime")]), None], ids=["명시", "지시어"]
)
def test_a_zero_bound_only_in_the_public_conditions_can_be_released(output):
    output = output or wire(detail_intent="release", release=[REF])
    prev = interpretation(intent="refine", filters={"media": "tv"}, effectiveConditions={"maxRuntimeMinutes": 0})
    payload = body(query="시간은 풀어 줘", previousInterpretation=prev, previousConditionNoticeCode=TV_RUNTIME)
    state = read(payload, output).interpretation
    assert state["filters"] == {"media": "tv"} and state["effectiveConditions"] == {}
    assert condition_notice.first_code(state) is None


def test_genre_numbers_without_a_common_name_are_kept_when_untouched_or_partly_changed():
    odd = 99001  # 공통 장르 이름으로 되돌릴 수 없는 유효한(양의 정수) 번호
    assert interpret.genre_names([odd]) == []
    filters = {"genresAny": [odd, 10749], "genresNone": [odd]}
    kept = read(follow(filters=filters), wire(detail_intent="change", set=[put("media", "movie")]))
    assert kept.interpretation["filters"] == {**filters, "media": "movie"}
    added = read(follow(filters=filters), wire(detail_intent="change", set=[add("genres_any", "코미디")]))
    assert added.interpretation["filters"]["genresAny"] == sorted([odd, 10749, 35])
    assert added.interpretation["filters"]["genresNone"] == [odd]
    replaced = read(follow(filters=filters), wire(detail_intent="change", set=[put("genres_any", "코미디")]))
    assert replaced.interpretation["filters"]["genresAny"] == [35]  # 값을 통째로 바꾸면 이전 번호는 남지 않는다
    freed = read(follow(filters=filters), wire(detail_intent="release", release=[drop("genres")]))
    assert "genresAny" not in freed.interpretation["filters"] and "genresNone" not in freed.interpretation["filters"]


def test_all_of_genres_are_renumbered_when_the_media_changes():
    filters = {"media": "movie", "genresAll": [878, 28]}  # SF이면서 액션(영화 번호)
    result = read(follow(filters=filters), wire(detail_intent="change", set=[put("media", "series")]))
    assert result.interpretation["filters"] == {"media": "series", "genresAll": [10759, 10765]}


def test_releasing_a_runtime_chosen_only_on_the_screen_removes_it():
    payload = follow("시간 조건은 빼 줘", {"media": "movie"}, conditions={"maxRuntimeMinutes": 100})
    result = read(payload, wire(detail_intent="release", release=[drop("runtime")]))
    state = result.interpretation
    assert "runtimeMax" not in state["filters"] and "maxRuntimeMinutes" not in state["effectiveConditions"]
    assert result.changes == {"released": {"runtime_max": 100}} and result.mark_errors == []
    assert "effectiveConditions.maxRuntimeMinutes" not in state["conditionSources"]


def test_a_new_bound_wins_over_the_conflicting_previous_bound_and_the_final_override_over_both():
    payload = follow("100분 넘는 걸로", {"media": "movie", "runtimeMax": 90})
    output = wire(detail_intent="change", set=[put("runtime_min", "100")])
    state = read(payload, output).interpretation
    assert state["filters"] == {"media": "movie", "runtimeMin": 100}
    assert state["effectiveConditions"] == {"minRuntimeMinutes": 100}
    assert state["conditionSources"]["filters.runtimeMin"] == "CURRENT_TEXT"
    state = read(payload | {"finalOverrides": {"maxRuntimeMinutes": 95}}, output).interpretation
    assert state["filters"] == {"media": "movie", "runtimeMax": 95}  # 최종 수정이 현재 문장보다 우선한다
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "FINAL_OVERRIDE"


def test_a_new_year_bound_wins_over_the_conflicting_previous_bound():
    result = read(
        follow(filters={"releaseYearMax": 2000}), wire(detail_intent="change", set=[put("release_year_min", "2010")])
    )
    assert result.interpretation["filters"] == {"releaseYearMin": 2010}
    assert result.changes == {"released": {"release_year_max": 2000}, "added": {"release_year_min": 2010}}


WATCHED = ["00000000-0000-7000-8000-000000000901"]


def held_restart():
    """새로 시작이라는 표시와 지시어 해제가 함께 있어 뜻이 정해지지 않는 출력."""
    return wire(
        intent="recommend",
        detail_intent="restart",
        release=[REF],
        set=[add("genres_any", "액션")],
    )


def test_a_held_restart_keeps_the_previous_public_conditions_and_the_watched_exclusion():
    prev = interpretation(
        intent="refine",
        filters=ROMANCE,
        effectiveConditions={"genreIds": [GENRES[0]], "excludeWatched": True},
        conditionSources={"effectiveConditions.genreIds": "SCREEN_SELECTION"},
    )
    payload = body(query="다시", previousInterpretation=prev, watchedContentIds=WATCHED)
    result = read(payload, held_restart())
    state = result.interpretation
    assert result.mark_errors and state["intent"] == "refine" and state["filters"] == ROMANCE
    assert state["effectiveConditions"] == {"genreIds": [GENRES[0]], "excludeWatched": True}
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.excluded_ids == WATCHED  # 보류한 요청이 시청 제외를 잃지 않는다
    assert result.explicit == frozenset() and spec.genre_explicit is False and spec.era_explicit is False


def test_a_real_restart_keeps_the_public_conditions_but_drops_the_previous_runtime():
    # 지금 해석과 같다: 화면에서 골라 둔 공개 조건(시청 제외 등)은 이어가고, 이전 문장에서 온 조건과 시간은 버린다
    prev = interpretation(
        intent="refine",
        filters={"media": "movie", "runtimeMax": 90, "genresAny": [10749]},
        effectiveConditions={"excludeWatched": True, "maxRuntimeMinutes": 90},
    )
    payload = body(query="처음부터 액션으로", previousInterpretation=prev, watchedContentIds=WATCHED)
    output = wire(intent="recommend", detail_intent="restart", set=[add("genres_any", "액션")], semantic_query="액션")
    result = read(payload, output)
    assert result.interpretation["filters"] == {"genresAny": [28, 10759]}
    assert result.interpretation["effectiveConditions"] == {"excludeWatched": True}
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).excluded_ids == WATCHED


def test_a_held_change_does_not_count_its_genres_as_said():
    # '같은 조건 다시'라면서 다른 장르를 표시: 보류한다. 필터가 그대로이므로 장르를 말한 것으로 세지 않는다
    result = read(follow(), wire(detail_intent="same_again", set=[put("genres_any", "코미디")]))
    assert result.mark_errors and result.interpretation["filters"] == ROMANCE and result.explicit == frozenset()
    assert retrieval.build_spec(RagRequest.model_validate(follow()), result).genre_explicit is False


def with_sentence(sentence, **filters):
    return follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}


def test_a_released_genre_is_removed_from_the_search_sentence_even_if_the_model_kept_it():
    payload = with_sentence("비 오는 밤의 스릴러 같은 로맨스", genresAny=[10749, 53])
    output = wire(
        detail_intent="release",
        release=[drop("genres_any", "스릴러")],
        semantic_query="비 오는 밤의 스릴러 같은 로맨스",
    )
    sentence = read(payload, output).interpretation["semanticQuery"]
    assert "스릴러" not in sentence and "로맨스" in sentence and "비 오는 밤" in sentence


def test_a_name_released_from_one_condition_but_kept_in_another_stays_in_the_sentence():
    payload = with_sentence(
        "어느 날 같은 잔잔한 이야기", referenceTitles=["어느 날"], excludeTitles=["어느 날", "그날"]
    )
    payload["previousConditionNoticeCode"] = REFERENCE
    output = wire(
        detail_intent="release",
        release=[drop("exclude_titles", "어느 날")],
        semantic_query="어느 날 같은 잔잔한 이야기",
    )
    state = read(payload, output).interpretation
    assert state["filters"] == {"referenceTitles": ["어느 날"], "excludeTitles": ["그날"]}
    assert state["semanticQuery"] == "어느 날 같은 잔잔한 이야기"  # 기준 작품으로 남은 이름은 지우지 않는다


def test_a_held_restart_keeps_the_previous_runtime_and_genres_even_if_it_marked_a_whole_release():
    # 보류는 이번 변경 전체에 적용된다: 새로 시작이라는 표시도, 통째로 풀라는 표시도 조건을 바꾸지 못한다
    filters = {"media": "movie", "runtimeMax": 90, "genresAny": [10749]}
    output = wire(
        intent="recommend",
        detail_intent="restart",
        release=[drop("genres"), REF],  # 가리킬 안내가 없는 지시어 해제가 섞여 어긋난 표시
        set=[add("genres_any", "액션")],
    )
    result = read(follow("다시", filters), output)
    assert result.mark_errors and result.interpretation["filters"] == filters
    assert result.interpretation["effectiveConditions"] == {"maxRuntimeMinutes": 90}
    assert result.interpretation["conditionSources"]["filters.runtimeMax"] == "PREVIOUS_INTERPRETATION"


def test_an_untouched_value_that_would_not_survive_rewriting_is_kept():
    # 값 정리(clean)는 올해보다 뒤의 연도 상한을 버린다. 이번 문장이 건드리지 않은 이전 값은 정리에 다시 넣지 않는다
    filters = {"releaseYearMax": 2099, "genresAny": [10749]}
    result = read(follow(filters=filters), wire(detail_intent="change", set=[put("media", "movie")]))
    assert result.interpretation["filters"] == {**filters, "media": "movie"}


# 값이 새지 않는다(반례 더하기) --------------------------------------------------------------------


@pytest.mark.parametrize("op", ["add", "replace"])
def test_releasing_all_genres_and_setting_a_new_one_keeps_the_new_one(op):
    # 해제가 먼저 적용되고 그 뒤 set이 적용된다. 통째로 푼 뒤 새로 정한 값까지 버리지 않는다
    output = wire(detail_intent="release", release=[drop("genres")], set=[put("genres_any", "코미디", op=op)])
    result = read(follow(filters={"genresAny": [10749, 53], "genresNone": [27]}), output)
    assert result.interpretation["filters"] == {"genresAny": [35]}
    assert result.interpretation["conditionSources"]["filters.genresAny"] == "CURRENT_TEXT"


def test_replacing_a_genre_that_has_no_common_name_drops_it():
    # 이전 값이 이름 없는 번호뿐이면 변경 기록에는 '더함'으로 남지만, 통째로 바꾸라는 표시이므로 이전 번호를 버린다
    result = read(
        follow(filters={"genresAny": [99001]}), wire(detail_intent="change", set=[put("genres_any", "코미디")])
    )
    assert result.interpretation["filters"] == {"genresAny": [35]}
    added = read(
        follow(filters={"genresAny": [99001]}), wire(detail_intent="change", set=[add("genres_any", "코미디")])
    )
    assert added.interpretation["filters"] == {"genresAny": [35, 99001]}  # 더하는 표시는 이전 번호를 남긴다


COMEDY, DRAMA = GENRES[0], GENRES[1]
SCREEN_LABELS = {"genres": {COMEDY: "코미디", DRAMA: "드라마"}}


def public_genres(state):
    return state["effectiveConditions"].get("genreIds")


@pytest.mark.parametrize("where", ["previous", "screen"])
def test_a_genre_that_only_the_public_conditions_hold_is_released_too(where):
    # 이전 필터에는 없고 이전 공개 조건이나 이번 화면에만 있는 장르도, 풀라고 했으면 검색 조건에서 빠져야 한다
    prev = interpretation(
        intent="refine",
        filters={"excludeTitles": ["어느 날"]},
        effectiveConditions={"genreIds": [COMEDY, DRAMA]} if where == "previous" else {},
    )
    payload = body(query="코미디는 빼 줘", previousInterpretation=prev, previousConditionNoticeCode=EXCLUDE)
    if where == "screen":
        payload["conditions"] = {"genreIds": [COMEDY, DRAMA]}
    output = wire(detail_intent="release", release=[drop("selected_genres", "코미디")])
    result = read(payload, output, SCREEN_LABELS)
    assert public_genres(result.interpretation) == [DRAMA]
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.conditions["genreIds"] == [DRAMA]
    assert result.interpretation["filters"] == {"excludeTitles": ["어느 날"]}  # 안내한 조건은 그대로다


def test_releasing_all_genres_clears_the_public_genres_and_a_final_override_keeps_its_own():
    prev = interpretation(intent="refine", filters=ROMANCE, effectiveConditions={"genreIds": [COMEDY, DRAMA]})
    payload = body(query="장르는 다 풀어 줘", previousInterpretation=prev)
    output = wire(detail_intent="release", release=[drop("genres")])
    state = read(payload, output, SCREEN_LABELS).interpretation
    assert state["filters"] == {} and public_genres(state) is None
    state = read(payload | {"finalOverrides": {"genreIds": [COMEDY]}}, output, SCREEN_LABELS).interpretation
    assert public_genres(state) == [COMEDY]  # 최종 수정이 확정한 장르는 남는다
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "FINAL_OVERRIDE"


def test_releasing_an_excluded_genre_does_not_touch_the_public_genres():
    prev = interpretation(intent="refine", filters={"genresNone": [35]}, effectiveConditions={"genreIds": [COMEDY]})
    payload = body(query="코미디 빼라는 건 취소", previousInterpretation=prev)
    state = read(
        payload, wire(detail_intent="release", release=[drop("genres_none", "코미디")]), SCREEN_LABELS
    ).interpretation
    assert state["filters"] == {} and public_genres(state) == [COMEDY]


def held_runtime():
    """'같은 조건 다시'라면서 시간을 바꾸는, 뜻이 정해지지 않는 출력."""
    return wire(detail_intent="same_again", set=[put("runtime_max", "60"), put("genres_any", "코미디")])


def test_a_held_change_does_not_touch_values_or_sources():
    filters = {"media": "movie", "runtimeMax": 90, "genresAny": [10749]}
    state = read(follow(filters=filters), held_runtime()).interpretation
    assert state["filters"] == filters and state["effectiveConditions"] == {"maxRuntimeMinutes": 90}
    sources = state["conditionSources"]
    assert sources["filters.runtimeMax"] == "PREVIOUS_INTERPRETATION"
    assert sources["effectiveConditions.maxRuntimeMinutes"] == "PREVIOUS_INTERPRETATION"
    assert sources["filters.genresAny"] == "PREVIOUS_INTERPRETATION"


def test_a_held_change_keeps_the_public_runtime_when_it_differs_from_the_filter():
    # 이전 상태의 필터(90분)와 공개 조건(120분)이 다르게 들어와도, 보류한 표시가 공개 조건을 바꾸지 않는다
    prev = interpretation(
        intent="refine", filters={"media": "movie", "runtimeMax": 90}, effectiveConditions={"maxRuntimeMinutes": 120}
    )
    payload = body(query="다시", previousInterpretation=prev)
    state = read(payload, held_runtime()).interpretation
    assert state["effectiveConditions"] == {"maxRuntimeMinutes": 120}
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "PREVIOUS_INTERPRETATION"


def test_a_held_change_still_merges_the_screen_and_the_final_override():
    payload = follow(filters={"media": "movie", "runtimeMax": 90}, conditions={"maxRuntimeMinutes": 100})
    state = read(payload, held_runtime()).interpretation
    assert state["effectiveConditions"] == {"maxRuntimeMinutes": 100}
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "SCREEN_SELECTION"
    state = read(payload | {"finalOverrides": {"maxRuntimeMinutes": 70}}, held_runtime()).interpretation
    assert state["filters"]["runtimeMax"] == 70
    assert state["conditionSources"]["filters.runtimeMax"] == "FINAL_OVERRIDE"


@pytest.mark.parametrize(
    ("minutes", "sentence", "expected"),
    [
        (75, "75분 이내의 가족 이야기", "가족 이야기"),
        (150, "두 시간 반 안쪽으로 끝나는 가족 이야기", "끝나는 가족 이야기"),
        (90, "1시간 30분 넘지 않는 잔잔한 예능", "잔잔한 예능"),
        (120, "2시간짜리 모험 이야기", "모험 이야기"),
        (75, "가족 이야기", "가족 이야기"),
        # 푼 값(75분)의 표현만 지운다. 줄거리의 다른 시간과 시간 표현이 아닌 낱말은 그대로다
        (75, "75분 이내의 5분 뒤 미래가 보이는 가족 이야기", "5분 뒤 미래가 보이는 가족 이야기"),
        (75, "75분 이내의 불안한 시간 여행 이야기", "불안한 시간 여행 이야기"),
        (60, "한 시간 안쪽의 불안한 시간 여행 이야기", "불안한 시간 여행 이야기"),
        (120, "2시간 반 넘는 대작 같은 2시간 이내의 스릴러", "2시간 반 넘는 대작 같은 스릴러"),
        (75, "175분 대작 같은 75분 이내 이야기", "175분 대작 같은 이야기"),
        # 같은 숫자여도 제한을 뜻하는 말이 없는 시간은 줄거리다
        (75, "75분 이내의 75분 뒤 문이 열리는 이야기", "75분 뒤 문이 열리는 이야기"),
        (75, "75분 동안 벌어지는 75분짜리 소동극", "75분 동안 벌어지는 소동극"),
        (120, "두 시간 분량의 두 시간 전 사건 이야기", "두 시간 전 사건 이야기"),
        # 최대를 푼 요청은 같은 값의 "이상" 표현을 지우지 않는다
        (90, "90분 이상 이어지는 추격과 90분 이하 길이", "90분 이상 이어지는 추격과 길이"),
        (3, "3분기 실적 발표 뒤 3분 이내로 끝나는 이야기", "3분기 실적 발표 뒤 끝나는 이야기"),
        (30, "10~30분 사이를 오가는 30분 이내 이야기", "10~30분 사이를 오가는 이야기"),
    ],
)
def test_a_released_runtime_is_removed_from_the_search_sentence(real, minutes, sentence, expected):  # noqa: F811
    filters = {"media": "tv", "runtimeMax": minutes}
    payload = follow("시간 제한은 풀어 줘", filters, TV_RUNTIME) | {
        "previousInterpretation": previous(sentence, **filters)
    }
    output = wire(detail_intent="release", release=[drop("runtime")], semantic_query=sentence)
    result = read(payload, output)
    assert result.interpretation["semanticQuery"] == expected
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == expected
    # 모델이 문장을 비워도 이전 문장을 같은 방식으로 정리해 쓴다
    assert read(payload, {**output, "semantic_query": ""}).interpretation["semanticQuery"] == expected


def test_a_runtime_expression_stays_while_a_runtime_bound_remains():
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    sentence = "두 시간 이내의 가족 이야기"
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="release", release=[drop("runtime_min")], semantic_query=sentence)
    assert read(payload, output).interpretation["semanticQuery"] == sentence  # 최대 시간은 남아 있다


def test_releasing_one_runtime_bound_removes_only_its_expression():
    # 1~2시간에서 최대만 풀면 "2시간 이내"는 지우고 남은 최소의 표현은 둔다
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    sentence = "1시간 이상 2시간 이내의 가족 이야기"
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="release", release=[drop("runtime_max")], semantic_query=sentence)
    state = read(payload, output).interpretation
    assert state["semanticQuery"] == "1시간 이상 가족 이야기" and state["filters"]["runtimeMin"] == 60
    assert "runtimeMax" not in state["filters"]


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("1~2시간 분량의 가족 이야기", "가족 이야기"),
        ("60~120분 사이의 가족 이야기", "가족 이야기"),
        ("1시간에서 2시간짜리 가족 이야기", "가족 이야기"),
        ("1~3시간 분량의 1~2분기 가족 이야기", "1~3시간 분량의 1~2분기 가족 이야기"),
    ],
)
def test_releasing_both_runtime_bounds_removes_a_range_expression(real, sentence, expected):  # noqa: F811
    # 범위로 쓴 길이는 양쪽 경계를 모두 풀었을 때 지운다. 검색 인자까지 확인한다
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="release", release=[drop("runtime")], semantic_query=sentence)
    result = read(payload, output)
    assert result.interpretation["semanticQuery"] == expected
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == expected


@pytest.mark.parametrize(
    ("sentence", "side", "expected"),
    [
        # 풀린 쪽의 값만 지우고 남은 경계는 단독 표현으로 둔다(공통 스키마 5.1절 "같은 표현만")
        ("60~120분 사이의 가족 이야기", "runtime_max", "60분 이상의 가족 이야기"),
        ("60~120분 사이의 가족 이야기", "runtime_min", "120분 이내의 가족 이야기"),
        ("1~2시간 분량의 가족 이야기", "runtime_max", "1시간 이상의 가족 이야기"),
        ("1시간에서 2시간짜리 가족 이야기", "runtime_min", "2시간 이내 가족 이야기"),
        # 조건과 값이 다른 범위는 줄거리일 수 있으므로 그대로 둔다
        ("1~3시간 분량의 1~2분기 가족 이야기", "runtime_max", "1~3시간 분량의 1~2분기 가족 이야기"),
        ("30~120분 사이의 가족 이야기", "runtime_max", "30~120분 사이의 가족 이야기"),
    ],
)
@pytest.mark.parametrize("echoed", [True, False])
def test_releasing_one_runtime_bound_leaves_the_other_as_a_single_expression(sentence, side, expected, echoed):
    # 모델이 이전 범위를 다시 썼을 때와 문장을 비워 이전 문장을 쓸 때 모두, 검색 인자까지 확인한다
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="release", release=[drop(side)], semantic_query=sentence if echoed else "")
    result = read(payload, output)
    kept = "runtimeMin" if side == "runtime_max" else "runtimeMax"
    assert {key for key in result.interpretation["filters"] if key.startswith("runtime")} == {kept}
    assert result.interpretation["semanticQuery"] == expected
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == expected


@pytest.mark.parametrize(
    ("before", "mark", "after"),
    [
        # 범위의 작은 값(60)이 새 최대와 값만 같다: "60분 이상"을 만들면 실제 조건(최대 60분)과 반대다
        ({"runtimeMax": 120}, put("runtime_max", "60"), {"runtimeMax": 60}),
        # 범위의 큰 값(120)이 새 최소와 값만 같다: "120분 이내"를 만들면 실제 조건(최소 120분)과 반대다
        ({"runtimeMin": 60}, put("runtime_min", "120"), {"runtimeMin": 120}),
    ],
)
@pytest.mark.parametrize("echoed", [True, False])
def test_a_range_expression_never_turns_into_a_bound_of_the_opposite_direction(before, mark, after, echoed):
    sentence = "60~120분 사이의 가족 이야기"
    filters = {"media": "movie", **before}
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="change", set=[mark], semantic_query=sentence if echoed else "")
    result = read(payload, output)
    state = result.interpretation
    assert {key: value for key, value in state["filters"].items() if key.startswith("runtime")} == after
    assert "이상" not in state["semanticQuery"] and "이내" not in state["semanticQuery"]
    assert state["semanticQuery"] == sentence
    assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == sentence


def test_a_range_of_the_previous_bounds_keeps_only_what_is_still_in_effect():
    # 이전 조건(60~120분)을 적은 범위에서 최소를 풀고 최종 수정이 최대를 90분으로 바꾸면, 범위의 두 값 모두 지금
    # 조건이 아니다. 검색 문장에 옛 범위가 남지 않고, 문장에 없던 90분을 새로 쓰지도 않는다
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    sentence = "60~120분 사이의 가족 이야기"
    payload = follow(filters=filters, finalOverrides={"maxRuntimeMinutes": 90})
    payload["previousInterpretation"] = previous(sentence, **filters)
    for said_again in (sentence, ""):
        output = wire(detail_intent="release", release=[drop("runtime_min")], semantic_query=said_again)
        result = read(payload, output)
        state = result.interpretation
        assert {key: value for key, value in state["filters"].items() if key.startswith("runtime")} == {
            "runtimeMax": 90
        }
        assert state["semanticQuery"] == "가족 이야기"
        assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == "가족 이야기"


RANGE = "60~120분 사이의 가족 이야기"
# (이전 문장, 범위가 어떤 말인가, 범위 자리에 남는 표현 뒤의 조사)
RANGE_SENTENCES = {
    "뜻이 갈림": ("{} 가족 이야기", "60~120분 사이의", "의"),
    "뒤따르는 말 없음": ("{} 가족 이야기", "60~120분", ""),
    "길이·짜리": ("{} 가족 이야기", "60~120분짜리", ""),
    "길이·분량": ("{} 가족 이야기", "60~120분 분량의", "의"),
    "길이·시간 단위": ("{} 가족 이야기", "1~2시간 길이의", "의"),
    "사건·사이에": ("사건이 {} 벌어지는 가족 이야기", "60~120분 사이에", None),
    "사건·사이를": ("{} 오가는 가족 이야기", "60~120분 사이를", None),
}
RANGE_MARKS = {
    "최소 해제": dict(detail_intent="release", release=[drop("runtime_min")]),
    "최대 해제": dict(detail_intent="release", release=[drop("runtime_max")]),
    "둘 다 해제": dict(detail_intent="release", release=[drop("runtime")]),
    "최소 30": dict(detail_intent="change", set=[put("runtime_min", "30")]),
    "최소 120": dict(detail_intent="change", set=[put("runtime_min", "120")]),
    "최대 90": dict(detail_intent="change", set=[put("runtime_max", "90")]),
    "최대 60": dict(detail_intent="change", set=[put("runtime_max", "60")]),
    "최소 해제·최대 90": dict(detail_intent="release", release=[drop("runtime_min")], set=[put("runtime_max", "90")]),
    "최대 해제·최소 30": dict(detail_intent="release", release=[drop("runtime_max")], set=[put("runtime_min", "30")]),
}
RANGE_BEFORE = [
    {},
    {"runtimeMin": 60},
    {"runtimeMax": 120},
    {"runtimeMin": 60, "runtimeMax": 120},
    {"runtimeMin": 60, "runtimeMax": 150},  # 한쪽 값이 범위와 다르다
]
RANGE_OUTSIDE = [
    {},
    {"finalOverrides": {"maxRuntimeMinutes": 90}},
    {"finalOverrides": {"minRuntimeMinutes": 30}},
    {"finalOverrides": {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 120}},
    {"conditions": {"maxRuntimeMinutes": 100}},
    {"conditions": {"minRuntimeMinutes": 60}},
]


@pytest.mark.parametrize("kind", list(RANGE_SENTENCES))
@pytest.mark.parametrize("name", list(RANGE_MARKS))
def test_time_expressions_left_in_the_search_sentence_agree_with_the_final_bounds(kind, name):
    """범위 표현이 있는 이전 문장에 시간 변경·해제·화면 값·최종 수정을 섞은 모든 조합에서 지키는 성질.

    1. 사건의 시간을 말하는 범위는 언제나 그대로다.
    2. 이전 조건을 적은 범위(길이를 말한 범위는 이전에 없던 쪽을 따지지 않고, 뜻이 갈리는 범위는 양쪽 다 같아야
       한다)에서 이번 문장이 한쪽이라도 없앴으면, 지금도 같은 방향의 경계인 값만 단독 표현으로 남는다.
    3. 그 밖에는 범위 표현을 건드리지 않는다. 새로 생긴 표현은 최종 조건과 값·방향이 같다.
    """
    template, written_as, particle = RANGE_SENTENCES[kind]
    before_sentence = template.format(written_as)
    low_text, high_text = ("1시간", "2시간") if "시간" in written_as else ("60분", "120분")
    for before in RANGE_BEFORE:
        for outside in RANGE_OUTSIDE:
            for echoed in (True, False):
                filters = {"media": "movie", **before}
                payload = follow(filters=filters, **outside)
                payload["previousInterpretation"] = previous(before_sentence, **filters)
                output = wire(**RANGE_MARKS[name], semantic_query=before_sentence if echoed else "")
                result = read(payload, output)
                case = (kind, name, before, outside, echoed)
                state = result.interpretation
                sentence = state["semanticQuery"]
                assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == sentence, case
                assert not result.mark_errors, case
                low, high = state["filters"].get("runtimeMin"), state["filters"].get("runtimeMax")
                screen = outside.get("conditions", {})
                was_min = {before.get("runtimeMin"), screen.get("minRuntimeMinutes")} - {None}
                was_max = {before.get("runtimeMax"), screen.get("maxRuntimeMinutes")} - {None}
                released = result.changes.get("released", {})
                gone_min = (
                    ("runtime_min" in released or "runtime_min" in result.explicit) and 60 in was_min and low != 60
                )
                gone_max = (
                    ("runtime_max" in released or "runtime_max" in result.explicit) and 120 in was_max and high != 120
                )
                if kind.startswith("길이"):
                    written = (60 in was_min or not was_min) and (120 in was_max or not was_max)
                else:
                    written = 60 in was_min and 120 in was_max
                if particle is None or not written or not (gone_min or gone_max):
                    assert sentence == before_sentence, case
                elif low == 60 and high != 120:
                    assert sentence == template.format(f"{low_text} 이상{particle}"), case
                elif high == 120 and low != 60:
                    assert sentence == template.format(f"{high_text} 이내{particle}"), case
                else:
                    assert sentence == "가족 이야기", case


@pytest.mark.parametrize(
    ("before", "sentence", "marks", "final", "expected"),
    [
        # 작품의 길이를 말한 범위: 이전 조건이 최대뿐이어도 그 조건을 적은 것이다
        ({"runtimeMax": 120}, "60~120분짜리 가족 이야기", [drop("runtime_max")], {}, "가족 이야기"),
        ({"runtimeMax": 120}, "60~120분 분량의 가족 이야기", [drop("runtime_max")], {}, "가족 이야기"),
        # 사건의 시간을 말한 범위: 숫자가 두 경계와 같아도 내용이다
        (
            {"runtimeMin": 60, "runtimeMax": 120},
            "사건이 60~120분 사이에 벌어지는 가족 이야기",
            [drop("runtime_min")],
            {"maxRuntimeMinutes": 90},
            "사건이 60~120분 사이에 벌어지는 가족 이야기",
        ),
        # 뜻이 갈리는 범위: 이전 조건이 최대뿐이면 그대로 둔다
        ({"runtimeMax": 120}, "60~120분 사이의 가족 이야기", [drop("runtime_max")], {}, "60~120분 사이의 가족 이야기"),
    ],
)
def test_a_range_is_read_by_the_words_around_it(before, sentence, marks, final, expected):
    filters = {"media": "movie", **before}
    payload = follow(filters=filters, finalOverrides=final) | {"previousInterpretation": previous(sentence, **filters)}
    for said_again in (sentence, ""):
        result = read(payload, wire(detail_intent="release", release=marks, semantic_query=said_again))
        assert result.interpretation["semanticQuery"] == expected
        assert retrieval.build_spec(RagRequest.model_validate(payload), result).query == expected


def test_a_changed_runtime_bound_drops_only_its_side_of_a_range_expression():
    # 상한을 120분에서 90분으로 바꾸면 범위의 120분만 사라지고 남은 하한 60분은 단독 표현으로 남는다
    filters = {"media": "movie", "runtimeMin": 60, "runtimeMax": 120}
    sentence = "60~120분 사이의 가족 이야기"
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="change", set=[put("runtime_max", "90")], semantic_query=sentence)
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMin"] == 60 and state["filters"]["runtimeMax"] == 90
    assert state["semanticQuery"] == "60분 이상의 가족 이야기"


def split_runtime(sentence="120분 이내의 가족 이야기", **changes):
    """이전 필터(90분)와 이전 공개 조건(120분)이 다른 상태. 효력이 있던 값은 공개 조건의 120분이다."""
    prev = interpretation(
        intent="refine",
        filters={"media": "tv", "runtimeMax": 90},
        effectiveConditions={"maxRuntimeMinutes": 120},
        semanticQuery=sentence,
    )
    return body(query="다음", previousInterpretation=prev, previousConditionNoticeCode=TV_RUNTIME, **changes)


def test_the_model_the_check_and_the_merge_read_the_same_previous_runtime():
    # 모델 입력, 표시의 대상 판정, 병합이 같은 이전 시간 경계(효력이 있던 120분)를 읽는다
    request = RagRequest.model_validate(split_runtime())
    assert '"runtime_max":120' in followup.user_input(request, {})
    assert followup.previous_runtime(request.previousInterpretation) == {"runtime_max": 120}
    assert followup.lower_view(request, request.previousInterpretation, {})["runtime_max"] == 120


@pytest.mark.parametrize("release", [drop("runtime_max", "120"), drop("runtime_max"), drop("runtime")])
def test_releasing_the_effective_previous_runtime_by_value_ends_the_notice(real, release):  # noqa: F811
    output = wire(detail_intent="release", release=[release], semantic_query="120분 이내의 가족 이야기")
    result = read(split_runtime(), output)
    state = result.interpretation
    assert "runtimeMax" not in state["filters"] and state["effectiveConditions"] == {}
    assert state["semanticQuery"] == "가족 이야기"  # 필터와 공개 조건이 달라도 효력이 있던 값의 표현을 지운다
    _, response = go(real, output, split_runtime())
    assert response.status_code == 503  # 안내를 반복하지 않고 검색 단계로 간다(검색 스위치는 꺼져 있다)


def test_releasing_a_runtime_value_that_is_not_in_effect_changes_nothing(real):  # noqa: F811
    output = wire(detail_intent="release", release=[drop("runtime_max", "45")])
    result = read(split_runtime(), output)
    assert result.changes == {} and result.interpretation["effectiveConditions"] == {"maxRuntimeMinutes": 120}
    _, response = go(real, output, split_runtime())
    assert response.status_code == 200 and response.json()["messageCode"] == TV_RUNTIME


def test_releasing_the_screen_runtime_by_value_removes_the_previous_one_too():
    # 문장의 해제는 화면 선택보다 우선한다. 화면에서 고른 값을 집어 풀어도 시간 경계 자체가 풀린다
    payload = follow(filters={"media": "movie", "runtimeMax": 75}, conditions={"maxRuntimeMinutes": 90})
    state = read(payload, wire(detail_intent="release", release=[drop("runtime_max", "90")])).interpretation
    assert "runtimeMax" not in state["filters"] and state["effectiveConditions"] == {}


def test_releasing_a_previous_runtime_value_that_the_screen_already_replaced_changes_nothing():
    # 이전 75분은 이번 화면의 90분에 덮여 효력이 없다. 그 값을 집어 풀어도 화면에서 고른 90분은 남는다
    payload = follow(filters={"media": "movie", "runtimeMax": 75}, conditions={"maxRuntimeMinutes": 90})
    result = read(payload, wire(detail_intent="release", release=[drop("runtime_max", "75")]))
    assert result.changes == {} and result.interpretation["effectiveConditions"] == {"maxRuntimeMinutes": 90}
    assert result.interpretation["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "SCREEN_SELECTION"


def test_same_again_that_really_changes_a_value_is_still_held():
    # 이전 조건만 놓고 봐도 값이 바뀌는 '같은 조건 다시'는 뜻이 정해지지 않는다. 화면 값이 있어도 보류한다
    payload = follow(filters={"media": "movie", "runtimeMax": 75}, conditions={"maxRuntimeMinutes": 90})
    result = read(payload, wire(detail_intent="same_again", set=[put("runtime_max", "60")]))
    assert result.mark_errors and result.interpretation["effectiveConditions"] == {"maxRuntimeMinutes": 90}
    both = wire(detail_intent="same_again", set=[put("runtime_max", "75"), put("genres_any", "코미디")])
    assert read(payload, both).mark_errors  # 시간은 재명시여도 장르를 바꾼다


@pytest.mark.parametrize("detail", ["same_again", "change"])
def test_saying_the_previous_runtime_again_wins_over_a_different_screen_value(real, detail):  # noqa: F811
    # 이전 75분, 이번 화면 90분, 문장이 75분을 다시 말함. 세부 의도 이름과 무관하게 문장의 값이 이긴다
    filters = {"media": "tv", "runtimeMax": 75}
    payload = follow("75분 이내로", filters, TV_RUNTIME, conditions={"maxRuntimeMinutes": 90})
    output = wire(detail_intent=detail, set=[put("runtime_max", "75")])
    result = read(payload, output)
    state = result.interpretation
    assert not result.mark_errors and state["filters"]["runtimeMax"] == 75
    assert state["effectiveConditions"] == {"maxRuntimeMinutes": 75}
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "CURRENT_TEXT"
    _, response = go(real, output, payload)
    assert response.status_code == 200
    assert response.json()["interpretation"]["effectiveConditions"] == {"maxRuntimeMinutes": 75}


def test_a_screen_only_runtime_can_still_be_released_and_restated():
    payload = follow(filters={"media": "movie"}, conditions={"maxRuntimeMinutes": 90})
    state = read(payload, wire(detail_intent="release", release=[drop("runtime")])).interpretation
    assert state["effectiveConditions"] == {}
    state = read(payload, wire(detail_intent="same_again", set=[put("runtime_max", "90")])).interpretation
    assert state["conditionSources"]["effectiveConditions.maxRuntimeMinutes"] == "SCREEN_SELECTION"


@pytest.mark.parametrize(
    ("filters", "sentence", "expected"),
    [
        # 최소를 풀었으면 같은 값의 "이내" 표현은 지우지 않는다
        (
            {"runtimeMin": 60, "runtimeMax": 120},
            "60분 이내로 끝나는 사건을 다룬 60분 이상 영화",
            "60분 이내로 끝나는 사건을 다룬 영화",
        ),
        # 방향이 없는 표현은 남은 경계에 같은 값이 있으면 지우지 않는다
        ({"runtimeMin": 90, "runtimeMax": 90}, "90분짜리 영화", "90분짜리 영화"),
        ({"runtimeMin": 90}, "90분짜리 영화", "영화"),
        # 낱말의 일부인 '한 시간'은 제한을 뜻하는 말이 붙어도 시간 표현이 아니다
        ({"runtimeMin": 60}, "불안한 시간 이상의 긴장, 한 시간 이상 영화", "불안한 시간 이상의 긴장, 영화"),
    ],
)
def test_releasing_the_minimum_runtime_removes_only_matching_expressions(filters, sentence, expected):
    filters = {"media": "movie", **filters}
    payload = follow(filters=filters) | {"previousInterpretation": previous(sentence, **filters)}
    output = wire(detail_intent="release", release=[drop("runtime_min")], semantic_query=sentence)
    assert read(payload, output).interpretation["semanticQuery"] == expected


def test_a_runtime_that_the_final_override_keeps_stays_in_the_search_sentence():
    # 문장이 시간을 풀어도 최종 수정이 같은 값을 다시 정하면 그 값은 남는다. 표현도 지우지 않는다
    filters = {"media": "movie", "runtimeMax": 75}
    sentence = "75분 이내의 가족 이야기"
    payload = follow(filters=filters, finalOverrides={"maxRuntimeMinutes": 75}) | {
        "previousInterpretation": previous(sentence, **filters)
    }
    output = wire(detail_intent="release", release=[drop("runtime")], semantic_query=sentence)
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMax"] == 75 and state["semanticQuery"] == sentence
    # 최종 수정이 다른 값을 정하면 푼 이전 값의 표현은 지운다
    state = read(payload | {"finalOverrides": {"maxRuntimeMinutes": 100}}, output).interpretation
    assert state["filters"]["runtimeMax"] == 100 and state["semanticQuery"] == "가족 이야기"


def test_a_runtime_this_sentence_did_not_touch_keeps_its_expression():
    # 코드가 문장에서 지우는 것은 이번 문장이 풀거나 바꾼 값의 표현뿐이다. 최종 수정만 바꾼 시간의 표현은 그대로다
    filters = {"media": "movie", "runtimeMax": 75, "genresAny": [53]}
    sentence = "75분 이내의 스릴러 같은 가족 이야기"
    payload = follow(filters=filters, finalOverrides={"maxRuntimeMinutes": 100}) | {
        "previousInterpretation": previous(sentence, **filters)
    }
    output = wire(detail_intent="release", release=[drop("genres_any", "스릴러")], semantic_query=sentence)
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMax"] == 100 and state["semanticQuery"] == "75분 이내의 같은 가족 이야기"


def test_a_changed_runtime_removes_the_old_expression_from_the_search_sentence():
    filters = {"media": "movie", "runtimeMax": 75}
    payload = follow(filters=filters) | {"previousInterpretation": previous("75분 이내의 가족 이야기", **filters)}
    output = wire(detail_intent="change", set=[put("runtime_max", "60")], semantic_query="75분 이내의 가족 이야기")
    state = read(payload, output).interpretation
    assert state["filters"]["runtimeMax"] == 60 and state["semanticQuery"] == "가족 이야기"


GENRE_LABELS = {"genres": {GENRES[0]: "코미디", GENRES[1]: "드라마", GENRES[2]: "로맨스"}}


def carried(sentence="코미디 같은 드라마 이야기", filters=None, **changes):
    prev = interpretation(
        intent="refine",
        filters=filters or {},
        effectiveConditions={"genreIds": [GENRES[0], GENRES[1]]},
        semanticQuery=sentence,
    )
    return body(query="다음", previousInterpretation=prev, **changes)


def test_public_genres_released_as_a_whole_are_removed_from_the_search_sentence():
    # 공개 조건에만 있던 장르 전체를 풀면 검색 문장의 그 이름도 지운다
    sentence = "코미디 같은 드라마 이야기"
    output = wire(detail_intent="release", release=[drop("genres")], semantic_query=sentence)
    state = read(carried(sentence), output, GENRE_LABELS).interpretation
    assert "genreIds" not in state["effectiveConditions"]
    assert "코미디" not in state["semanticQuery"] and "드라마" not in state["semanticQuery"]
    assert "이야기" in state["semanticQuery"]


def test_a_genre_that_the_final_override_confirms_again_stays_in_the_search_sentence():
    sentence = "코미디 같은 드라마 이야기"
    output = wire(detail_intent="release", release=[drop("genres")], semantic_query=sentence)
    payload = carried(sentence, finalOverrides={"genreIds": [GENRES[0]]})
    state = read(payload, output, GENRE_LABELS).interpretation
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert "코미디" in state["semanticQuery"] and "드라마" not in state["semanticQuery"]


@pytest.mark.parametrize("field", ["genres_all", "genres_any"])
def test_releasing_one_genre_filter_as_a_whole_keeps_unrelated_carried(field):
    # 필터 한 종류를 통째로 푸는 것은 장르 조건 전체를 푸는 것이 아니다.
    # 필터가 SF·액션이고 공개 장르가 코미디·드라마면 공개 장르는 그대로다
    camel = {"genres_all": "genresAll", "genres_any": "genresAny"}[field]
    payload = carried(filters={camel: [878, 28]})
    state = read(payload, wire(detail_intent="release", release=[drop(field)]), GENRE_LABELS).interpretation
    assert camel not in state["filters"]
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]]
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "PREVIOUS_INTERPRETATION"


SELECTED_COMEDY = {"field": "selected_genres", "value": ["코미디"]}


@pytest.mark.parametrize("where", ["previous", "screen"])
def test_releasing_a_selected_genre_keeps_the_same_name_in_the_filter(where):
    # 화면에서 고른 코미디와 문장으로 정한 코미디가 함께 있을 때, 표시가 가리킨 쪽만 푼다
    payload = carried(filters={"genresAny": [35, 878]})
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
        rest = [GENRES[2]]
    else:
        rest = [GENRES[1]]
    result = read(payload, wire(detail_intent="release", release=[SELECTED_COMEDY]), GENRE_LABELS)
    state = result.interpretation
    assert state["filters"] == {"genresAny": [35, 878]} and state["effectiveConditions"]["genreIds"] == rest
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "CURRENT_TEXT"
    assert state["conditionSources"]["filters.genresAny"] == "PREVIOUS_INTERPRETATION"
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.filters["genresAny"] == [35, 878] and spec.conditions["genreIds"] == rest
    assert result.changes == {"released": {"selected_genres": ["코미디"]}}


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("release", [drop("genres_any", "코미디"), drop("genres_any"), drop("genres_all")])
def test_releasing_a_genre_filter_keeps_the_same_name_among_the_selected_genres(where, release):
    camel = "genresAll" if release["field"] == "genres_all" else "genresAny"
    payload = carried(filters={camel: [35, 53]})
    selected = [GENRES[0], GENRES[1]]
    if where == "screen":
        selected = [GENRES[0], GENRES[2]]
        payload["conditions"] = {"genreIds": selected}
    state = read(payload, wire(detail_intent="release", release=[release]), GENRE_LABELS).interpretation
    assert state["filters"] == ({camel: [53]} if release["value"] else {})
    assert state["effectiveConditions"]["genreIds"] == selected
    assert state["conditionSources"]["effectiveConditions.genreIds"] != "CURRENT_TEXT"


def test_releasing_both_marks_releases_both_and_the_group_clears_both():
    payload = carried(filters={"genresAny": [35, 53]})
    output = wire(detail_intent="release", release=[drop("genres_any", "코미디"), SELECTED_COMEDY])
    state = read(payload, output, GENRE_LABELS).interpretation
    assert state["filters"] == {"genresAny": [53]} and state["effectiveConditions"]["genreIds"] == [GENRES[1]]
    state = read(payload, wire(detail_intent="release", release=[drop("genres")]), GENRE_LABELS).interpretation
    assert state["filters"] == {} and "genreIds" not in state["effectiveConditions"]


def test_a_selected_genre_release_follows_the_priority_and_ignores_an_absent_name():
    whole = wire(detail_intent="release", release=[drop("selected_genres")])
    state = read(carried(filters=ROMANCE), whole, GENRE_LABELS).interpretation
    assert state["filters"] == ROMANCE and "genreIds" not in state["effectiveConditions"]
    final = carried(finalOverrides={"genreIds": [GENRES[0]]})
    state = read(final, wire(detail_intent="release", release=[SELECTED_COMEDY]), GENRE_LABELS).interpretation
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]  # 최종 수정이 다시 정한 장르는 남는다
    # 화면에서 고른 장르에 없는 이름의 해제는 없는 대상이다. 같은 이름의 필터도 건드리지 않는다
    absent = wire(detail_intent="release", release=[{"field": "selected_genres", "value": ["로맨스"]}])
    result = read(carried(filters=ROMANCE), absent, GENRE_LABELS)
    assert result.changes == {} and result.interpretation["filters"] == ROMANCE
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]]
    # 보류한 요청에서는 적용하지 않는다
    held = wire(intent="recommend", detail_intent="restart", release=[SELECTED_COMEDY, REF])
    result = read(carried(), held, GENRE_LABELS)
    assert result.mark_errors and result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]]


def test_selected_genres_is_a_release_only_field_of_the_output_format():
    release = followup.RESPONSE_SCHEMA["properties"]["release"]["items"]["properties"]["field"]["enum"]
    put_fields = followup.RESPONSE_SCHEMA["properties"]["set"]["items"]["properties"]["field"]["enum"]
    assert "selected_genres" in release and "selected_genres" not in put_fields
    with pytest.raises(Exception) as caught:
        read(carried(), wire(detail_intent="change", set=[add("selected_genres", "코미디")]), GENRE_LABELS)
    assert getattr(caught.value, "status", None) == 502
    assert '"selected_genres"' in followup.PROMPT


def test_releasing_the_genre_group_clears_the_carried():
    payload = carried(filters={"genresAll": [878, 28]})
    state = read(payload, wire(detail_intent="release", release=[drop("genres")]), GENRE_LABELS).interpretation
    assert "genresAll" not in state["filters"] and "genreIds" not in state["effectiveConditions"]


def test_the_model_sees_the_public_genres_carried_from_the_previous_request():
    # 이전 공개 조건에만 있는 장르는 <이전 조건>에도 <선택 조건>에도 없다. 따로 보여 줘야 모델이 해제를 표시할 수 있다
    request = RagRequest.model_validate(carried())
    text = followup.user_input(request, GENRE_LABELS)
    assert "<이전 선택 조건>장르: 코미디, 드라마</이전 선택 조건>" in text and "<선택 조건>" not in text
    assert '"genres_any":[]' in text  # 필터에는 없는 값이다
    # 이번 요청이 화면에서 장르를 다시 고르거나 최종 수정으로 정하면 그 값이 이전 값을 덮으므로 보여 주지 않는다
    for changes in ({"conditions": {"genreIds": [GENRES[2]]}}, {"finalOverrides": {"genreIds": [GENRES[2]]}}):
        text = followup.user_input(RagRequest.model_validate(carried(**changes)), GENRE_LABELS)
        assert "<이전 선택 조건>" not in text and "<선택 조건>장르: 로맨스</선택 조건>" in text
    # 이전 공개 장르가 없으면 줄을 넣지 않는다
    assert "<이전 선택 조건>" not in followup.user_input(RagRequest.model_validate(follow()), GENRE_LABELS)
    assert "<이전 선택 조건>" in followup.PROMPT


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("filters", [{}, {"genresAny": [10749], "genresAll": [35, 18]}], ids=["필터 없음", "다른 필터"])
def test_releasing_a_name_absent_from_the_named_filter_keeps_the_selected_genres(where, filters):
    # 지목한 필터(genres_any)에 코미디가 없으면 없는 대상이다. 화면에서 고른 코미디도, 다른 필터(genres_all)의
    # 코미디도 그대로이고 출처도 바뀌지 않는다. 화면 장르는 selected_genres나 장르 전체로만 푼다
    payload = carried(filters=filters)
    selected, source = [GENRES[0], GENRES[1]], "PREVIOUS_INTERPRETATION"
    if where == "screen":
        selected, source = [GENRES[0], GENRES[2]], "SCREEN_SELECTION"
        payload["conditions"] = {"genreIds": selected}
    result = read(payload, wire(detail_intent="release", release=[drop("genres_any", "코미디")]), GENRE_LABELS)
    state = result.interpretation
    assert result.changes == {} and state["filters"] == filters
    assert state["effectiveConditions"]["genreIds"] == selected
    assert state["conditionSources"]["effectiveConditions.genreIds"] == source
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.conditions["genreIds"] == selected


OPPOSITE = {
    "runtimeMin": ("minRuntimeMinutes", "maxRuntimeMinutes"),
    "runtimeMax": ("maxRuntimeMinutes", "minRuntimeMinutes"),
}


def crossed(kept, **changes):
    """이전 TV 조건의 한쪽 경계(`kept`)와 이번 화면의 반대쪽 경계가 뒤집힌 요청. (요청, 이전 경계 값, 화면 경계 이름)"""
    value, other = (100, 90) if kept == "runtimeMin" else (90, 100)
    _, screen_key = OPPOSITE[kept]
    payload = follow("다음", {"media": "tv", kept: value}, TV_RUNTIME, conditions={screen_key: other}, **changes)
    return payload, value, screen_key


@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_releasing_the_screen_bound_keeps_the_untouched_previous_bound(real, kept):  # noqa: F811
    # 이전 최소 100분과 이번 화면 최대 90분이 뒤집힐 때 문장이 화면의 최대만 풀면, 건드리지 않은 이전 최소는 남고
    # TV 시간 안내도 이어진다. 방향을 바꿔도 같다
    payload, value, screen_key = crossed(kept)
    snake = "runtime_max" if kept == "runtimeMin" else "runtime_min"
    output = wire(detail_intent="release", release=[drop(snake)])
    state = read(payload, output).interpretation
    assert state["filters"] == {"media": "tv", kept: value}
    assert state["effectiveConditions"] == {OPPOSITE[kept][0]: value}
    assert state["conditionSources"][f"effectiveConditions.{OPPOSITE[kept][0]}"] == "PREVIOUS_INTERPRETATION"
    assert f"effectiveConditions.{screen_key}" not in state["conditionSources"]
    assert notice(go(real, output, payload)[1], TV_RUNTIME)["interpretation"]["filters"][kept] == value


@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_a_final_override_that_ends_the_conflict_keeps_the_previous_bound(kept):
    # 최종 수정이 화면 경계를 바꿔 뒤집힘이 없어지면 이전 경계는 남는다
    final = 120 if kept == "runtimeMin" else 80
    payload, value, screen_key = crossed(kept)
    payload["finalOverrides"] = {screen_key: final}
    state = read(payload, wire(detail_intent="same_again")).interpretation
    assert state["effectiveConditions"] == {OPPOSITE[kept][0]: value, screen_key: final}
    assert state["conditionSources"][f"effectiveConditions.{OPPOSITE[kept][0]}"] == "PREVIOUS_INTERPRETATION"
    assert state["conditionSources"][f"effectiveConditions.{screen_key}"] == "FINAL_OVERRIDE"


@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_bounds_that_still_conflict_after_the_winners_are_chosen_drop_the_lower_priority_one(kept):
    # 승자끼리 여전히 뒤집히면 낮은 우선순위(이전 해석)의 경계를 버린다
    payload, _, screen_key = crossed(kept)
    other = payload["conditions"][screen_key]
    state = read(payload, wire(detail_intent="same_again")).interpretation
    assert state["effectiveConditions"] == {screen_key: other}
    # 문장이 화면 경계를 뒤집히지 않는 값으로 바꾸면 이전 경계가 남는다
    value = "120" if kept == "runtimeMin" else "80"
    snake = "runtime_max" if kept == "runtimeMin" else "runtime_min"
    state = read(payload, wire(detail_intent="change", set=[put(snake, value)])).interpretation
    assert state["effectiveConditions"] == {
        OPPOSITE[kept][0]: 100 if kept == "runtimeMin" else 90,
        screen_key: int(value),
    }
    assert state["conditionSources"][f"effectiveConditions.{screen_key}"] == "CURRENT_TEXT"


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_a_bound_pushed_out_by_this_sentence_returns_when_the_final_override_ends_the_conflict(real, kept, where):  # noqa: F811
    # 이전(또는 화면) 최소 100분, 문장 최대 90분, 최종 수정 최대 120분이면 100~120분이다. 문장의 값과 뒤집혀 밀린 경계는
    # 사용자가 풀라고 한 것이 아니므로, 최종 수정이 뒤집힘을 없애면 남는다. 방향을 바꿔도 같다
    own, other = OPPOSITE[kept]
    value, said, final = (100, "90", 120) if kept == "runtimeMin" else (90, "100", 80)
    snake = "runtime_max" if kept == "runtimeMin" else "runtime_min"
    if where == "previous":
        payload = follow("다음", {"media": "tv", kept: value}, TV_RUNTIME)
    else:
        payload = follow("다음", {"media": "tv"}, conditions={own: value})
    output = wire(detail_intent="change", set=[put(snake, said)])
    source = "PREVIOUS_INTERPRETATION" if where == "previous" else "SCREEN_SELECTION"
    # 최종 수정이 없으면 문장의 값이 이기고 뒤집힌 반대쪽 경계는 빠진다
    state = read(payload, output).interpretation
    assert state["effectiveConditions"] == {other: int(said)}
    state = read(payload | {"finalOverrides": {other: final}}, output).interpretation
    assert state["effectiveConditions"] == {own: value, other: final}
    assert state["conditionSources"][f"effectiveConditions.{own}"] == source
    assert state["conditionSources"][f"effectiveConditions.{other}"] == "FINAL_OVERRIDE"
    data = notice(go(real, output, payload | {"finalOverrides": {other: final}})[1], TV_RUNTIME)
    assert data["interpretation"]["effectiveConditions"] == {own: value, other: final}
    # 사용자가 그 경계를 풀라고 했으면 최종 수정이 뒤집힘을 없애도 풀린다
    kept_snake = "runtime_min" if kept == "runtimeMin" else "runtime_max"
    freed = wire(detail_intent="release", release=[drop(kept_snake)], set=[put(snake, said)])
    state = read(payload | {"finalOverrides": {other: final}}, freed).interpretation
    assert state["effectiveConditions"] == {other: final}


def pushed(kept, where="previous", code=None, **filters):
    """한쪽 경계(`kept`)가 이전(또는 화면)에 있고, 문장이 반대쪽을 뒤집히게 정하며 최종 수정이 뒤집힘을 없애는 요청."""
    own, other = OPPOSITE[kept]
    value, said, final = (100, "90", 120) if kept == "runtimeMin" else (90, "100", 80)
    snake = "runtime_max" if kept == "runtimeMin" else "runtime_min"
    if where == "previous":
        payload = follow("다음", {"media": "tv", kept: value, **filters}, code)
    else:
        payload = follow("다음", {"media": "tv", **filters}, code, conditions={own: value})
    return payload | {"finalOverrides": {other: final}}, put(snake, said), {own: value, other: final}


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_a_reference_to_another_notice_does_not_release_a_pushed_out_bound(kept, where):
    # 직전 안내가 제목 제외일 때 '그 조건만 풀고 최대 90분으로'는 제목 제외만 푼다. 문장의 값과 뒤집혀 밀린 최소 100분은
    # 풀라고 한 것이 아니므로 최종 수정이 뒤집힘을 없애면 남는다
    payload, said, both = pushed(kept, where, EXCLUDE, excludeTitles=["어느 날"])
    state = read(payload, wire(detail_intent="change", release=[REF], set=[said])).interpretation
    assert state["effectiveConditions"] == both
    assert "excludeTitles" not in state["filters"]


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_a_release_whose_value_does_not_match_does_not_release_a_pushed_out_bound(kept, where):
    # 최소가 100분인데 '최소 101분'을 풀라는 표시는 없는 대상이다. 밀린 경계를 명시 해제로 바꾸지 않는다
    payload, said, both = pushed(kept, where)
    own = "runtime_min" if kept == "runtimeMin" else "runtime_max"
    wrong = str(both[OPPOSITE[kept][0]] + 1)
    state = read(payload, wire(detail_intent="change", release=[drop(own, wrong)], set=[said])).interpretation
    assert state["effectiveConditions"] == both


@pytest.mark.parametrize("kept", ["runtimeMin", "runtimeMax"])
def test_a_reference_to_the_runtime_notice_releases_the_bound(kept):
    # 직전 안내가 TV 시간이면 지시어가 시간 경계를 가리킨다. 최종 수정이 뒤집힘을 없애도 풀린다
    payload, said, both = pushed(kept, "previous", TV_RUNTIME)
    other = OPPOSITE[kept][1]
    state = read(payload, wire(detail_intent="change", release=[REF], set=[said])).interpretation
    assert state["effectiveConditions"] == {other: both[other]}


def test_a_held_whole_release_does_not_drop_a_genre_number_without_a_name():
    filters = {"genresAny": [10749, 99001]}
    output = wire(
        intent="recommend",
        detail_intent="restart",
        release=[drop("genres"), REF],  # 가리킬 안내가 없는 지시어 해제가 섞여 어긋난 표시
        set=[add("genres_any", "액션")],
    )
    result = read(follow("다시", filters), output)
    assert result.mark_errors and result.interpretation["filters"] == filters


@pytest.mark.parametrize("op", ["replace", "add"])
def test_saying_the_same_genre_again_keeps_a_genre_number_without_a_name(op):
    # 조건 변경이 없는 재요청은 이전 조건을 그대로 둔다(계약 5.1절). 같은 이름을 replace로 다시 말했다고
    # 이름으로 되돌릴 수 없는 이전 번호가 사라지지 않는다
    filters = {"genresAny": [35, 99001]}
    result = read(follow(filters=filters), wire(detail_intent="same_again", set=[put("genres_any", "코미디", op=op)]))
    assert result.changes == {} and result.interpretation["filters"] == filters
    assert result.explicit == frozenset()  # 같은 값을 다시 적은 것은 이번 문장이 정한 조건이 아니다


def test_saying_the_same_genre_again_after_a_notice_keeps_the_stored_filters(real):  # noqa: F811
    filters = {"media": "tv", "runtimeMax": 40, "genresAny": [35, 99001]}
    output = wire(detail_intent="same_again", set=[put("genres_any", "코미디")])
    _, response = go(real, output, follow("코미디로 계속", filters, TV_RUNTIME))
    assert response.status_code == 200
    assert response.json()["interpretation"]["filters"]["genresAny"] == [35, 99001]


def test_replacing_a_genre_through_a_change_drops_a_genre_number_without_a_name():
    # 값을 바꾸라는 요청(change)의 유효한 replace는 필드 전체를 바꾼다
    result = read(
        follow(filters={"genresAny": [35, 99001]}),
        wire(detail_intent="change", set=[put("genres_any", "코미디", "액션")]),
    )
    assert result.interpretation["filters"] == {"genresAny": [28, 35, 10759]}  # 액션은 영화·TV 번호 둘 다


def test_replacing_with_the_same_name_through_a_change_still_replaces_the_whole_field():
    # 이름으로 보면 값이 같아 변경 기록은 비지만, 값을 바꾸라는 요청의 유효한 replace다
    result = read(
        follow(filters={"genresAny": [35, 99001]}), wire(detail_intent="change", set=[put("genres_any", "코미디")])
    )
    assert result.interpretation["filters"] == {"genresAny": [35]}


def test_an_invalid_replace_beside_a_valid_add_keeps_a_genre_number_without_a_name():
    # 같은 필드에 무효 replace와 유효한 add가 함께 있으면 add만 적용한다. 무효 replace가 이전 번호를 버리지 않는다
    output = wire(detail_intent="change", set=[put("genres_any", "없는장르"), add("genres_any", "공포")])
    result = read(follow(filters={"genresAny": [35, 99001]}), output)
    assert result.interpretation["filters"] == {"genresAny": [27, 35, 99001]}


def test_an_invalid_set_does_not_remove_the_stored_value():
    # 값 검사에서 무효로 판정된 set은 이전 값에 아무것도 하지 않는다
    filters = {"genresAny": [35, 99001], "releaseYearMax": 2099}
    output = wire(
        detail_intent="change",
        set=[put("genres_any", "없는장르"), put("release_year_max", "2098"), add("genres_none", "공포")],
    )
    result = read(follow(filters=filters), output)
    assert result.interpretation["filters"] == {**filters, "genresNone": [27]}
    assert result.changes == {"added": {"genres_none": ["공포"]}}
    assert result.explicit == {"genres_none"}


def test_genres_released_as_a_whole_are_removed_from_the_search_sentence():
    payload = with_sentence("공포는 싫고 스릴러 같은 긴장감", genresAny=[53], genresNone=[27])
    output = wire(detail_intent="release", release=[drop("genres")], semantic_query="공포는 싫고 스릴러 같은 긴장감")
    sentence = read(payload, output).interpretation["semanticQuery"]
    assert "스릴러" not in sentence and "공포" not in sentence and "긴장감" in sentence


# 프롬프트 규칙 11·12가 시키는 표시를 코드가 그대로 받는지 -------------------------------------------------
# 규칙 11은 이미 있는 값을 다시 말해도 set에 쓰지 않게 한다. 그래도 모델이 같은 값을 적으면 오류가 아니라 변화 없음이다


def test_a_list_value_written_again_keeps_every_value_and_stays_inherited():
    payload = follow("스릴러로 한 번 더", {"genresAny": [53, 35]})
    result = read(payload, wire(set=[add("genres_any", "스릴러")]))
    assert result.mark_errors == []
    assert result.interpretation["filters"]["genresAny"] == [53, 35]
    assert result.interpretation["conditionSources"]["filters.genresAny"] == "PREVIOUS_INTERPRETATION"


def test_a_single_value_written_again_stays_inherited():
    payload = follow("두 시간 안쪽으로 다시", {"genresAny": [53], "runtimeMax": 120})
    result = read(payload, wire(set=[put("runtime_max", "120")]))
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"genresAny": [53], "runtimeMax": 120}
    assert result.interpretation["conditionSources"]["filters.runtimeMax"] == "PREVIOUS_INTERPRETATION"


def test_a_value_written_again_beside_an_added_one_only_the_added_one_is_from_this_sentence():
    # 규칙 7·11: 새 조건이 섞이면 change. 새 조건만 이번 문장이 출처이고, 같은 값으로 다시 적은 조건은 이어받은 값이다
    payload = follow("시간은 지금대로 두고 스릴러도 넣어 줘", {"genresAny": [35], "runtimeMax": 75})
    marks = [put("runtime_max", "75"), add("genres_any", "스릴러")]
    result = read(payload, wire(detail_intent="change", set=marks))
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"genresAny": [35, 53], "runtimeMax": 75}
    sources = result.interpretation["conditionSources"]
    assert sources["filters.genresAny"] == "CURRENT_TEXT"
    assert sources["filters.runtimeMax"] == "PREVIOUS_INTERPRETATION"
    assert result.explicit == frozenset({"genres_any"})
    # 같은 표시를 same_again으로 내면 조건이 바뀌므로 보류한다(그래서 규칙이 change로 쓰게 한다)
    held = read(payload, wire(detail_intent="same_again", set=marks))
    assert held.mark_errors and held.interpretation["filters"] == {"genresAny": [35], "runtimeMax": 75}


@pytest.mark.parametrize("where", ["previous", "screen"])
def test_excluding_a_selected_genre_from_the_results_also_releases_the_selection(where):
    # 규칙 12 ③: 화면에서 고른 장르를 결과에서 빼라고 하면 제외와 selected_genres 해제를 함께 쓴다.
    # 해제가 없으면 검색에 "코미디 필수"와 "코미디 제외"가 함께 남아 결과가 없다
    payload = carried() | {"query": "결과에 코미디 작품은 안 나오게 해 줘"}
    rest = [GENRES[1]]
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
        rest = [GENRES[2]]
    output = wire(detail_intent="change", set=[add("genres_none", "코미디")], release=[SELECTED_COMEDY])
    result = read(payload, output, GENRE_LABELS)
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"genresNone": [35]}
    assert result.interpretation["effectiveConditions"]["genreIds"] == rest
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.filters["genresNone"] == [35] and spec.conditions["genreIds"] == rest


@pytest.mark.parametrize("where", ["previous", "screen"])
@pytest.mark.parametrize("detail", ["change", "restart"])
def test_a_genre_the_sentence_excludes_leaves_the_selected_genres_without_a_release_mark(where, detail):
    # 문장의 제외는 화면에서 고른 같은 장르를 이긴다(현재 문장 > 화면 선택 > 이전 해석). 모델이 해제를 쓰지 않아도,
    # 해제를 쓸 수 없는 새로 시작 요청에서도 "필수"와 "제외"가 함께 남지 않는다
    payload = carried() | {"query": "다 잊고 새로 찾아 줘. 결과에 코미디 작품은 안 나오게"}
    rest = [GENRES[1]]
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
        rest = [GENRES[2]]
    intent = "recommend" if detail == "restart" else "refine"
    result = read(payload, wire(intent=intent, detail_intent=detail, set=[add("genres_none", "코미디")]), GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"] == {"genresNone": [35]} and state["effectiveConditions"]["genreIds"] == rest
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "CURRENT_TEXT"
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert spec.filters["genresNone"] == [35] and spec.conditions["genreIds"] == rest
    assert result.changes["released"] == {"selected_genres": ["코미디"]}


def test_a_sentence_exclusion_keeps_other_selected_genres_and_the_final_override():
    output = wire(detail_intent="change", set=[add("genres_none", "로맨스")])
    result = read(carried(), output, GENRE_LABELS)  # 화면에서 고른 장르에 없는 이름: 아무것도 풀지 않는다
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]]
    assert "released" not in result.changes
    final = carried(finalOverrides={"genreIds": [GENRES[0]]})  # 최종 수정이 다시 정한 장르는 남는다
    state = read(final, wire(detail_intent="change", set=[add("genres_none", "코미디")]), GENRE_LABELS).interpretation
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "FINAL_OVERRIDE"
    held = wire(
        intent="recommend",
        detail_intent="restart",
        set=[add("genres_none", "코미디")],
        release=[SELECTED_COMEDY, REF],
    )
    result = read(carried(), held, GENRE_LABELS)  # 보류한 요청에서는 적용하지 않는다
    assert result.mark_errors and result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[1]]
    assert "released" not in result.changes


def mapping(**numbers):
    """합성 매핑. 기본은 화면 장르 하나가 같은 이름의 장르 번호 하나로 간다(코미디 35 · 드라마 18 · 로맨스 10749)."""
    from tests.test_search_v2 import RULES

    chosen = {GENRES[0]: [35], GENRES[1]: [18], GENRES[2]: [10749]}
    chosen |= {GENRES[int(key[1:])]: any_ids for key, any_ids in numbers.items()}
    rules = copy.deepcopy(RULES)
    rules["genres"] = {
        identity: {
            "groupOptionId": identity,
            "selectedOptionId": identity,
            "mediaTypes": ["movie", "tv"],
            "mustGenreIds": [],
            "anyGenreIds": any_ids,
        }
        for identity, any_ids in chosen.items()
    }
    return rules


def search_body(payload, result, rules=None):
    """실제 v2 검색 본문."""
    from app.search_v2 import build_search_spec

    return build_search_spec(retrieval.build_spec(RagRequest.model_validate(payload), result), rules or mapping())


def required_and_excluded(search):
    required = {n for group in search["filter_groups"] for n in [*group["must_genre_ids"], *group["any_genre_ids"]]}
    return required, set(search["filters"].get("genres_none", []))


@pytest.mark.parametrize(
    ("detail", "marks"),
    [
        ("change", [add("genres_none", "코미디")]),  # 이번 문장이 뺀 장르
        ("change", [add("genres_none", "코미디"), add("genres_none", "로맨스")]),  # 충돌하지 않는 제외는 남는다
        ("same_again", []),  # 이전부터 제외였던 장르
    ],
)
def test_a_genre_the_final_override_confirms_is_not_also_excluded_in_the_search(detail, marks):
    # 최종 수정이 가장 높은 우선순위다(공통 스키마 2절). 같은 장르가 필수와 제외에 함께 가면 결과가 없다
    before = {} if marks else {"genresNone": [35, 10749]}
    payload = carried(filters=before, finalOverrides={"genreIds": [GENRES[0]]})
    result = read(payload, wire(detail_intent=detail, set=marks), GENRE_LABELS, mapping())
    state = result.interpretation
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "FINAL_OVERRIDE"
    rest = [10749] if len(marks) != 1 else []
    assert state["filters"].get("genresNone", []) == rest
    assert ("filters.genresNone" in state["conditionSources"]) == bool(rest)
    required, excluded = required_and_excluded(search_body(payload, result))
    assert required == {35} and excluded == set(rest)


def test_a_final_override_that_confirms_another_genre_keeps_the_sentence_exclusion():
    payload = carried(finalOverrides={"genreIds": [GENRES[1]]})
    result = read(payload, wire(detail_intent="change", set=[add("genres_none", "코미디")]), GENRE_LABELS, mapping())
    assert result.interpretation["filters"]["genresNone"] == [35]
    required, excluded = required_and_excluded(search_body(payload, result))
    assert required == {18} and excluded == {35}


# 공통 장르 이름이 아닌 선택지
COMPOSITE = {"genres": {GENRES[0]: "SF·판타지", GENRES[1]: "드라마", GENRES[2]: "로맨스"}}


@pytest.mark.parametrize(
    ("names", "rest"),
    [
        (["SF", "판타지"], []),  # 선택지가 필수 그룹에 넣는 번호와 겹치는 제외는 모두 빠진다
        (["SF", "공포"], [27]),  # 겹치지 않는 제외는 남는다
        (["공포"], [27]),  # 관계없는 제외만 있어도 끝까지 간다
    ],
)
def test_a_composite_option_the_final_override_confirms_is_read_from_the_mapping(names, rest):
    # 번호는 검색이 쓰는 매핑에서 읽는다. 선택지 이름("SF·판타지")을 공통 장르 이름으로 다시 풀지 않는다
    rules = mapping(g0=[14, 878, 10765])
    payload = carried(finalOverrides={"genreIds": [GENRES[0]]})
    output = wire(detail_intent="change", set=[add("genres_none", name) for name in names])
    result = read(payload, output, COMPOSITE, rules)
    assert result.mark_errors == [] and result.interpretation["filters"].get("genresNone", []) == rest
    required, excluded = required_and_excluded(search_body(payload, result, rules))
    assert required == {14, 878, 10765} and excluded == set(rest)


UNUSABLE = [None, {}, {"genres": []}, {"genres": {GENRES[0]: None}}, {"genres": {GENRES[0]: {}}}]


@pytest.mark.parametrize("rules", UNUSABLE)
def test_without_a_usable_mapping_the_interpretation_ends_as_before(rules):
    # 매핑이 없거나 그 선택지가 없으면 해석 단계는 끝내지 않고 제외를 그대로 둔다(매핑의 결함은 검색 단계가 판정한다)
    payload = carried(finalOverrides={"genreIds": [GENRES[0]]})
    result = read(payload, wire(detail_intent="change", set=[add("genres_none", "SF")]), COMPOSITE, rules)
    assert result.mark_errors == [] and result.interpretation["filters"]["genresNone"] == [878, 10765]


@pytest.mark.parametrize("pinned", [True, False])
def test_the_request_path_reads_the_mapping_the_search_uses(real, pinned):  # noqa: F811
    # HTTP 요청에서도 같다: 준비 점검이 고정한 매핑이 있으면 그 번호로 제외를 정리하고, 없어도 500으로 끝나지 않는다
    from app.main import app

    payload = follow(filters={"media": "movie"}, finalOverrides={"genreIds": [GENRES[0]]})
    output = wire(detail_intent="change", set=[add("genres_none", "코미디"), put("reference_titles", "새벽의 항구")])
    if pinned:
        app.state.mapping_rules = mapping()
    try:
        _, response = go(real, output, payload)
    finally:
        if pinned:
            del app.state.mapping_rules
    assert response.status_code == 200, response.text
    state = response.json()["interpretation"]
    assert response.json()["messageCode"] == "REFERENCE_TITLE_UNSUPPORTED"
    assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert state["filters"].get("genresNone", []) == ([] if pinned else [35])


@pytest.mark.parametrize("where", ["previous", "screen"])
def test_only_a_genre_that_stays_excluded_pushes_the_selected_genre_out(where):
    # 한 응답이 코미디를 제외에 더한 뒤 제외 목록을 공포로 바꾸면 최종 제외는 공포뿐이다.
    # 최종 제외에 남지 않은 코미디는 화면에서 고른 코미디를 건드리지 않는다
    payload = carried()
    selected = [GENRES[0], GENRES[1]]
    if where == "screen":
        selected = [GENRES[0], GENRES[1], GENRES[2]]
        payload["conditions"] = {"genreIds": selected}
    marks = [add("genres_none", "코미디"), put("genres_none", "공포")]
    result = read(payload, wire(detail_intent="change", set=marks), GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"]["genresNone"] == [27] and state["effectiveConditions"]["genreIds"] == selected
    assert state["conditionSources"]["effectiveConditions.genreIds"] != "CURRENT_TEXT"
    assert "selected_genres" not in result.changes.get("released", {})


def excluded_before(selected, **changes):
    """이전에 코미디를 결과에서 뺐고, 이번 화면에서 장르를 고른 요청."""
    payload = carried("잔잔한 영화", filters={"genresNone": [35]}, conditions={"genreIds": selected}, **changes)
    return payload | {"query": "그대로 더 보여 줘"}


@pytest.mark.parametrize("detail", ["same_again", "change"])
@pytest.mark.parametrize("op", [add, put])
def test_copying_a_previous_exclusion_does_not_push_the_selected_genre_out(detail, op):
    # 이전부터 제외였던 코미디를 모델이 다시 적은 것은 이번 문장의 제외가 아니다. 적지 않은 것과 결과가 같아야
    # 한다: 이번 화면에서 고른 코미디가 그대로 남고 출처·해제 기록·명시 판정도 같다
    payload = excluded_before(list(GENRES))
    empty = read(payload, wire(detail_intent="same_again"), GENRE_LABELS)
    copied = read(payload, wire(detail_intent=detail, set=[op("genres_none", "코미디")]), GENRE_LABELS)
    assert copied.mark_errors == [] and copied.changes == empty.changes == {}
    assert copied.interpretation == empty.interpretation
    assert copied.interpretation["effectiveConditions"]["genreIds"] == list(GENRES)
    assert copied.interpretation["conditionSources"]["effectiveConditions.genreIds"] == "SCREEN_SELECTION"
    request = RagRequest.model_validate(payload)
    assert retrieval.build_spec(request, copied) == retrieval.build_spec(request, empty)


def test_a_new_exclusion_next_to_a_copied_one_pushes_only_its_own_genre_out():
    # 드라마를 새로 빼면서 이전 제외(코미디)를 함께 다시 적으면, 화면에서 빠지는 것은 드라마뿐이다
    payload = excluded_before(list(GENRES))
    together = [put("genres_none", "코미디", "드라마")]
    one_by_one = [add("genres_none", "코미디"), add("genres_none", "드라마")]
    for marks in (together, one_by_one):
        result = read(payload, wire(detail_intent="change", set=marks), GENRE_LABELS)
        state = result.interpretation
        assert result.mark_errors == [] and {18, 35} <= set(state["filters"]["genresNone"])
        assert state["effectiveConditions"]["genreIds"] == [GENRES[0], GENRES[2]]
        assert result.changes["released"] == {"selected_genres": ["드라마"]}


def test_a_copied_exclusion_still_lets_the_selection_be_released_or_restarted():
    # 이전 제외와 겹치는 화면 장르는 selected_genres 해제로 푼다. 새로 시작에서는 이전 제외가 버려지므로 같은
    # 이름의 제외도 이번 문장이 새로 정한 것이다. 최종 수정이 확정한 장르는 어느 쪽에서도 남는다
    payload = excluded_before(list(GENRES))
    marks = wire(detail_intent="change", set=[add("genres_none", "코미디")], release=[SELECTED_COMEDY])
    released = read(payload, marks, GENRE_LABELS)
    assert released.interpretation["effectiveConditions"]["genreIds"] == [GENRES[1], GENRES[2]]
    assert released.changes["released"] == {"selected_genres": ["코미디"]}
    # 규칙 12 ③: 이미 제외인 장르를 다시 빼 달라는 말은 화면에서 고른 그 장르의 해제로 적는다.
    # 제외를 다시 적지 않은 해제만으로도 결과가 같다
    only = read(
        payload | {"query": "결과에 코미디는 없었으면 좋겠어"},
        wire(detail_intent="release", release=[SELECTED_COMEDY]),
        GENRE_LABELS,
    )
    assert only.mark_errors == [] and only.interpretation["filters"] == {"genresNone": [35]}
    assert only.interpretation["effectiveConditions"] == released.interpretation["effectiveConditions"]
    assert only.changes == released.changes
    assert "selected_genres로 release" in followup.system().split("\n12. ")[1].split("\n13. ")[0]
    again = wire(intent="recommend", detail_intent="restart", set=[add("genres_none", "코미디")])
    restarted = read(payload, again, GENRE_LABELS)
    assert restarted.interpretation["filters"] == {"genresNone": [35]}
    assert restarted.interpretation["effectiveConditions"]["genreIds"] == [GENRES[1], GENRES[2]]
    final = excluded_before(list(GENRES), finalOverrides={"genreIds": [GENRES[0]]})
    for output in (marks, again):
        state = read(final, output, GENRE_LABELS).interpretation
        assert state["effectiveConditions"]["genreIds"] == [GENRES[0]]
        assert state["conditionSources"]["effectiveConditions.genreIds"] == "FINAL_OVERRIDE"


def test_a_selected_genre_the_final_override_keeps_is_not_recorded_as_released():
    final = carried(finalOverrides={"genreIds": [GENRES[0]]})
    result = read(final, wire(detail_intent="change", set=[add("genres_none", "코미디")]), GENRE_LABELS)
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert "released" not in result.changes


def test_an_explicit_selected_release_the_final_override_undoes_is_not_recorded_as_released():
    # 풀라는 표시가 있어도 최종 수정이 그 장르를 다시 정하면 풀린 것이 아니다
    final = carried(finalOverrides={"genreIds": [GENRES[0]]})
    output = wire(detail_intent="change", set=[add("genres_none", "코미디")], release=[SELECTED_COMEDY])
    result = read(final, output, GENRE_LABELS)
    assert result.mark_errors == []
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0]]
    assert "released" not in result.changes
    only = read(final, wire(detail_intent="release", release=[SELECTED_COMEDY]), GENRE_LABELS)
    assert "released" not in only.changes
    # 최종 수정이 없으면 풀린 장르가 그대로 기록된다
    result = read(carried(), wire(detail_intent="release", release=[SELECTED_COMEDY]), GENRE_LABELS)
    assert result.changes == {"released": {"selected_genres": ["코미디"]}}


@pytest.mark.parametrize("detail", ["new", "restart"])
@pytest.mark.parametrize("where", ["sentence", "screen"])
def test_a_short_take_it_out_after_starting_over_is_an_exclusion(detail, where):
    # 규칙 12 ④: 새 요청·새로 시작에서는 풀 이전 조건이 없으므로 "○○는 빼줘"를 제외로 쓴다. 해제 표시 없이
    # 검사를 통과하고, 이전 문장의 장르는 버려지며 화면에서 고른 같은 장르는 코드가 뺀다
    payload = carried(filters={"genresAny": [35]}) | {"query": "처음부터 다시. 코미디는 빼줘"}
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
    output = wire(intent="recommend", detail_intent=detail, set=[add("genres_none", "코미디")])
    result = read(payload, output, GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"] == {"genresNone": [35]}
    assert state["effectiveConditions"]["genreIds"] == ([GENRES[2]] if where == "screen" else [GENRES[1]])


@pytest.mark.parametrize("detail", ["new", "restart"])
@pytest.mark.parametrize("where", ["previous", "screen"])
def test_starting_over_can_release_a_selected_genre_without_excluding_it(detail, where):
    # 화면에서 고른 장르는 새로 시작해도 이어지므로, 새로 시작하면서 그 장르 조건만 풀 수 있다. 이전 문장의
    # 조건은 버려지고, 푼 장르는 제외되지 않는다
    payload = carried(filters={"genresAny": [53], "excludeTitles": ["기생충"]})
    payload["query"] = "다 잊고 새로 골라 줘. 화면에서 고른 코미디 조건은 풀어 줘"
    rest = [GENRES[1]]
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
        rest = [GENRES[2]]
    result = read(payload, wire(intent="recommend", detail_intent=detail, release=[SELECTED_COMEDY]), GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"] == {} and state["effectiveConditions"]["genreIds"] == rest
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "CURRENT_TEXT"
    assert result.changes == {"released": {"selected_genres": ["코미디"]}}


def test_starting_over_ignores_a_release_of_a_sentence_condition():
    # 실제 모델은 새로 시작하면서 버려질 이전 조건을 release에 적는 일이 있다(평가 실행에서 관찰). 어차피 버려지는
    # 조건이므로 보류하지 않고 무시한다. 기록에도 남기지 않는다. 지시어 해제는 가리킬 안내가 없어 여전히 보류한다
    payload = carried(filters={"media": "movie", "genresAny": [80], "countries": ["KR"], "runtimeMax": 40})
    output = wire(
        intent="recommend",
        detail_intent="restart",
        set=[put("media", "series"), put("country", "JP")],
        release=[drop("genres"), drop("country", "KR"), drop("runtime"), drop("media")],
    )
    result = read(payload, output, GENRE_LABELS)
    assert result.mark_errors == [] and result.changes == {}
    state = result.interpretation
    assert state["filters"] == {"media": "series", "countries": ["JP"]}
    assert state["effectiveConditions"]["genreIds"] == [
        GENRES[0],
        GENRES[1],
    ]  # `genres` 해제가 화면 장르를 지우지 않는다
    held = wire(intent="recommend", detail_intent="restart", release=[REF])
    assert read(payload, held, GENRE_LABELS).mark_errors == ["DETAIL_STRUCTURE"]
    final = carried(finalOverrides={"genreIds": [GENRES[0]]})  # 최종 수정이 다시 정한 장르는 남는다
    result = read(final, wire(intent="recommend", detail_intent="restart", release=[SELECTED_COMEDY]), GENRE_LABELS)
    assert result.interpretation["effectiveConditions"]["genreIds"] == [GENRES[0]] and "released" not in result.changes


def test_releasing_all_genres_records_the_selected_genres_that_actually_left():
    # 장르 조건 전체 해제는 화면에서 고른 장르도 지운다. 기록에도 실제로 빠진 것이 남는다
    payload = carried(filters={"genresAny": [35]})
    whole = wire(detail_intent="release", release=[drop("genres")])
    result = read(payload, whole, GENRE_LABELS)
    assert "genreIds" not in result.interpretation["effectiveConditions"]
    assert result.changes["released"]["selected_genres"] == ["코미디", "드라마"]
    kept = read(payload | {"finalOverrides": {"genreIds": [GENRES[0]]}}, whole, GENRE_LABELS)
    assert kept.changes["released"]["selected_genres"] == ["드라마"]


def test_a_new_request_that_excludes_a_genre_needs_no_release_mark():
    # new도 restart처럼 이전 조건을 버리므로 이전 문장의 포함 장르를 풀 표시가 필요 없다
    payload = follow("요즘 볼 만한 영화 추천해 줘. 결과에 스릴러는 안 나오게", {"genresAny": [53]})
    output = wire(intent="recommend", detail_intent="new", set=[add("genres_none", "스릴러")])
    result = read(payload, output)
    assert result.mark_errors == [] and result.interpretation["filters"] == {"genresNone": [53]}


def test_a_restated_value_overrides_the_screen_value_only_when_the_sentence_says_it():
    # 규칙 10·11: 새 조건만 표시한다. 화면 값을 바꾸겠다고 말하지 않았으면 화면에서 고른 시간과 출처가 남는다
    payload = follow("시간은 지금대로 두고 스릴러도 넣어 줘", {"genresAny": [35], "runtimeMax": 75})
    payload["conditions"] = {"maxRuntimeMinutes": 90}
    state = read(payload, wire(detail_intent="change", set=[add("genres_any", "스릴러")])).interpretation
    assert state["filters"]["runtimeMax"] == 90 and state["filters"]["genresAny"] == [35, 53]
    assert state["conditionSources"]["filters.runtimeMax"] == "SCREEN_SELECTION"


def test_releasing_an_included_genre_and_excluding_it_from_the_results_only_releases_it():
    # 규칙 12 ③의 표시(release와 제외를 함께)가 와도 이전에 포함이던 장르는 풀기만 한다. 실제 모델이
    # "빼줘"와 "결과에서도 빼줘"에 같은 표시를 내서 둘을 가를 수 없다. 한계: 포함이던 장르를 제외로 바꾸지 못한다
    payload = follow("결과에 SF는 없었으면 해", {"genresAny": [878, 53]})
    output = wire(detail_intent="change", set=[add("genres_none", "SF")], release=[drop("genres_any", "SF")])
    result = read(payload, output)
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"genresAny": [53]}
    assert result.interpretation["conditionSources"]["filters.genresAny"] == "CURRENT_TEXT"
    assert result.changes == {"released": {"genres_any": ["SF"]}}


@pytest.mark.parametrize("detail", ["new", "restart"])
@pytest.mark.parametrize("where", ["previous", "screen"])
def test_starting_over_can_release_every_selected_genre(detail, where):
    # 새로 시작하면서 화면에서 고른 장르를 모두 풀려면 `selected_genres`를 값 없이 쓴다. 이전 문장의 조건은 버려지고
    # 이전 안내가 반복되지 않는다. `genres` 해제는 새로 시작에서 화면 장르를 두고 간다
    payload = carried(filters={"genresAny": [53], "excludeTitles": ["기생충"]})
    payload["query"] = "처음부터 다시. 화면에서 고른 장르 조건은 전부 풀어줘"
    ids = [GENRES[0], GENRES[1]]
    if where == "screen":
        ids = [GENRES[0], GENRES[2]]
        payload["conditions"] = {"genreIds": ids}
    names = [GENRE_LABELS["genres"][i] for i in ids]
    output = wire(intent="recommend", detail_intent=detail, release=[drop("selected_genres")])
    result = read(payload, output, GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"] == {} and "genreIds" not in state["effectiveConditions"]
    assert result.changes == {"released": {"selected_genres": names}}
    kept = read(payload | {"finalOverrides": {"genreIds": [ids[0]]}}, output, GENRE_LABELS)
    assert kept.interpretation["effectiveConditions"]["genreIds"] == [ids[0]]
    assert kept.changes == {"released": {"selected_genres": names[1:]}}
    group = read(payload, wire(intent="recommend", detail_intent=detail, release=[drop("genres")]), GENRE_LABELS)
    assert group.mark_errors == [] and group.changes == {}
    assert group.interpretation["filters"] == {} and group.interpretation["effectiveConditions"]["genreIds"] == ids


@pytest.mark.parametrize("detail", ["new", "restart"])
def test_starting_over_keeps_the_runtime_selected_on_the_screen_whatever_the_marks_release(detail):
    # 새로 시작에서 `runtime` 해제는 버려질 이전 문장의 시간을 가리킨다. 이번 화면에서 고른 시간은 남는다(한계:
    # 새로 시작하면서 화면의 시간만 푸는 말은 지원하지 않는다)
    payload = follow("처음부터 다시 영화로", {"media": "tv", "runtimeMax": 40}, conditions={"maxRuntimeMinutes": 90})
    output = wire(intent="recommend", detail_intent=detail, set=[put("media", "movie")], release=[drop("runtime")])
    result = read(payload, output)
    assert result.mark_errors == [] and result.changes == {}
    assert result.interpretation["filters"] == {"media": "movie", "runtimeMax": 90}
    assert result.interpretation["conditionSources"]["filters.runtimeMax"] == "SCREEN_SELECTION"


@pytest.mark.parametrize("detail", ["new", "restart"])
def test_starting_over_that_lists_the_old_conditions_as_released_does_not_repeat_the_notice(real, detail):  # noqa: F811
    # 평가 실행에서 본 모델 출력의 모양: 이전 조건이 보류로 남아 제목 제외 안내가 반복되던 것이 검색으로 간다
    payload = follow("아예 새로 고를게. 로맨스 영화로 찾아 줘", TV_EXCLUDE, code=EXCLUDE)
    output = wire(
        intent="recommend",
        detail_intent=detail,
        set=[put("media", "movie"), add("genres_any", "로맨스")],
        release=[drop("genres"), drop("runtime"), drop("exclude_titles")],
    )
    assert read(payload, output).interpretation["filters"] == {"media": "movie", "genresAny": [10749]}
    searches(go(real, output, payload)[1])


@pytest.mark.parametrize("field", ["genres_any", "genres_all"])
def test_a_genre_the_sentence_excludes_is_only_released_from_the_included_genres(field):
    # 이전에 포함이던 장르를 제외에 더한 표시는 그 장르를 풀기만 한다(제외를 만들지 않는다).
    # 모델이 release를 함께 적어도 결과가 같다. 이전부터 포함이던 이름을 다시 적은 것은 이번 문장의 포함이 아니라서
    # 적지 않은 것과 같다. 포함이 아니던 이름의 제외는 그대로다
    camel = "genresAny" if field == "genres_any" else "genresAll"
    payload = follow("스릴러 쪽은 이제 그만 볼래", {camel: [35, 53]})
    alone = read(payload, wire(detail_intent="change", set=[add("genres_none", "스릴러")]))
    assert alone.mark_errors == [] and alone.interpretation["filters"] == {camel: [35]}
    assert alone.changes == {"released": {field: ["스릴러"]}}
    assert alone.interpretation["conditionSources"][f"filters.{camel}"] == "CURRENT_TEXT"
    both = wire(detail_intent="change", set=[add("genres_none", "스릴러")], release=[drop(field, "스릴러")])
    marked = read(payload, both)
    assert marked.interpretation["filters"] == alone.interpretation["filters"] and marked.changes == alone.changes
    named = read(payload, both | {"detail_intent": "release"})
    assert named.mark_errors == [] and named.interpretation["filters"] == alone.interpretation["filters"]
    other = read(payload, wire(detail_intent="change", set=[add("genres_none", "공포")]))
    assert other.interpretation["filters"] == {camel: [35, 53], "genresNone": [27]}
    same = read(payload, wire(detail_intent="change", set=[add("genres_none", "스릴러"), add(field, "스릴러")]))
    assert same.interpretation == alone.interpretation and same.changes == alone.changes
    fresh = wire(detail_intent="change", set=[add("genres_none", "공포"), add(field, "공포")])
    assert read(payload, fresh).interpretation["filters"] == {camel: [27, 35, 53], "genresNone": [27]}


def test_a_genre_excluded_after_a_notice_is_released_and_the_notice_stays():
    # 제목 제외 안내 뒤에 포함이던 장르를 빼 달라는 말: 그 장르만 풀리고 안내의 조건은 남는다
    filters = {"media": "movie", "genresAny": [10752, 35], "excludeTitles": ["어느 날"]}
    payload = follow("전쟁물은 이제 됐어, 나머지로 봐 줘", filters, code=EXCLUDE)
    result = read(payload, wire(detail_intent="change", set=[add("genres_none", "전쟁")]))
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"media": "movie", "genresAny": [35], "excludeTitles": ["어느 날"]}
    assert result.changes == {"released": {"genres_any": ["전쟁"]}}


def test_lifting_an_excluded_genre_keeps_a_zero_minute_bound_in_the_same_marks():
    # 같은 표시의 0분 경계가 그대로 적용된다
    payload = follow("코미디는 그만, 그리고 0분 이하로", {"genresAny": [35, 53], "runtimeMax": 95})
    output = wire(detail_intent="change", set=[add("genres_none", "코미디"), put("runtime_max", "0")])
    result = read(payload, output)
    assert result.mark_errors == [] and result.interpretation["filters"] == {"genresAny": [53], "runtimeMax": 0}


def test_same_again_that_excludes_an_included_genre_keeps_the_previous_conditions():
    # 같은 조건이라면서 포함이던 장르를 제외로 적은 표시는 보류한다(풀지 않는다)
    payload = follow("지금 조건 그대로 더 보여 줘", {"genresAny": [35, 53]})
    result = read(payload, wire(detail_intent="same_again", set=[add("genres_none", "스릴러")]))
    assert result.mark_errors == ["DETAIL_STRUCTURE"]
    assert result.interpretation["filters"] == {"genresAny": [35, 53]}


def test_an_included_list_copied_beside_the_exclusion_keeps_the_boost_and_the_unnamed_number():
    # 풀고 남은 이전 포함 목록을 옮겨 적은 표시는 적지 않은 것과 같다. 이번 문장이 정한 장르가 아니고
    # (가산점 유지) 이름 없는 이전 번호도 남는다. 다른 목록으로 바꾸는 것은 실제 교체라 번호를 버린다
    payload = follow("코미디 쪽은 이제 그만 볼래", {"genresAny": [35, 53, 99001]})
    out = add("genres_none", "코미디")
    plain = read(payload, wire(detail_intent="change", set=[out]))
    assert plain.interpretation["filters"] == {"genresAny": [53, 99001]} and plain.explicit == frozenset()
    for copied in (put("genres_any", "스릴러"), put("genres_any", "코미디", "스릴러"), add("genres_any", "스릴러")):
        same = read(payload, wire(detail_intent="change", set=[out, copied]))
        assert same.interpretation == plain.interpretation and same.changes == plain.changes
        assert same.explicit == frozenset()
        assert retrieval.build_spec(RagRequest.model_validate(payload), same).genre_explicit is False
    swapped = read(payload, wire(detail_intent="change", set=[out, put("genres_any", "공포")]))
    assert swapped.interpretation["filters"] == {"genresAny": [27]}
    assert swapped.explicit == frozenset({"genres_any"})


def test_a_later_replacement_of_the_included_list_reaches_the_search_filter():
    # 뒤에 온 포함 표시와 실제 제외 교체가 검색 필터까지 간다
    payload = follow("코미디는 그만 보고 스릴러로", {"genresAny": [35, 53]})
    marks = [add("genres_none", "코미디"), put("genres_any", "공포"), put("genres_any", "스릴러")]
    result = read(payload, wire(detail_intent="change", set=marks))
    assert result.mark_errors == [] and result.interpretation["filters"] == {"genresAny": [53]}
    payload = follow("코미디는 그만, 공포만 빼 줘", {"genresAny": [35, 53], "genresNone": [27, 16]})
    result = read(payload, wire(detail_intent="change", set=[put("genres_none", "공포", "코미디")]))
    assert result.mark_errors == [] and result.interpretation["filters"] == {"genresAny": [53], "genresNone": [27]}
    both = wire(detail_intent="change", set=[add("genres_none", "공포", "코미디")], release=[drop("genres_none")])
    assert read(payload, both).interpretation["filters"] == {"genresAny": [53], "genresNone": [27]}


def same_as_a_written_release(payload, out, released, rest):
    """제외로 적은 표시의 결과가 모델이 그 장르의 해제를 적었을 때와 같은지: 조건·검색 문장·변경 기록·명시·가산점."""
    got = read(payload, wire(detail_intent="change", set=[out, *rest], semantic_query=""))
    ref = read(payload, wire(detail_intent="change", set=rest, release=[released], semantic_query=""))
    assert got.mark_errors == [] and got.interpretation == ref.interpretation
    assert got.changes == ref.changes and got.explicit == ref.explicit
    request = RagRequest.model_validate(payload)
    spec, ref_spec = retrieval.build_spec(request, got), retrieval.build_spec(request, ref)
    assert (spec.query, spec.genre_explicit) == (ref_spec.query, ref_spec.genre_explicit)
    return got, spec


@pytest.mark.parametrize(("held", "moved"), [("genres_any", "genres_all"), ("genres_all", "genres_any")])
def test_an_excluded_genre_moved_to_the_other_included_list_is_not_excluded(held, moved):
    # 이전 포함 필드에서는 풀고, 다른 포함 필드에 새로 적은 같은 이름은 남긴다.
    # 제외를 함께 남기면 같은 장르를 필수이면서 제외로 검색해 결과가 없다
    camel = {"genres_any": "genresAny", "genres_all": "genresAll"}
    payload = follow("코미디 하나만은 그만, 코미디이면서 공포인 걸로", {camel[held]: [35]})
    got, _ = same_as_a_written_release(
        payload, add("genres_none", "코미디"), drop(held, "코미디"), [put(moved, "코미디", "공포")]
    )
    assert got.interpretation["filters"] == {camel[moved]: [27, 35]}


def test_an_included_list_narrowed_beside_the_exclusion_is_a_stated_genre():
    # 풀 이름만 빠진 이전 목록이면 옮겨 적은 것이고(가산점 유지), 그보다 좁힌 목록은 이번 문장이 정한
    # 장르다(가산점 끔)
    payload = follow("코미디는 그만, 스릴러만 볼래", {"genresAny": [35, 53, 27]})
    out = add("genres_none", "코미디")
    got, spec = same_as_a_written_release(payload, out, drop("genres_any", "코미디"), [put("genres_any", "스릴러")])
    assert got.interpretation["filters"] == {"genresAny": [53]}
    assert got.explicit == frozenset({"genres_any"}) and spec.genre_explicit is True
    narrowed = read(payload, wire(detail_intent="change", set=[out, put("genres_any", "코미디", "스릴러")]))
    assert narrowed.interpretation["filters"] == {"genresAny": [53]} and narrowed.explicit == frozenset({"genres_any"})
    copied = read(payload, wire(detail_intent="change", set=[out, put("genres_any", "스릴러", "공포")]))
    assert copied.interpretation["filters"] == {"genresAny": [27, 53]} and copied.explicit == frozenset()


def test_an_excluded_genre_replaced_in_the_same_marks_leaves_the_search_sentence():
    # 풀 이름이 같은 응답의 포함 교체로 이미 사라졌어도 해제로 기록한다. 기록이 없으면 필터에서 풀린
    # 장르가 이전 검색 문장에 남아 의미 검색으로 돌아온다
    payload = follow("스릴러는 그만, 공포로 바꿔 줘", {"genresAny": [53], "semantic": "흡입력 있는 스릴러"})
    got, spec = same_as_a_written_release(
        payload, add("genres_none", "스릴러"), drop("genres_any", "스릴러"), [put("genres_any", "공포")]
    )
    assert got.interpretation["filters"] == {"genresAny": [27]}
    assert "스릴러" not in spec.query and "흡입력" in spec.query


@pytest.mark.parametrize("covered", [put("genres_any", "로맨스"), add("genres_any", "로맨스")])
def test_an_included_list_replaced_by_the_excluded_genre_does_not_bring_back_a_covered_mark(covered):
    # 풀 이름만 적은 포함 교체는 앞선 포함 표시를 덮은 것이다. 그 교체를 없던 것으로
    # 하면서 덮였던 표시를 되살리면 같은 장르를 필수이면서 제외로 검색한다. 덮인 표시가 있든 없든 결과가 같다
    payload = follow("코미디는 그만, 로맨스도 빼 줘", {"genresAny": [35, 53]})
    last = [put("genres_any", "코미디"), add("genres_none", "코미디", "로맨스")]
    alone = read(payload, wire(detail_intent="change", set=last))
    after = read(payload, wire(detail_intent="change", set=[covered, *last]))
    assert alone.interpretation["filters"] == {"genresAny": [53], "genresNone": [10749]}
    assert after.mark_errors == [] and after.interpretation == alone.interpretation
    assert after.changes == alone.changes and after.explicit == alone.explicit
    request = RagRequest.model_validate(payload)
    assert retrieval.build_spec(request, after) == retrieval.build_spec(request, alone)


@pytest.mark.parametrize("where", ["previous", "screen"])
def test_an_excluded_genre_held_by_the_sentence_and_the_screen_leaves_both(where):
    # 문장으로 정한 포함과 화면에서 고른 장르에 같은 이름이 있으면 둘 다 푼다(제외는 만들지 않는다).
    # 두면 풀어 달라는 장르가 화면 선택으로 검색에 남는다
    payload = carried(filters={"genresAny": [35, 53]}) | {"query": "코미디 쪽은 이제 그만 볼래"}
    rest = [GENRES[1]]
    if where == "screen":
        payload["conditions"] = {"genreIds": [GENRES[0], GENRES[2]]}
        rest = [GENRES[2]]
    result = read(payload, wire(detail_intent="change", set=[add("genres_none", "코미디")]), GENRE_LABELS)
    assert result.mark_errors == []
    state = result.interpretation
    assert state["filters"] == {"genresAny": [53]} and state["effectiveConditions"]["genreIds"] == rest
    assert state["conditionSources"]["effectiveConditions.genreIds"] == "CURRENT_TEXT"
    assert result.changes == {"released": {"genres_any": ["코미디"], "selected_genres": ["코미디"]}}
    spec = retrieval.build_spec(RagRequest.model_validate(payload), result)
    assert "genresNone" not in spec.filters and spec.conditions["genreIds"] == rest


@pytest.mark.parametrize("detail", ["new", "restart"])
def test_starting_over_that_releases_and_sets_the_same_genre_is_not_a_conflict(real, detail):  # noqa: F811
    # 새로 시작에서 이름을 적은 해제는 적용하지 않으므로 같은 장르를 새로 정하는 set과 부딪치지 않는다. 보류되면
    # 이전 제목 제외 안내가 반복된다. 새로 시작이 아니면 충돌 검사는 그대로다
    filters = {"genresAny": [53], "excludeTitles": ["어느 날"]}
    payload = follow("앞에서 말한 건 다 잊고 스릴러 영화로 새로 골라 줘", filters, code=EXCLUDE)
    marks = {"set": [put("media", "movie"), add("genres_any", "스릴러")], "release": [drop("genres_any", "스릴러")]}
    output = wire(intent="recommend", detail_intent=detail, **marks)
    result = read(payload, output)
    assert result.mark_errors == [] and result.changes == {}
    assert result.interpretation["filters"] == {"media": "movie", "genresAny": [53]}
    assert result.interpretation["conditionSources"]["filters.genresAny"] == "CURRENT_TEXT"
    searches(go(real, output, payload)[1])
    assert read(payload, wire(detail_intent="change", **marks)).mark_errors == ["RELEASE_SET_CONFLICT"]
    held = wire(intent="recommend", detail_intent=detail, release=[REF], set=marks["set"])
    assert read(payload, held).mark_errors == ["DETAIL_STRUCTURE"]


def test_a_genre_added_then_replaced_away_does_not_count_as_included_again():
    # 포함에 더했다가 통째로 바꿔 사라진 이름은 이번 문장이 포함한 것이 아니다. 제외로 적힌 그 장르가 이전 포함에
    # 살아 있으면 안 된다
    payload = follow("스릴러는 결과에서 빼고 공포로", {"genresAny": [53]})
    output = wire(
        detail_intent="change",
        set=[add("genres_all", "스릴러"), put("genres_all", "공포"), add("genres_none", "스릴러")],
    )
    result = read(payload, output)
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"genresAll": [27]}  # 이전에 포함이던 스릴러는 풀기만 한다
    assert "filters.genresAny" not in result.interpretation["conditionSources"]
    assert result.changes["released"] == {"genres_any": ["스릴러"]}
    kept = wire(
        detail_intent="change",
        set=[put("genres_any", "공포"), add("genres_any", "스릴러"), add("genres_none", "스릴러")],
    )
    # 이전부터 포함이던 스릴러를 다시 적은 것은 이번 문장의 포함이 아니다. 새로 포함한 공포만 남는다
    assert read(payload, kept).interpretation["filters"] == {"genresAny": [27]}


# 근거 구절 ------------------------------------------------------------------------------------

FRENCH_THRILLER = {
    "media": "movie",
    "genresAny": [53],
    "countries": ["FR"],
    "releaseYearMin": 1980,
    "releaseYearMax": 1989,
}
HORROR_1990S = {**FRENCH_THRILLER, "genresAny": [27], "releaseYearMin": 1990, "releaseYearMax": 1999}
TO_HORROR = [put("genres_any", "공포"), put("release_year_min", "1990"), put("release_year_max", "1999")]


def quoting(field, quote, *values):
    return {**drop(field, *values), "quote": quote}


def test_a_release_whose_quote_is_not_in_the_sentence_is_dropped_and_the_rest_applies():
    # 장르와 연대만 바꾸자는 말에 모델이 말에 없는 국가 해제를 표시한 모양
    payload = follow("1990년대 공포 쪽으로 틀어 보자", FRENCH_THRILLER)
    output = wire(detail_intent="change", set=TO_HORROR, release=[quoting("country", "프랑스는 빼고", "FR")])
    result = read(payload, output)
    assert result.mark_errors == []
    assert result.interpretation["filters"] == HORROR_1990S
    assert "released" not in result.changes


@pytest.mark.parametrize("quote", ["프랑스 조건은 빼고", "프랑스조건은빼고", " 프랑스  조건은, 빼고! "])
def test_a_release_whose_quote_is_in_the_sentence_applies_whatever_the_spacing_and_punctuation(quote):
    payload = follow("프랑스 조건은 빼고 1990년대 공포 쪽으로 틀어 보자", FRENCH_THRILLER)
    output = wire(detail_intent="release", set=TO_HORROR, release=[quoting("country", quote, "FR")])
    result = read(payload, output)
    assert result.mark_errors == [] and "countries" not in result.interpretation["filters"]
    assert result.changes["released"] == {"country": ["FR"]}


@pytest.mark.parametrize("quote", ["", " ", "로", "!!"])
def test_an_empty_or_one_letter_quote_is_no_ground_for_a_release(quote):
    payload = follow("1990년대 공포 쪽으로 틀어 보자", FRENCH_THRILLER)
    output = wire(detail_intent="change", set=TO_HORROR, release=[quoting("country", quote, "FR")])
    assert read(payload, output).interpretation["filters"]["countries"] == ["FR"]


def test_only_the_ungrounded_release_is_dropped_when_another_release_is_grounded():
    payload = follow("연도 조건은 풀어 줘", FRENCH_THRILLER)
    output = wire(
        detail_intent="release",
        release=[quoting("release_year", "연도 조건은 풀어 줘"), quoting("country", "나라도 풀어 줘", "FR")],
    )
    result = read(payload, output)
    assert result.interpretation["filters"] == {"media": "movie", "genresAny": [53], "countries": ["FR"]}
    assert set(result.changes["released"]) == {"release_year_min", "release_year_max"}


def test_a_release_only_answer_with_no_grounded_release_is_held_and_keeps_the_previous_conditions():
    payload = follow("공포물이 좋겠어", FRENCH_THRILLER)
    output = wire(detail_intent="release", release=[quoting("country", "프랑스는 빼고", "FR")])
    result = read(payload, output)
    assert result.mark_errors == ["DETAIL_STRUCTURE"]  # 풀겠다는 요약만 남고 풀 것이 없다: 이번 변경을 보류한다
    assert result.interpretation["filters"] == FRENCH_THRILLER


def test_an_ungrounded_pointing_release_after_a_notice_keeps_the_condition_and_repeats_the_notice(real):  # noqa: F811
    # 알아들었다는 말뿐인데 모델이 안내받은 조건의 해제를 표시한 모양
    payload = follow("아하 알겠어요", TV_EXCLUDE, code=EXCLUDE)
    output = wire(detail_intent="agree_unclear", release=[{**REF, "quote": "그 조건은 빼 줘"}])
    data = notice(go(real, output, payload)[1], EXCLUDE)
    assert data["interpretation"]["filters"]["excludeTitles"] == ["어느 날"]


@pytest.mark.parametrize("detail", ["new", "restart"])
@pytest.mark.parametrize("quote", ["그 조건은 빼 줘", "이전 조건은 그대로"])
def test_a_pointing_release_with_a_fresh_start_is_held_whether_or_not_its_quote_is_in_the_sentence(real, detail, quote):  # noqa: F811
    # 새로 시작과 지시어 해제는 함께 올 수 없는 표시다. 근거 없는 지시어를 먼저 버리면 어긋남이 사라져 이전 조건과
    # 안내를 버리는 재시작이 적용된다. 근거가 있든 없든 보류하고 이전 상태를 지킨다
    payload = follow("이전 조건은 그대로 두고 다시 골라 줘", TV_EXCLUDE, code=EXCLUDE)
    output = wire(intent="recommend", detail_intent=detail, release=[{**REF, "quote": quote}])
    assert read(payload, output).mark_errors == ["DETAIL_STRUCTURE"]
    data = notice(go(real, output, payload)[1], EXCLUDE)
    assert data["interpretation"]["filters"] == TV_EXCLUDE


@pytest.mark.parametrize("detail", ["new", "restart"])
def test_a_named_release_with_a_fresh_start_is_still_ignored_without_a_quote_in_the_sentence(detail):
    payload = follow("처음부터 다시, 공포 영화로", FRENCH_THRILLER)
    output = wire(
        intent="recommend",
        detail_intent=detail,
        set=[put("media", "movie"), put("genres_any", "공포")],
        release=[quoting("country", "프랑스는 빼고", "FR")],
    )
    result = read(payload, output)
    assert result.mark_errors == []
    assert result.interpretation["filters"] == {"media": "movie", "genresAny": [27]}


def test_a_release_without_a_quote_field_is_a_format_error():
    payload = follow("연도 조건은 풀어 줘", FRENCH_THRILLER)
    output = wire(detail_intent="release", release=[drop("release_year")])
    with pytest.raises(Exception) as caught:
        followup.interpreted(RagRequest.model_validate(payload), output, None, {"intent": None}, {})
    assert (caught.value.status, caught.value.code) == (502, "AI_UPSTREAM_ERROR")
