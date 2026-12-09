"""질문에서 뺀 나라·원어(해석의 제외 칸 countriesNone·languagesNone, 이슈 #90, 공통 스키마 3절, docs #163) 시험.

Gemini는 가짜 응답으로 대신한다(유료 호출 없음). 스위치 EXCLUSION_FILTERS_ENABLED는 기본 꺼짐이다.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import exclusions, followup, interpret, retrieval
from app.config import Settings
from app.errors import SearchError
from app.interpret import Interpreted
from app.schemas import RagRequest
from tests.test_followup import add, drop, put, wire
from tests.test_interpret import model_output, post, real  # noqa: F401  (real은 pytest fixture)
from tests.test_rag_api import body, interpretation

PROMPTS = Path(interpret.__file__).parent / "prompts"
ON = Settings(_env_file=None, exclusion_filters_enabled=True)
OFF = Settings(_env_file=None)


def previous(intent="refine", semantic="잔잔한 영화", **filters):
    return interpretation(intent=intent, filters=filters, semanticQuery=semantic)


def req(query="일본 건 빼고 추천해 줘", prev=None, **changes) -> RagRequest:
    return RagRequest.model_validate(body(query=query, previousInterpretation=prev, **changes))


def out(intent="recommend", **filters):
    """지금 해석(전체 조건 다시 쓰기)의 모델 출력."""
    return model_output(intent=intent, filters=filters)


def read_a(request, raw, with_exclusions=True):
    """첫 요청·스위치를 끈 후속 요청 경로(interpret.py)의 최종 해석."""
    return interpret._interpreted(request, raw, None, {"intent": None}, with_exclusions).interpretation


def read_b(request, raw, with_exclusions=True):
    """변경 표시 경로(followup.py)의 결과."""
    return followup.interpreted(request, raw, None, {"intent": None}, {}, None, with_exclusions)


# 받기: 스위치와 상관없이 이전 해석의 두 칸을 받는다 -------------------------------------------------


def test_previous_interpretation_with_exclusions_is_accepted_whatever_the_switch():
    prev = previous(countriesNone=["JP", "CN"], languagesNone=["ja"])
    prev["conditionSources"] = {"filters.countriesNone": "CURRENT_TEXT", "filters.languagesNone": "CURRENT_TEXT"}
    request = req(prev=prev)
    assert request.previousInterpretation.filters.countriesNone == ["JP", "CN"]


@pytest.mark.parametrize(
    "filters",
    [
        {"countriesNone": ["jp"]},  # 나라는 대문자 두 글자
        {"countriesNone": ["JPN"]},
        {"languagesNone": ["JA"]},  # 원어는 소문자 두 글자
        {"countriesNone": ["JP", "JP"]},  # 중복
        {"languagesNone": None},  # 명시 null
    ],
)
def test_exclusion_fields_use_the_same_format_as_the_include_fields(filters):
    with pytest.raises(ValidationError):
        req(prev=previous(**filters))


# 스위치가 꺼져 있으면 모델 입력·응답 형식이 지금과 같다 ------------------------------------------------


def test_switch_off_keeps_the_current_prompts_and_schemas():
    assert OFF.exclusion_filters_enabled is False
    assert interpret.prompt_parts(False) == ("interp-v3.2.1", interpret.SYSTEM, interpret.RESPONSE_SCHEMA)
    assert not interpret.uses_exclusion_prompt(OFF, req())
    assert "countries_none" not in json.dumps(interpret.RESPONSE_SCHEMA)
    assert "countries_none" not in json.dumps(followup.RESPONSE_SCHEMA)
    assert followup.system() == followup.system(with_exclusions=False)
    assert "countries_none" not in followup.system() and "countries_none" not in interpret.SYSTEM


def test_switch_off_does_not_show_carried_exclusions_to_the_model():
    plain = req(prev=previous(countries=["KR"]))
    carried = req(prev=previous(countries=["KR"], countriesNone=["JP"], languagesNone=["ja"]))
    assert interpret.user_input(carried, {}) == interpret.user_input(plain, {})
    assert followup.user_input(carried, {}) == followup.user_input(plain, {})


def test_switch_on_shows_exclusions_in_the_previous_conditions():
    request = req(prev=previous(countries=["KR"], countriesNone=["JP"]))
    state = json.loads(interpret.previous_text(request.previousInterpretation, with_exclusions=True))
    assert state["filters"]["countries_none"] == ["JP"] and "lang_none" not in state["filters"]
    assert list(state["filters"]).index("countries_none") == list(state["filters"]).index("lang") + 1
    assert '"countries_none":["JP"]' in followup.user_input(request, {}, with_exclusions=True)


def test_empty_exclusions_are_not_shown_so_the_input_matches_the_switch_off_input():
    # 7단계 회귀: 빈 두 칸이 늘 붙은 입력에서 "같은 조건 다시"가 새 추천으로 바뀌었다. 제외가 없으면 입력이 같다
    request = req("한 편 더 보고 싶다", prev=previous(countries=["KR"]))
    assert interpret.user_input(request, {}, with_exclusions=True) == interpret.user_input(request, {})
    assert followup.user_input(request, {}, with_exclusions=True) == followup.user_input(request, {})


def test_new_prompts_only_add_the_exclusion_lines():
    def added(old, new):
        before = (PROMPTS / old).read_text(encoding="utf-8").splitlines()
        after = (PROMPTS / new).read_text(encoding="utf-8").splitlines()
        new_lines = [line for line in after if line not in before]
        assert all("_none" in line for line in new_lines)  # 더한 줄은 제외 칸 설명뿐이다
        assert [line for line in before if line not in after] == []  # 지운 줄이 없다
        return new_lines

    assert len(added("interp-v3.2.1.txt", "interp-v3.3.txt")) == 2
    assert len(added("interp-change-v1.txt", "interp-change-v1.1.txt")) == 1
    # 예시와 직전 변경 미적용 문단은 v1의 것을 그대로 쓴다
    assert followup.system(with_exclusions=True).startswith(followup.EXCLUSION_RULES)
    assert followup.system(with_exclusions=True).removeprefix(
        followup.EXCLUSION_RULES
    ) == followup.system().removeprefix(followup.RULES)
    assert followup.system(not_applied=True, with_exclusions=True).endswith(followup.NOT_APPLIED_NOTE)


def test_prompt_versions_follow_the_switch():
    flagged = req(prev=previous(countries=["KR"]), previousChangeNotApplied=True)
    plain = req(prev=previous(countries=["KR"]))
    assert interpret.prompt_parts(True)[0] == "interp-v3.3"
    assert followup.prompt_version(plain, True) == "interp-change-v1.1"
    assert followup.prompt_version(flagged, True) == "interp-change-v1.1.1"
    assert followup.prompt_version(plain) == "interp-change-v1"
    assert followup.prompt_version(flagged) == "interp-change-v1.0.1"


# 첫 요청·스위치를 끈 후속 요청(전체 조건 다시 쓰기) ----------------------------------------------------


def test_first_request_puts_excluded_countries_in_the_exclusion_field():
    state = read_a(req(), out(country=[], countries_none=["jp", " JP", "JPN", "일본"], lang_none=["CN", "zh"]))
    assert state["filters"] == {"countriesNone": ["JP"], "languagesNone": ["cn", "zh"]}
    assert state["conditionSources"]["filters.countriesNone"] == "CURRENT_TEXT"
    assert "filters.countries" not in state["conditionSources"]


def test_without_the_switch_the_same_output_fields_are_not_read():
    # 스위치가 꺼진 응답 형식에는 두 칸이 없다. 모델이 써도 형식이 맞으면 정리만 하고 담지 않는 일이 없게, 꺼진
    # 경로는 받은 값이 아니라 응답 형식으로 막는다(이 시험은 꺼진 경로에서도 정리 규칙이 같음을 본다)
    state = read_a(req(), out(country=["KR"]), with_exclusions=False)
    assert state["filters"] == {"countries": ["KR"]}


def test_one_question_naming_a_code_on_both_sides_keeps_the_exclusion():
    state = read_a(req("일본과 한국 영화 중 일본 건 빼고"), out(country=["JP", "KR"], countries_none=["JP"]))
    assert state["filters"] == {"countries": ["KR"], "countriesNone": ["JP"]}


def test_excluding_a_previously_included_country_narrows_the_include_list():
    request = req(prev=previous(countries=["JP"]))
    state = read_a(request, out("refine", country=["JP"], countries_none=["JP"]))
    assert state["filters"] == {"countriesNone": ["JP"]}
    assert set(state["conditionSources"]) == {"filters.countriesNone"}  # 빈 포함 칸은 출처와 함께 생략


def test_rewrite_prompt_releases_a_previous_exclusion_by_leaving_it_out():
    # 조건 전체를 다시 쓰는 제외 칸 프롬프트는 이전 제외를 옮겨 적지 않는 것으로 푼다(이 조합은 지금 쓰지 않는다:
    # 그 프롬프트는 첫 요청에만 쓴다). 옮겨 적은 채 포함에도 넣으면 모델이 풀지 않은 것이라 제외가 남는다(L-260)
    request = req("일본 영화로 바꿔 줘", prev=previous(countriesNone=["JP"]))
    assert read_a(request, out("refine", country=["JP"]))["filters"] == {"countries": ["JP"]}
    state = read_a(request, out("refine", country=["JP"], countries_none=["JP"]))
    assert state["filters"] == {"countriesNone": ["JP"]}


def test_carried_exclusion_keeps_its_previous_source():
    request = req("좀 더 짧은 걸로", prev=previous(countriesNone=["JP"]))
    state = read_a(request, out("refine", countries_none=["JP"], runtime_max=100))
    assert state["filters"]["countriesNone"] == ["JP"]
    assert state["conditionSources"]["filters.countriesNone"] == "PREVIOUS_INTERPRETATION"


def test_switch_off_refine_carries_previous_exclusions_unseen_by_the_model():
    request = req("좀 더 짧은 걸로", prev=previous(countriesNone=["JP"], languagesNone=["ja"]))
    state = read_a(request, out("refine", runtime_max=100), with_exclusions=False)
    assert state["filters"]["countriesNone"] == ["JP"] and state["filters"]["languagesNone"] == ["ja"]
    # 이번 질문이 포함으로 말하면 이어받은 제외를 이긴다
    state = read_a(req("일본 영화로", prev=previous(countriesNone=["JP"])), out("refine", country=["JP"]), False)
    assert state["filters"] == {"countries": ["JP"]}


def test_switch_off_new_recommendation_does_not_carry_exclusions():
    request = req("새로 추천해 줘", prev=previous(countriesNone=["JP"]))
    state = read_a(request, out("recommend", genres_any=["코미디"]), with_exclusions=False)
    assert "countriesNone" not in state["filters"]


@pytest.mark.parametrize("value", ["JP", [1], None])
def test_broken_exclusion_field_is_a_model_format_error(value):
    raw = out()
    raw["filters"]["countries_none"] = value
    with pytest.raises(SearchError) as error:
        read_a(req(), raw)
    assert error.value.code == "AI_UPSTREAM_ERROR"


def test_after_a_change_not_applied_the_excluded_code_is_not_merged_back():
    # 직전 변경이 적용되지 않은 요청은 지원 조건을 원소 단위로 보존한다. 이번 질문이 뺀 코드는 다시 합치지 않는다(5.1절)
    # "빼"가 든 문장은 이 경로(스위치를 끈 변경 표시)의 구현 전 동작에서 대상 불명 안내로 끝난다. "말고"는 지나간다
    request = req(
        "일본 말고 한국 작품으로 추천해 줘",
        prev=previous(countries=["JP", "KR"], languagesNone=["zh"]),
        previousChangeNotApplied=True,
    )
    state = read_a(request, out("refine", country=["KR"], countries_none=["JP"]))
    assert state["filters"]["countries"] == ["KR"] and state["filters"]["countriesNone"] == ["JP"]
    assert state["filters"]["languagesNone"] == ["zh"]  # 모델이 빠뜨린 이전 제외도 보존


# 후속 요청의 변경 표시 경로 ---------------------------------------------------------------------------


def test_marked_exclusion_is_added_and_narrows_the_previous_include_list():
    request = req(prev=previous(countries=["JP", "KR"], genresAny=[10749]))
    result = read_b(request, wire(detail_intent="change", set=[add("countries_none", "jp")]))
    assert result.interpretation["filters"] == {"countries": ["KR"], "genresAny": [10749], "countriesNone": ["JP"]}
    assert result.interpretation["conditionSources"]["filters.countriesNone"] == "CURRENT_TEXT"
    assert result.changes["added"]["countries_none"] == ["JP"] and not result.mark_errors


def test_marked_release_removes_the_exclusion_only_with_a_quote_from_the_sentence():
    request = req("일본 작품도 이제 괜찮아", prev=previous(countriesNone=["JP", "CN"]))
    raw = wire(detail_intent="release", release=[{**drop("countries_none", "JP"), "quote": "일본 작품도 이제 괜찮아"}])
    result = read_b(request, raw)
    assert result.interpretation["filters"] == {"countriesNone": ["CN"]} and not result.mark_errors
    assert result.changes["released"]["countries_none"] == ["JP"]
    # 근거 구절이 문장에 없으면 그 해제만 버리고 이전 값을 지킨다
    raw = wire(detail_intent="release", release=[{**drop("countries_none"), "quote": "중국도 괜찮아"}])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["JP", "CN"]}
    # 값이 빈 해제는 칸 전체를 푼다
    raw = wire(detail_intent="release", release=[{**drop("countries_none"), "quote": "이제 괜찮아"}])
    assert "countriesNone" not in read_b(request, raw).interpretation["filters"]


def test_replace_on_an_exclusion_field_only_adds():
    # 재검토 F-97-006·L-262: 제외 칸의 replace는 근거 구절이 없어 이전 제외를 지우지 않는다(더하기와 같다).
    # 이전 제외는 근거를 통과한 release로만 풀린다
    request = req("중국 말고 일본 걸 빼 줘", prev=previous(countriesNone=["CN"]))
    raw = wire(detail_intent="change", set=[put("countries_none", "JP")])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["CN", "JP"]}
    raw = wire(
        detail_intent="change",
        set=[put("countries_none", "JP")],
        release=[{**drop("countries_none", "CN"), "quote": "중국 말고"}],
    )
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["JP"]}


def test_changing_the_excluded_country_keeps_both_without_a_release():
    # 실제 모델 응답(cx5 X5-001·X5-002, 각 3회 모두 같음): 더하기만 내고 이전 제외는 풀지 않는다.
    # 고치기 전에도 같은 결과다(모델이 replace를 쓰지 않음). 원한 것보다 더 빠지는 쪽이다(L-262)
    request = req("중국 말고 일본 걸 빼 줘", prev=previous(countriesNone=["CN"]))
    raw = wire(detail_intent="change", set=[add("countries_none", "JP")])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["CN", "JP"]}
    request = req("중국어 말고 일본어로 된 걸 빼 줘", prev=previous(languagesNone=["zh", "cn"]))
    raw = wire(detail_intent="change", set=[add("lang_none", "ja")])
    assert read_b(request, raw).interpretation["filters"] == {"languagesNone": ["zh", "cn", "ja"]}


def test_replace_does_not_lift_a_previous_exclusion_without_a_quote():
    # 재검토 F-97-006 재현: "일본은 빼고 미국도 빼줘"에서 모델이 제외를 [US]로 통째로 바꾸고 포함에 일본을 넣으면
    # 고치기 전에는 일본 제외가 사라져 {"countries": ["KR", "JP"], "countriesNone": ["US"]}가 됐다
    request = req("한국과 일본 영화 중 일본은 빼고 미국도 빼줘", prev=previous(countriesNone=["JP"]))
    raw = wire(detail_intent="change", set=[put("country", "KR", "JP"), put("countries_none", "US")])
    expected = {"countries": ["KR"], "countriesNone": ["JP", "US"]}
    assert read_b(request, raw).interpretation["filters"] == expected
    # 근거가 문장에 없는 해제를 함께 내도 같다
    raw["release"] = [{**drop("countries_none", "JP"), "quote": "일본은 이제 괜찮아"}]
    assert read_b(request, raw).interpretation["filters"] == expected
    # 원어도 같다
    request = req("일본어랑 영어 중에 일본어는 빼고 프랑스어도 빼줘", prev=previous(languagesNone=["ja"]))
    raw = wire(detail_intent="change", set=[put("lang", "en", "ja"), put("lang_none", "fr")])
    assert read_b(request, raw).interpretation["filters"] == {"languages": ["en"], "languagesNone": ["ja", "fr"]}


def test_restart_drops_previous_exclusions():
    request = req("처음부터 다시, 미국 건 빼고", prev=previous(countriesNone=["JP"], genresAny=[10749]))
    raw = wire(intent="recommend", detail_intent="restart", set=[add("countries_none", "US")])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["US"]}
    # replace로 표시해도 같다(새로 시작은 이전 조건을 버린다)
    raw = wire(intent="recommend", detail_intent="restart", set=[put("countries_none", "US")])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["US"]}


def test_including_a_previously_excluded_country_in_the_marked_path():
    # 실제 모델 응답(cx4 X4-004, 3회 모두 같음): 일본 제외 칸을 풀고 포함을 일본으로 바꾼다
    request = req("일본 영화로 바꿔 줘", prev=previous(countriesNone=["JP"]))
    raw = wire(
        detail_intent="change",
        set=[put("country", "JP")],
        release=[{**drop("countries_none"), "quote": "일본 영화로 바꿔 줘"}],
    )
    assert read_b(request, raw).interpretation["filters"] == {"countries": ["JP"]}


def test_unmarked_exclusions_are_carried_and_held_marks_keep_them():
    request = req("좀 더 짧은 걸로", prev=previous(countriesNone=["JP"]))
    raw = wire(detail_intent="change", set=[put("runtime_max", "100")])
    assert read_b(request, raw).interpretation["filters"]["countriesNone"] == ["JP"]
    # 스위치를 끈 표시 경로도 이전 제외 칸을 이어받는다
    assert read_b(request, raw, with_exclusions=False).interpretation["filters"]["countriesNone"] == ["JP"]
    # 표시 오류로 변경 전체를 보류하면 제외 칸 표시도 적용하지 않는다
    raw = wire(detail_intent="agree_unclear", set=[add("countries_none", "CN"), put("runtime_max", "100")])
    result = read_b(request, raw)
    assert result.mark_errors and result.interpretation["filters"] == {"countriesNone": ["JP"]}


def test_marked_exclusion_names_are_a_format_error_when_the_switch_is_off():
    request = req(prev=previous(countries=["KR"]))
    with pytest.raises(SearchError) as error:
        read_b(request, wire(detail_intent="change", set=[add("countries_none", "JP")]), with_exclusions=False)
    assert error.value.code == "AI_UPSTREAM_ERROR"


@pytest.mark.parametrize(
    "item",
    [
        {"field": "countries_none", "op": "add", "value": "JP"},
        {"field": "countries_none", "op": "drop", "value": ["JP"]},
        {"field": "countries_none", "op": "add", "value": ["JP"], "extra": 1},
    ],
)
def test_broken_exclusion_marks_are_a_format_error(item):
    with pytest.raises(SearchError):
        read_b(req(prev=previous(countries=["KR"])), wire(detail_intent="change", set=[item]))


def test_schema_with_exclusions_only_adds_two_field_names():
    def fields(schema, part):
        return schema["properties"][part]["items"]["properties"]["field"]["enum"]

    for part in ("set", "release"):
        expected = [*fields(followup.RESPONSE_SCHEMA, part), *exclusions.WIRE]
        assert fields(followup.EXCLUSION_RESPONSE_SCHEMA, part) == expected
    base_filters = interpret.RESPONSE_SCHEMA["properties"]["filters"]["properties"]
    on_filters = interpret.EXCLUSION_RESPONSE_SCHEMA["properties"]["filters"]
    assert [name for name in on_filters["properties"] if name not in base_filters] == ["countries_none", "lang_none"]
    assert on_filters["required"] == list(on_filters["properties"])


# 검색 입력과 모델 호출 --------------------------------------------------------------------------------


def test_search_input_leaves_out_exclusions():
    state = interpretation(filters={"countries": ["KR"], "countriesNone": ["JP"], "languagesNone": ["ja"]})
    spec = retrieval.build_spec(req(), Interpreted(state, "", [], None))
    assert spec.filters == {"countries": ["KR"]}


def test_model_call_uses_the_exclusion_prompt_only_when_switched_on(real):  # noqa: F811
    fakes, client = real([out(intent="out_of_scope")], exclusion_filters_enabled=True)
    data = post(client, body(query="오늘 날씨 어때?")).json()
    call = fakes.gemini_calls[0]
    assert call["systemInstruction"]["parts"][0]["text"] == interpret.EXCLUSION_SYSTEM
    assert "countries_none" in call["generationConfig"]["responseSchema"]["properties"]["filters"]["properties"]
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-v3.3"
    fakes, client = real([out(intent="out_of_scope")])
    data = post(client, body(query="오늘 날씨 어때?")).json()
    assert fakes.gemini_calls[0]["systemInstruction"]["parts"][0]["text"] == interpret.SYSTEM
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-v3.2.1"


def test_marked_path_call_uses_the_exclusion_prompt_when_both_switches_are_on(real):  # noqa: F811
    raw = wire(intent="out_of_scope", detail_intent="out_of_scope", semantic_query="")
    fakes, client = real([raw], exclusion_filters_enabled=True, followup_marks_enabled=True)
    payload = body(query="오늘 날씨 어때?", previousInterpretation=previous(countriesNone=["JP"]))
    data = post(client, payload).json()
    call = fakes.gemini_calls[0]
    assert call["systemInstruction"]["parts"][0]["text"].startswith(followup.EXCLUSION_RULES)
    assert '"countries_none":["JP"]' in call["contents"][0]["parts"][0]["text"]
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.1"


# 광둥어 --------------------------------------------------------------------------------------------


def test_excluding_chinese_also_excludes_cantonese_when_newly_said():
    state = read_a(req("중국어로 된 건 빼 줘"), out(lang_none=["zh"]))
    assert state["filters"]["languagesNone"] == ["zh", "cn"]
    result = read_b(
        req("중국어로 된 건 빼 줘", prev=previous()), wire(detail_intent="change", set=[add("lang_none", "zh")])
    )
    assert result.interpretation["filters"]["languagesNone"] == ["zh", "cn"]


def test_cantonese_is_not_added_back_once_released():
    # 이전부터 zh가 있던 대화에서 광둥어만 풀었으면 다시 더하지 않는다
    request = req("광둥어 작품은 괜찮아", prev=previous(languagesNone=["zh", "cn"]))
    raw = wire(detail_intent="release", release=[{**drop("lang_none", "cn"), "quote": "광둥어 작품은 괜찮아"}])
    assert read_b(request, raw).interpretation["filters"]["languagesNone"] == ["zh"]
    state = read_a(
        req("좀 더 짧게", prev=previous(languagesNone=["zh"])), out("refine", lang_none=["zh"], runtime_max=90)
    )
    assert state["filters"]["languagesNone"] == ["zh"]


def test_cantonese_rule_only_touches_the_exclusion_field():
    state = read_a(req("중국어 영화로 추천해 줘"), out(lang=["zh"]))
    assert state["filters"] == {"languages": ["zh"]}


# 안전장치: 조건 전체 다시 쓰기 경로의 후속 요청은 스위치를 켜도 지금 프롬프트 -------------------------------------


def test_rewrite_path_uses_the_exclusion_prompt_only_for_first_requests():
    assert interpret.uses_exclusion_prompt(ON, req()) is True
    assert interpret.uses_exclusion_prompt(ON, req(prev=previous(countriesNone=["JP"]))) is False
    assert interpret.uses_exclusion_prompt(ON, req(prev=previous(intent="clarify"))) is False


def test_follow_up_without_marks_keeps_the_current_prompt_and_carries_exclusions(real):  # noqa: F811
    fakes, client = real([out("out_of_scope")], exclusion_filters_enabled=True)
    payload = body(query="한 편 더 보고 싶다", previousInterpretation=previous(countriesNone=["JP"], countries=["KR"]))
    data = post(client, payload).json()
    call = fakes.gemini_calls[0]
    assert call["systemInstruction"]["parts"][0]["text"] == interpret.SYSTEM
    assert call["generationConfig"]["responseSchema"] == interpret.RESPONSE_SCHEMA
    request = RagRequest.model_validate(payload)
    plain = req("한 편 더 보고 싶다", prev=previous(countries=["KR"]))
    assert call["contents"][0]["parts"][0]["text"] == interpret.user_input(plain, {})  # main과 같은 입력
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-v3.2.1"
    # 이 경로의 refine은 코드가 이전 제외 칸을 이어받는다
    state = read_a(request, out("refine", country=["KR"]), with_exclusions=False)
    assert state["filters"]["countriesNone"] == ["JP"]


# 리뷰 F-97-001: 근거 없는 제외 칸 해제는 다른 칸의 근거 없는 해제와 같게 다룬다 ------------------------------------


def unquoted_exclusion_release(**changes):
    request = req("100분 이하로 해줘", prev=previous(countriesNone=["JP"]), **changes)
    raw = wire(
        detail_intent="change",
        set=[put("runtime_max", "100")],
        release=[{**drop("countries_none", "JP"), "quote": "일본도 괜찮아"}],  # 문장에 없는 근거
    )
    return read_b(request, raw)


def test_unquoted_exclusion_release_after_change_not_applied_holds_the_whole_change():
    # 직전 변경이 적용되지 않은 요청: 일부만 적용하면 무엇이 적용됐는지 알 수 없어 대상 불명 안내로 끝낸다(5.1절).
    # 같은 상황의 근거 없는 country 해제와 결과가 같아야 한다
    result = unquoted_exclusion_release(previousChangeNotApplied=True)
    assert result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.changes == {"held": {"all": True}}
    assert result.interpretation["filters"] == {"countriesNone": ["JP"]}  # 이전 해석 그대로
    country = read_b(
        req("100분 이하로 해줘", prev=previous(countries=["JP"]), previousChangeNotApplied=True),
        wire(
            detail_intent="change",
            set=[put("runtime_max", "100")],
            release=[{**drop("country", "JP"), "quote": "일본도 괜찮아"}],
        ),
    )
    assert (country.change_code, country.changes) == (result.change_code, result.changes)


def test_unquoted_exclusion_release_in_an_ordinary_follow_up_drops_only_that_release():
    result = unquoted_exclusion_release()
    assert result.change_code is None
    assert result.interpretation["filters"] == {"countriesNone": ["JP"], "runtimeMax": 100}


def test_split_exclusions_reports_dropped_releases():
    raw = wire(release=[{**drop("countries_none", "JP"), "quote": "없는 말"}])
    assert followup.split_exclusions(raw, "100분 이하로 해줘")[3] is True
    raw = wire(release=[{**drop("countries_none", "JP"), "quote": "일본도 괜찮아"}])
    assert followup.split_exclusions(raw, "일본도 괜찮아")[3] is False


# PR #97 리뷰(박준우 님)·재검토(F-97-004, L-260): 모델이 제외 칸을 보는 경로에서 겹치면 제외가 남는다 ----------------
# 이전 제외는 모델의 해제 표시(release)로만 풀린다. 모델이 이미 있는 제외를 다시 표시했는지는 따지지 않는다
# (프롬프트 규칙 11이 이미 있는 값을 다시 쓰지 말라고 해서 믿을 수 없는 신호다)


def test_re_excluding_a_previously_excluded_country_in_the_same_question_keeps_the_exclusion():
    # 이전에 일본을 뺀 대화에서 "한국과 일본 영화 중 일본 건 빼고": 포함 KR, 제외 JP가 남아야 한다.
    # 처음 구현에서는 이전 제외에 JP가 있다는 이유로 포함 쪽이 이겨 {"countries": ["KR", "JP"]}가 됐다
    request = req("한국과 일본 영화 중 일본 건 빼고 추천해 줘", prev=previous(countriesNone=["JP"]))
    raw = wire(detail_intent="change", set=[add("country", "KR", "JP"), add("countries_none", "JP")])
    assert read_b(request, raw).interpretation["filters"] == {"countries": ["KR"], "countriesNone": ["JP"]}


def test_overlap_keeps_the_exclusion_even_when_the_model_does_not_mark_it_again():
    # 재검토 F-97-004: 모델이 이미 있는 일본 제외를 다시 표시하지 않고(cx4 X4-001에서 3회 중 3회) 포함에 일본을 넣어도
    # 일본 제외가 남는다. L-258 규칙(다시 표시했을 때만 제외)에서는 {"countries": ["KR", "JP"]}가 됐다
    request = req("한국과 일본 영화 중 일본 건 빼고 추천해 줘", prev=previous(countriesNone=["JP"]))
    raw = wire(detail_intent="change", set=[add("country", "KR", "JP")])
    assert read_b(request, raw).interpretation["filters"] == {"countries": ["KR"], "countriesNone": ["JP"]}


def test_overlap_keeps_the_language_exclusion_even_when_the_model_does_not_mark_it_again():
    request = req("일본어랑 영어 중에 일본어는 빼고", prev=previous(languagesNone=["ja"]))
    raw = wire(detail_intent="change", set=[add("lang", "en", "ja")])
    assert read_b(request, raw).interpretation["filters"] == {"languages": ["en"], "languagesNone": ["ja"]}
    # 다시 표시해도 같다
    raw = wire(detail_intent="change", set=[add("lang", "en", "ja"), add("lang_none", "ja")])
    assert read_b(request, raw).interpretation["filters"] == {"languages": ["en"], "languagesNone": ["ja"]}


def test_a_previous_exclusion_is_lifted_only_by_a_release_mark():
    # 포함만 표시하고 풀지 않으면 제외가 남는다(남은 위험: 모델이 해제를 빠뜨리면 원한 나라가 빠진다. L-260).
    # 해제를 표시하면 포함이 남는다(원어도 같다)
    request = req("일본 영화로 바꿔 줘", prev=previous(countriesNone=["JP"], languagesNone=["ja"]))
    raw = wire(detail_intent="change", set=[put("country", "JP"), put("lang", "ja")])
    assert read_b(request, raw).interpretation["filters"] == {"countriesNone": ["JP"], "languagesNone": ["ja"]}
    raw = wire(
        detail_intent="change",
        set=[put("country", "JP"), put("lang", "ja")],
        release=[
            {**drop("countries_none", "JP"), "quote": "일본 영화로 바꿔 줘"},
            {**drop("lang_none", "ja"), "quote": "일본 영화로 바꿔 줘"},
        ],
    )
    assert read_b(request, raw).interpretation["filters"] == {"countries": ["JP"], "languages": ["ja"]}


def test_held_marks_keep_the_previous_interpretation():
    # 표시 오류로 변경 전체를 보류하면 이번 표시는 적용하지 않는다(이전 해석 그대로)
    request = req("응", prev=previous(countriesNone=["JP"]))
    raw = wire(detail_intent="agree_unclear", set=[add("countries_none", "JP"), add("country", "JP")])
    result = read_b(request, raw)
    assert result.mark_errors and result.interpretation["filters"] == {"countriesNone": ["JP"]}


def test_resolve_overlap_rule_directly():
    filters = {"countries": ["KR", "JP"], "countriesNone": ["JP"]}
    before = {"countriesNone": ["JP"]}
    # 모델이 제외 칸을 못 보는 경로(코드가 이어받음): 새 포함이 이어받은 제외를 이긴다(풀 방법이 그것뿐)
    assert exclusions.resolve(filters, before, model_sees_exclusions=False) == {"countries": ["KR", "JP"]}
    # 모델이 제외 칸을 보는 경로: 겹치면 제외가 남는다
    expected = {"countries": ["KR"], "countriesNone": ["JP"]}
    assert exclusions.resolve(filters, before, model_sees_exclusions=True) == expected
    # 이번 질문이 새로 뺀 코드는 어느 경로든 제외가 남는다
    assert exclusions.resolve(filters, {"countries": ["JP"]}, model_sees_exclusions=False) == expected
