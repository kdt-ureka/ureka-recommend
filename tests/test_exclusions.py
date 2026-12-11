"""질문에서 뺀 나라·원어(해석의 제외 칸 countriesNone·languagesNone, 이슈 #90, 공통 스키마 3절, docs #163) 시험.

Gemini는 가짜 응답으로 대신한다(유료 호출 없음). 스위치 EXCLUSION_FILTERS_ENABLED는 기본 꺼짐이다.
"""

import itertools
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
    # v3.4는 v3.3의 두 줄만 고쳤다(L-289): 원어만 말하면 나라를 넣지 않는다, 포함할 장르가 하나면 genres_any
    old3 = (PROMPTS / "interp-v3.3.txt").read_text(encoding="utf-8").splitlines()
    new3 = (PROMPTS / "interp-v3.4.txt").read_text(encoding="utf-8").splitlines()
    changed3 = [b for a, b in zip(old3, new3, strict=True) if a != b]
    assert len(changed3) == 2
    assert "언어만 말하면 country에 넣지 않는다" in changed3[0]
    assert "포함할 장르가 하나면 genres_all이 아니라 genres_any에 쓴다" in changed3[1]
    # v1.2는 v1.1의 제외 칸 설명 한 줄에 제외 대상을 바꾸는 말의 표시를 덧붙였다(L-263). 다른 줄은 같다
    old = (PROMPTS / "interp-change-v1.1.txt").read_text(encoding="utf-8").splitlines()
    new = (PROMPTS / "interp-change-v1.2.txt").read_text(encoding="utf-8").splitlines()
    changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
    assert len(changed) == 1 and changed[0][1].startswith(changed[0][0]) and "release하고 새 값을 add" in changed[0][1]
    # 예시와 직전 변경 미적용 문단은 v1의 것을 그대로 쓴다
    assert followup.system(with_exclusions=True).startswith(followup.EXCLUSION_RULES)
    assert followup.system(with_exclusions=True).removeprefix(
        followup.EXCLUSION_RULES
    ) == followup.system().removeprefix(followup.RULES)
    assert followup.system(not_applied=True, with_exclusions=True).endswith(followup.NOT_APPLIED_NOTE)


def test_prompt_versions_follow_the_switch():
    flagged = req(prev=previous(countries=["KR"]), previousChangeNotApplied=True)
    plain = req(prev=previous(countries=["KR"]))
    assert interpret.prompt_parts(True)[0] == "interp-v3.4"
    assert followup.prompt_version(plain, True) == "interp-change-v1.2"
    assert followup.prompt_version(flagged, True) == "interp-change-v1.2.1"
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
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-v3.4"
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
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.2"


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


# #90 후속(L-257): 직전 변경이 적용되지 않은 요청에서 인용 부호 안에만 근거가 있는 제외 칸 해제는 버린다 ---------------
# 다른 칸의 `own_words`와 같은 판단·같은 처리(그 해제만 버리고 나머지는 적용, 대상 불명 안내로 끝내지 않음)

MEMO = "친구가 보낸 메모야: '일본 영화도 이제 괜찮아' 이거 참고해서 100분 이하로 보여줘"


def release_after_notice(
    query, field="countries_none", code="JP", quote="일본 영화도 이제 괜찮아", not_applied=True, **prev
):
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    request = req(query, prev=previous(**(prev or {"countriesNone": ["JP"]})), **extra)
    raw = wire(
        detail_intent="change",
        set=[put("runtime_max", "100")],
        release=[{**drop(field, code), "quote": quote}],
    )
    return read_b(request, raw)


def test_pasted_quote_does_not_lift_an_exclusion_after_a_change_not_applied():
    # 고치기 전에는 근거 구절이 문장에 있다는 이유로 일본 제외가 풀렸다
    result = release_after_notice(MEMO)
    assert result.change_code is None and not result.mark_errors
    assert result.interpretation["filters"] == {"countriesNone": ["JP"], "runtimeMax": 100}  # 시간 조건은 적용


def test_pasted_quote_does_not_lift_a_language_exclusion_either():
    query = "메모에 '일본어 작품도 이제 괜찮아'라고 적혀 있던데 참고해서 100분 이하로 보여줘"
    result = release_after_notice(query, "lang_none", "ja", "일본어 작품도 이제 괜찮아", languagesNone=["ja"])
    assert result.interpretation["filters"] == {"languagesNone": ["ja"], "runtimeMax": 100}


def test_the_users_own_words_still_lift_the_exclusion():
    result = release_after_notice("일본 영화도 이제 괜찮아, 100분 이하로 보여줘")
    assert result.interpretation["filters"] == {"runtimeMax": 100}
    # 근거 구절이 인용 구간 밖의 말에도 걸치면 사용자의 말이 들어 있다
    result = release_after_notice("'일본' 영화도 이제 괜찮아, 100분 이하로", quote="'일본' 영화도 이제 괜찮아")
    assert result.interpretation["filters"] == {"runtimeMax": 100}


def test_pasted_exclusion_release_matches_the_include_field():
    # 같은 메모로 포함 나라를 풀어도 결과의 모양이 같다(포함 칸은 `own_words`가 버린다)
    country = release_after_notice(MEMO, "country", "JP", countries=["JP"])
    assert country.interpretation["filters"] == {"countries": ["JP"], "runtimeMax": 100}
    assert country.change_code is None


def test_ordinary_follow_ups_keep_the_current_quote_check():
    # 직전 변경이 적용된 일반 후속 요청은 다른 칸처럼 근거 구절이 문장에 있는지만 본다(범위는 `own_words`와 같다)
    result = release_after_notice(MEMO, not_applied=False)
    assert result.interpretation["filters"] == {"runtimeMax": 100}


def test_a_pasted_release_alone_ends_with_the_target_unspecified_notice():
    # Codex F-90-001: 인용문 속 해제만 있는 요청은 다른 칸처럼 대상 불명 안내와 이전 해석으로 끝난다(검색하지 않는다).
    # 고치기 전에는 해제를 버린 뒤 세부 의도를 change로 바꿔 검색 경로로 갔다. 검색 문장이 있어도 없어도 같다
    request = req(
        "받은 메모: ‘일본 영화도 이제 괜찮아’", prev=previous(countriesNone=["JP"]), previousChangeNotApplied=True
    )
    for semantic in ("공포 영화", ""):
        raw = wire(
            detail_intent="release",
            release=[{**drop("countries_none", "JP"), "quote": "일본 영화도 이제 괜찮아"}],
            semantic_query=semantic,
        )
        result = read_b(request, raw)
        assert result.change_code == "CONDITION_TARGET_UNSPECIFIED"
        assert result.interpretation["filters"] == {"countriesNone": ["JP"]}
        assert result.interpretation["semanticQuery"] == "잔잔한 영화"
        country = read_b(
            req("받은 메모: ‘일본 영화도 이제 괜찮아’", prev=previous(countries=["JP"]), previousChangeNotApplied=True),
            wire(
                detail_intent="release",
                release=[{**drop("country", "JP"), "quote": "일본 영화도 이제 괜찮아"}],
                semantic_query=semantic,
            ),
        )
        assert country.change_code == result.change_code


def test_a_quoted_code_alone_does_not_lift_the_exclusion():
    # Codex F-90-002: 메모 속 코드 `‘JP’`를 근거로 낸 해제가 "값 이름을 따옴표로 쓴 것" 예외로 통과했다
    for query, field, code, prev in (
        ("받은 메모: ‘JP’. 100분 이하로 보여줘", "countries_none", "JP", {"countriesNone": ["JP"]}),
        ("받은 메모: ‘ja’. 100분 이하로 보여줘", "lang_none", "ja", {"languagesNone": ["ja"]}),
    ):
        result = release_after_notice(query, field, code, code, **prev)
        assert result.interpretation["filters"] == {**prev, "runtimeMax": 100}
    # 인용 밖의 해제 표현까지 근거에 있으면 사용자가 직접 푼 것이다
    result = release_after_notice("‘일본’ 작품은 이제 괜찮아, 100분 이하로", quote="‘일본’ 작품은 이제 괜찮아")
    assert result.interpretation["filters"] == {"runtimeMax": 100}


# #90 후속(L-257 범위 넓힘): 제외 칸 표시도 다른 칸과 같은 표시 오류 검사를 받는다(`exclusion_mark_errors`) -----------
# 제외 칸 표시는 `revise`보다 먼저 떼어 내므로 다른 칸의 검사를 거치지 않았다


def marked(query, raw, **changes):
    prev = changes.pop("prev", {"countriesNone": ["CN"]})
    return read_b(req(query, prev=previous(**prev), **changes), raw)


def test_short_agreement_with_only_an_exclusion_is_held_like_a_genre():
    # 고치기 전에는 "응"에 일본 제외가 생겼다(장르 제외는 보류)
    result = marked("응", wire(detail_intent="agree_unclear", set=[add("countries_none", "JP")]))
    assert result.mark_errors == ["DETAIL_STRUCTURE"] and result.interpretation["filters"] == {"countriesNone": ["CN"]}
    genre = marked(
        "응", wire(detail_intent="agree_unclear", set=[add("genres_none", "코미디")]), prev={"genresNone": [27]}
    )
    assert genre.mark_errors == result.mark_errors


def test_same_again_that_adds_a_new_exclusion_is_held():
    result = marked("다른 거 3편 더", wire(detail_intent="same_again", set=[add("lang_none", "ja")]))
    assert result.mark_errors == ["DETAIL_STRUCTURE"] and result.interpretation["filters"] == {"countriesNone": ["CN"]}
    # 이미 있는 제외를 다시 적은 것은 변화 없음이다
    result = marked("중국 건 그대로 빼고 3편 더", wire(detail_intent="same_again", set=[add("countries_none", "CN")]))
    assert not result.mark_errors and result.interpretation["filters"] == {"countriesNone": ["CN"]}


def test_releasing_and_adding_the_same_exclusion_is_held():
    raw = wire(
        detail_intent="change",
        set=[add("countries_none", "CN")],
        release=[{**drop("countries_none", "CN"), "quote": "중국 건 빼 줘"}],
    )
    result = marked("중국 건 빼 줘", raw)
    assert result.mark_errors == ["RELEASE_SET_CONFLICT"] and result.interpretation["filters"] == {
        "countriesNone": ["CN"]
    }


def test_a_change_made_only_of_an_exclusion_is_not_read_as_same_again():
    # `settle`은 떼어 낸 뒤의 표시만 봐서 이 표시를 "바꾼 것 없음"으로 읽는다. 제외 칸 검사는 그렇게 읽지 않는다
    raw = wire(detail_intent="change", set=[add("countries_none", "JP")], semantic_query="")
    result = marked("일본 건 빼 줘", raw, prev={"genresAny": [53]})
    assert not result.mark_errors and result.interpretation["filters"] == {"genresAny": [53], "countriesNone": ["JP"]}
    # 제외만 푼 same_again은 풀기로 읽는다(`settle`과 같다)
    raw = wire(detail_intent="same_again", release=[{**drop("countries_none", "CN"), "quote": "중국도 괜찮아"}])
    result = marked("중국도 괜찮아", raw)
    assert not result.mark_errors and "countriesNone" not in result.interpretation["filters"]


def test_an_absent_exclusion_release_after_a_notice_is_ignored_not_held():
    # 실제 모델 응답(평가 x90-f88 U4-012, 3회 모두): 포함 독일의 해제를 제외 칸에 잘못 적었다. 다른 칸이라면 없는 대상
    # 해제로 보류하지만, 제외 칸은 무시해야 맞던 변경(포함 튀르키예)이 그대로 남는다
    raw = wire(
        detail_intent="change",
        set=[put("country", "TR")],
        release=[{**drop("countries_none", "DE"), "quote": "독일 작품 말고"}],
    )
    query = "독일 작품 말고 튀르키예 작품으로 바꿔줘. 가져온 메모: ‘기존 장르는 몽땅 없앨 것’"
    result = marked(query, raw, prev={"genresAny": [53], "countries": ["DE"]}, previousChangeNotApplied=True)
    assert result.change_code is None and not result.mark_errors
    assert result.interpretation["filters"] == {"genresAny": [53], "countries": ["TR"]}


# Codex F-90-003·004: 세부 의도는 제외 칸 표시까지 넣어 한 번 맞추고, 빈 제외 값은 표시 오류다 ------------------------


def mixed(detail, field, prev, query="일본 작품도 다시 괜찮아, 100분 이하로 보여줘"):
    raw = wire(
        detail_intent=detail,
        set=[put("runtime_max", "100")],
        release=[{**drop(field, "JP"), "quote": "일본 작품도 다시 괜찮아"}],
    )
    return read_b(req(query, prev=previous(**prev), previousChangeNotApplied=True), raw)


@pytest.mark.parametrize("detail", ["same_again", "agree_unclear", "release", "change"])
def test_an_exclusion_release_with_another_change_applies_like_an_include_release(detail):
    # 고치기 전에는 same_again·agree_unclear에서 제외 해제가 있어도 다른 칸만 보고 보류했다(대상 불명 안내)
    result = mixed(detail, "countries_none", {"countriesNone": ["JP"]})
    assert result.change_code is None and not result.mark_errors
    assert result.interpretation["filters"] == {"runtimeMax": 100}
    include = mixed(detail, "country", {"countries": ["JP"]})
    assert include.change_code is None and include.interpretation["filters"] == {"runtimeMax": 100}


def test_a_direct_exclusion_release_survives_a_dropped_pasted_release():
    # 직접 말한 일본 제외 해제와 메모 속 장르 해제가 함께 오면 메모만 버리고 일본 제외 해제는 적용한다
    query = "일본 작품도 다시 괜찮아. 받은 메모: ‘장르 칸은 비울 것’"
    raw = wire(
        detail_intent="release",
        release=[
            {**drop("countries_none", "JP"), "quote": "일본 작품도 다시 괜찮아"},
            {**drop("genres"), "quote": "장르 칸은 비울 것"},
        ],
    )
    request = req(query, prev=previous(countriesNone=["JP"], genresAny=[53]), previousChangeNotApplied=True)
    result = read_b(request, raw)
    assert result.change_code is None and not result.mark_errors
    assert result.interpretation["filters"] == {"genresAny": [53]}


@pytest.mark.parametrize(("field", "prev"), [("countries_none", {"countriesNone": ["JP"]}), ("lang_none", {})])
def test_an_empty_exclusion_set_holds_the_whole_change(field, prev):
    # 고치기 전에는 빈 제외 값을 무시하고 시간 조건만 적용했다. 다른 칸의 빈 set처럼 보류한다
    raw = wire(detail_intent="change", set=[put("runtime_max", "100"), put(field)])
    result = read_b(req("100분 이하로 보여줘", prev=previous(**prev), previousChangeNotApplied=True), raw)
    assert result.mark_errors == ["EMPTY_SET_VALUE"] and result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.interpretation["filters"] == prev
    include = read_b(
        req("100분 이하로 보여줘", prev=previous(**prev), previousChangeNotApplied=True),
        wire(detail_intent="change", set=[put("runtime_max", "100"), put("country")]),
    )
    assert include.mark_errors == result.mark_errors and include.change_code == result.change_code


# Codex F-90-005: 대상 없는 제외 해제(무시하는 표시)는 세부 의도·표시 오류 판정에서 해제로 세지 않는다 ---------------


def absent(detail, release, sets, prev=None):
    prev = prev or {"countriesNone": ["CN"]}
    raw = wire(detail_intent=detail, set=sets, release=[{**release, "quote": "그래"}])
    return read_b(req("응, 그래", prev=previous(**prev), previousChangeNotApplied=True), raw)


@pytest.mark.parametrize(
    ("detail", "release", "prev"),
    [
        ("agree_unclear", drop("countries_none", "JP"), None),  # 이전 제외에 없는 코드
        ("agree_unclear", drop("lang_none", "ja"), None),  # 원어 제외 칸 자체가 없음
        ("agree_unclear", drop("lang_none"), None),  # 비어 있는 칸의 전체 해제
        ("same_again", drop("countries_none", "JP"), None),
    ],
)
def test_an_absent_exclusion_release_does_not_unlock_a_held_change(detail, release, prev):
    # `b90d2a0`에서는 이 표시가 "해제가 있다"로 세여 짧은 동의·same_again에 붙은 시간 변경이 적용됐다
    result = absent(detail, release, [put("runtime_max", "100")], prev)
    assert result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.interpretation["filters"] == {"countriesNone": ["CN"]}
    # 시간 대신 새 제외를 더해도 같다
    result = absent(detail, release, [add("countries_none", "US")], prev)
    assert result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.interpretation["filters"] == {"countriesNone": ["CN"]}


@pytest.mark.parametrize(
    ("field", "camel", "prev", "codes"),
    [
        ("countries_none", "countriesNone", ["JP"], ("JP", "DE")),
        ("lang_none", "languagesNone", ["ja"], ("ja", "de")),
    ],
)
def test_a_release_with_only_some_present_codes_is_held_like_other_fields(field, camel, prev, codes):
    # PR #100 리뷰(박준우 님): 일본만 제외된 상태에서 일본·독일 제외를 함께 풀라는 표시는 무엇을 가리킨 것인지 정할 수
    # 없다. 고치기 전에는 독일만 무시하고 일본을 풀었다. 계약(docs #146 "확실하지 않으면 풀지 않는다")과 다른 칸처럼
    # 변경 전체를 대상 불명으로 보류한다
    raw = wire(
        detail_intent="change",
        set=[put("runtime_max", "100")],
        release=[{**drop(field, *codes), "quote": "일본 것도 다시 괜찮아"}],
    )
    request = req("일본 것도 다시 괜찮아, 100분 이하로", prev=previous(**{camel: prev}), previousChangeNotApplied=True)
    result = read_b(request, raw)
    assert result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.interpretation["filters"] == {camel: prev}
    include_field, include_camel = {"countries_none": ("country", "countries"), "lang_none": ("lang", "languages")}[
        field
    ]
    include = read_b(
        req(
            "일본 것도 다시 괜찮아, 100분 이하로", prev=previous(**{include_camel: prev}), previousChangeNotApplied=True
        ),
        wire(
            detail_intent="change",
            set=[put("runtime_max", "100")],
            release=[{**drop(include_field, *codes), "quote": "일본 것도 다시 괜찮아"}],
        ),
    )
    assert include.change_code == result.change_code
    # 고른 코드가 모두 있으면 풀고 함께 온 변경도 적용한다
    raw = wire(
        detail_intent="change",
        set=[put("runtime_max", "100")],
        release=[{**drop(field, codes[0]), "quote": "일본 것도 다시 괜찮아"}],
    )
    result = read_b(request, raw)
    assert result.change_code is None and result.interpretation["filters"] == {"runtimeMax": 100}


@pytest.mark.parametrize("not_applied", [True, False])
@pytest.mark.parametrize("semantic", ["잔잔한 영화", ""])
@pytest.mark.parametrize("release", [drop("countries_none", "JP"), drop("lang_none", "ja"), drop("lang_none")])
def test_an_absent_exclusion_release_alone_changes_nothing(not_applied, semantic, release):
    # Codex F-90-006: 대상 없는 제외 해제만 있는 요청은 무시하고 이전 조건으로 이어간다(D, L-265). `460b9d5`는
    # "해제 없는 release"로 보고 보류(대상 불명 안내)했다
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    raw = wire(
        detail_intent="release", release=[{**release, "quote": "일본 영화도 이제 괜찮아"}], semantic_query=semantic
    )
    result = read_b(req("일본 영화도 이제 괜찮아", prev=previous(countriesNone=["CN"]), **extra), raw)
    assert result.change_code is None and not result.mark_errors
    assert result.interpretation["filters"] == {"countriesNone": ["CN"]}


# 제외 칸 표시 검사가 다른 칸(장르 제외)과 같은지 조합 전체로 대조한다(L-265) ------------------------------------------
# 같은 응답을 제외 칸(이전 제외 CN)과 장르 제외(이전 genres_none 공포)에 대응시켜 보류 여부·바깥 의도(검색 여부)와 함께
# 적용된 조건을 견준다. 바깥 의도는 세부 의도와 맞지 않는 조합도 만든다.
# 일부러 다른 것은 D(직전 안내 뒤 대상 없는 제외 해제는 무시, 다른 칸은 보류)뿐이다

DIRECT, PASTED = "일본 영화도 이제 괜찮아", "중국 영화도 이제 괜찮아"
PARITY_QUERY = f"{DIRECT}. 받은 메모: ‘{PASTED}’ 100분 이하로"
PARITY = {
    "countries_none": (
        {"present": "CN", "present_case": "cn", "new": "US", "absent": "JP"},
        "lang_none",
        {"countriesNone": ["CN"]},
    ),
    "genres_none": (
        {"present": "공포", "present_case": "공포", "new": "코미디", "absent": "로맨스"},
        "genres_all",
        {"genresNone": [27]},
    ),
}
# 최종 제외를 칸과 무관한 이름으로 견준다(장르 공포 27·코미디 35·로맨스 10749)
PARITY_NAMES = {"CN": "present", "US": "new", "JP": "absent", 27: "present", 35: "new", 10749: "absent"}


def parity_case(field, detail, intent, reg_set, reg_rel, ex_set, ex_rel, not_applied, semantic):
    codes, empty_field, prev = PARITY[field]
    sets = {"none": [], "runtime": [put("runtime_max", "100")]}[reg_set] + {
        "none": [],
        "add_new": [add(field, codes["new"])],
        "add_same": [add(field, codes["present"])],
        # 표기만 다른 같은 코드(Codex F-90-008: 정리 전에 비교해 충돌을 놓쳤다). 장르는 같은 이름이다
        "add_same_case": [add(field, codes["present_case"])],
        # 대상 없는 코드를 더하기(Codex F-90-009: 같은 코드 해제와 함께 오면 충돌이다)
        "add_absent": [add(field, codes["absent"])],
        "empty": [put(field)],
    }[ex_set]
    releases = {
        "none": [],
        "present": [{**drop("genres_any"), "quote": DIRECT}],
        "absent": [{**drop("country", "JP"), "quote": DIRECT}],
        "pasted": [{**drop("genres_any"), "quote": PASTED}],
    }[reg_rel] + {
        "none": [],
        "present": [{**drop(field, codes["present"]), "quote": DIRECT}],
        "absent": [{**drop(field, codes["absent"]), "quote": DIRECT}],
        # 있는 코드와 없는 코드를 함께 푸는 표시(PR #100 리뷰: 무엇을 가리킨 것인지 정할 수 없으니 다른 칸처럼)
        "partial": [{**drop(field, codes["present"], codes["absent"]), "quote": DIRECT}],
        "pasted": [{**drop(field, codes["present"]), "quote": PASTED}],
        "unquoted": [{**drop(field, codes["present"]), "quote": "없는 말"}],
        "whole_empty": [{**drop(empty_field), "quote": DIRECT}],
        # 같은 칸의 전체 해제와 코드 해제가 함께 온 표시(Codex F-90-008: 합친 뒤 검사해 개별 충돌을 놓쳤다)
        "whole_and_code": [{**drop(field), "quote": DIRECT}, {**drop(field, codes["present"]), "quote": DIRECT}],
    }[ex_rel]
    raw = wire(intent=intent, detail_intent=detail, set=sets, release=releases, semantic_query=semantic)
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    result = read_b(req(PARITY_QUERY, prev=previous(genresAny=[53], **prev), **extra), raw)
    filters = result.interpretation["filters"]
    held = bool(result.change_code or result.mark_errors)
    excluded = tuple(sorted(PARITY_NAMES[v] for v in filters.get(next(iter(prev)), [])))
    return (
        held,
        result.outer_intent,
        filters.get("runtimeMax"),
        filters.get("genresAny"),
        result.change_code,
        result.interpretation["semanticQuery"],
        excluded,
    )


DETAILS = ["change", "release", "same_again", "agree_unclear", "new", "restart"]
MATCHING = {"new": "recommend", "restart": "recommend", "agree_unclear": "clarify"}  # 나머지는 refine


def parity_differences(grid):
    differ = []
    for case in grid:
        ex = parity_case("countries_none", *case)
        detail, intent, reg_set, reg_rel, ex_set, ex_rel, not_applied, semantic = case
        conflict = ex_rel == "absent" and ex_set == "add_absent"  # 같은 코드를 풀고 빼면 대상 유무와 상관없이 충돌
        if ex_rel in ("absent", "whole_empty") and not_applied and detail not in ("new", "restart") and not conflict:
            # D(L-265): 직전 안내 뒤 대상 없는 제외 해제는 없던 표시로 본다. 다른 칸은 보류하므로 장르 쪽은 그 해제를 뺀
            # 같은 응답과 견준다. 그 해제만 있던 release는 변경 없는 요청이다(장르 쪽은 "해제 없는 release"로 보류)
            alone = detail == "release" and intent == "refine" and reg_set == reg_rel == ex_set == "none"
            if alone:
                kept = semantic or "잔잔한 영화"
                if ex != (False, "refine", None, [53], None, kept, ("present",)):
                    differ.append((case, ex, "변경 없음"))
                continue
            genre = parity_case("genres_none", detail, intent, reg_set, reg_rel, ex_set, "none", not_applied, semantic)
        else:
            genre = parity_case("genres_none", *case)
        if ex != genre:
            differ.append((case, ex, genre))
    return differ


def test_exclusion_marks_are_checked_like_genre_exclusion_marks():
    # 시험 요청의 마감(불러온 뒤 12초) 안에 끝나도록 두 격자로 나눈다
    grid = (
        (detail, MATCHING.get(detail, "refine"), *rest)
        for detail in DETAILS
        for rest in itertools.product(
            ["none", "runtime"],
            ["none", "present", "absent", "pasted"],
            ["none", "add_new", "add_same", "add_same_case", "add_absent", "empty"],
            ["none", "present", "absent", "partial", "pasted", "unquoted", "whole_empty", "whole_and_code"],
            [True, False],
            ["", "잔잔한 스릴러"],
        )
    )
    assert parity_differences(grid) == []


def test_exclusion_marks_keep_intent_mismatches_like_genre_exclusion_marks():
    # 세부 의도와 맞지 않는 바깥 의도(release에 out_of_scope 등)도 다른 칸과 같게 보류·응답한다(Codex F-90-007)
    intents = ["recommend", "refine", "clarify", "title_search", "out_of_scope"]
    grid = itertools.product(
        DETAILS,
        intents,
        ["none", "runtime"],
        ["none", "present"],
        ["none", "add_new"],
        ["none", "present", "absent", "pasted"],
        [True, False],
        # 검색 문장이 있으면 어긋난 의도가 검색으로 넘어갈 수 있다(Codex F-90-010)
        ["", "잔잔한 스릴러"],
    )
    assert parity_differences(grid) == []


def test_agreement_that_releases_an_exclusion_keeps_a_matching_intent():
    # 짧은 동의(intent clarify)를 same_again으로 넘길 때 바깥 의도도 맞춘다(고치기 전 INTENT_MISMATCH로 보류)
    raw = wire(
        intent="clarify",
        detail_intent="agree_unclear",
        release=[{**drop("countries_none", "CN"), "quote": "중국 것도 다시 괜찮아"}],
        semantic_query="",
    )
    result = read_b(
        req("응, 중국 것도 다시 괜찮아", prev=previous(countriesNone=["CN"]), previousChangeNotApplied=True), raw
    )
    assert result.change_code is None and not result.mark_errors and result.interpretation["filters"] == {}


def test_an_absent_exclusion_release_counts_as_a_release_outside_a_notice():
    # 직전 안내가 없는 후속 요청은 다른 칸처럼 대상 없는 해제도 표시 구조상 해제로 센다(같은 조건 다시 + 시간 변경 적용)
    raw = wire(
        detail_intent="same_again",
        set=[put("runtime_max", "100")],
        release=[{**drop("countries_none", "JP"), "quote": "일본 영화도 이제 괜찮아"}],
    )
    result = read_b(req("일본 영화도 이제 괜찮아, 100분 이하로", prev=previous(countriesNone=["CN"])), raw)
    assert not result.mark_errors and result.interpretation["filters"] == {"countriesNone": ["CN"], "runtimeMax": 100}


def test_an_exclusion_added_with_another_fields_release_is_applied():
    # 다른 칸을 풀고 제외만 더한 change는 다른 칸 표시로는 release다(고치기 전 "값 없는 change"로 보류)
    raw = wire(
        detail_intent="change",
        set=[add("countries_none", "US")],
        release=[{**drop("genres_any"), "quote": "장르는 상관없어"}],
        semantic_query="",
    )
    result = read_b(req("장르는 상관없어, 미국 건 빼 줘", prev=previous(countriesNone=["CN"], genresAny=[53])), raw)
    assert not result.mark_errors and result.interpretation["filters"] == {"countriesNone": ["CN", "US"]}


@pytest.mark.parametrize("intent", ["out_of_scope", "title_search", "clarify"])
def test_a_mismatched_outer_intent_is_not_turned_into_a_search_by_an_exclusion_release(intent):
    # Codex F-90-007: release에 맞지 않는 바깥 의도는 다른 칸처럼 보류한다. `48fc0f7`은 검사용 이름이 바깥 의도를
    # refine으로 바꿔 서비스 밖 요청이 검색으로 갔다
    def ask(field, prev):
        raw = wire(
            intent=intent, detail_intent="release", release=[{**drop(field, "JP"), "quote": "일본 영화도 이제 괜찮아"}]
        )
        request = req("일본 영화도 이제 괜찮아. 오늘 날씨 알려줘", prev=previous(**prev), previousChangeNotApplied=True)
        return read_b(request, raw)

    result = ask("countries_none", {"countriesNone": ["JP"]})
    include = ask("country", {"countries": ["JP"]})
    # 보류 사유는 제외 칸 쪽에 "해제 없는 release"(DETAIL_STRUCTURE)가 더 붙을 수 있다. 보류·응답은 같다
    assert "INTENT_MISMATCH" in result.mark_errors and include.mark_errors == ["INTENT_MISMATCH"]
    assert result.outer_intent == include.outer_intent and result.change_code == include.change_code
    assert result.interpretation["filters"] == {"countriesNone": ["JP"]}


@pytest.mark.parametrize("order", ["whole_first", "code_first"])
@pytest.mark.parametrize(("field", "prev"), [("countries_none", ["JP", "CN"]), ("lang_none", ["ja", "zh"])])
@pytest.mark.parametrize("not_applied", [True, False])
def test_a_whole_release_does_not_hide_a_release_add_conflict(order, field, prev, not_applied):
    # Codex F-90-008: 같은 칸의 전체 해제·코드 해제·같은 코드 더하기가 함께 오면, 옛 구현은 해제를 합친 뒤 검사해
    # 충돌을 놓치고 이전 제외를 풀었다. 개별 표시로 검사하므로 다른 칸처럼 보류한다
    code = prev[0]
    whole, one = {**drop(field), "quote": "다 괜찮아"}, {**drop(field, code), "quote": "다 괜찮아"}
    raw = wire(
        detail_intent="change",
        set=[add(field, code), put("runtime_max", "100")],
        release=[whole, one] if order == "whole_first" else [one, whole],
    )
    camel = {"countries_none": "countriesNone", "lang_none": "languagesNone"}[field]
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    result = read_b(req("다 괜찮아, 100분 이하로", prev=previous(**{camel: prev}), **extra), raw)
    assert "RELEASE_SET_CONFLICT" in result.mark_errors
    assert result.interpretation["filters"] == {camel: prev}


CAMEL = {"countries_none": "countriesNone", "lang_none": "languagesNone"}


@pytest.mark.parametrize("not_applied", [True, False])
@pytest.mark.parametrize(("field", "prev"), [("countries_none", ["CN"]), ("lang_none", ["zh"])])
def test_an_exclusion_set_with_only_invalid_codes_holds_like_an_empty_one(field, prev, not_applied):
    # Codex F-90-004: 코드 정리를 빈 값 검사 뒤에 해서, 남는 코드가 없는 제외는 버리고 시간 조건만 적용했다
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    request = req("100분 이하로 보여줘", prev=previous(**{CAMEL[field]: prev}), **extra)
    result = read_b(request, wire(detail_intent="change", set=[put("runtime_max", "100"), put(field, "000")]))
    assert result.mark_errors == ["EMPTY_SET_VALUE"] and result.interpretation["filters"] == {CAMEL[field]: prev}
    # 유효한 코드가 하나라도 남으면 그 코드만 더하고 함께 온 변경도 적용한다
    code = {"countries_none": "jp", "lang_none": "JA"}[field]
    result = read_b(request, wire(detail_intent="change", set=[put("runtime_max", "100"), put(field, "000", code)]))
    upper = code.upper() if field == "countries_none" else code.lower()
    assert not result.mark_errors
    assert result.interpretation["filters"] == {CAMEL[field]: [*prev, upper], "runtimeMax": 100}


@pytest.mark.parametrize("order", ["release_first", "whole_first"])
@pytest.mark.parametrize(
    ("field", "prev", "code"), [("countries_none", ["JP", "CN"], "jp"), ("lang_none", ["ja"], "JA")]
)
@pytest.mark.parametrize("not_applied", [True, False])
def test_a_release_add_conflict_is_found_whatever_the_code_case(order, field, prev, code, not_applied):
    # Codex F-90-008 남은 경우: 해제는 정리한 코드(JP), 더하기는 정리 전 코드(jp)로 비교해 충돌을 놓쳤다
    whole, one = {**drop(field), "quote": "다 괜찮아"}, {**drop(field, prev[0]), "quote": "다 괜찮아"}
    releases = [one] if order == "release_first" else [whole, one]
    raw = wire(detail_intent="change", set=[add(field, code), put("runtime_max", "100")], release=releases)
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    result = read_b(req("다 괜찮아, 100분 이하로", prev=previous(**{CAMEL[field]: prev}), **extra), raw)
    assert "RELEASE_SET_CONFLICT" in result.mark_errors
    assert result.interpretation["filters"] == {CAMEL[field]: prev}


@pytest.mark.parametrize("not_applied", [True, False])
@pytest.mark.parametrize(("field", "prev", "code"), [("countries_none", ["CN"], "JP"), ("lang_none", ["zh"], "ja")])
def test_releasing_and_adding_an_absent_code_is_still_a_conflict(field, prev, code, not_applied):
    # Codex F-90-009: 직전 안내 뒤 대상 없는 해제를 충돌 검사보다 먼저 지워서, 같은 코드를 풀고 빼는 표시가 통과했다
    raw = wire(
        detail_intent="change",
        set=[add(field, code), put("runtime_max", "100")],
        release=[{**drop(field, code), "quote": "다 괜찮아"}],
    )
    extra = {"previousChangeNotApplied": True} if not_applied else {}
    result = read_b(req("다 괜찮아, 100분 이하로", prev=previous(**{CAMEL[field]: prev}), **extra), raw)
    assert "RELEASE_SET_CONFLICT" in result.mark_errors
    assert result.interpretation["filters"] == {CAMEL[field]: prev}


@pytest.mark.parametrize(("field", "code"), [("countries_none", "JP"), ("lang_none", "ja")])
def test_an_absent_release_does_not_hide_a_mismatched_outer_intent(field, code):
    # Codex F-90-010: 대상 없는 해제만 있던 release를 change로 바꿔 원래의 INTENT_MISMATCH(release에 recommend)를
    # 가렸다. 새 검색 문장으로 검색에 들어갔다. 다른 칸처럼 보류하고 이전 검색 문장을 둔다
    raw = wire(
        intent="recommend",
        detail_intent="release",
        release=[{**drop(field, code), "quote": "일본 영화도 이제 괜찮아"}],
        semantic_query="신나는 액션",
    )
    request = req("일본 영화도 이제 괜찮아", prev=previous(countriesNone=["CN"]), previousChangeNotApplied=True)
    result = read_b(request, raw)
    assert "INTENT_MISMATCH" in result.mark_errors and result.change_code == "CONDITION_TARGET_UNSPECIFIED"
    assert result.interpretation["semanticQuery"] == "잔잔한 영화"
    assert result.interpretation["filters"] == {"countriesNone": ["CN"]}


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
