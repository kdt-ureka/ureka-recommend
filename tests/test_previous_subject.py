"""이전 조건의 인물·기준 작품을 이어 가지 않는 후속 요청(이슈 #125, 결정 L-351·L-355) 시험.

Gemini·임베딩·content·DB 함수는 모두 가짜이고 합성 데이터만 쓴다(외부 호출 없음). 같은 대화에서 인물로 추천받은 뒤
다른 주제를 부탁하면 앞의 인물 조건이 남아 0건이 되던 문제다. 이전 조건에 인물이나 기준 작품이 있는 일반 후속
요청에만, 이번 말이 그것을 이어 가는지를 해석과 따로 묻는다. 모델이 이어 가지 않는다고 답하면 코드가 그 둘만 푼다.
가짜 Gemini의 응답 순서는 해석, 묻는 호출이다.
"""

import asyncio

import httpx
import pytest

from app import followup, interpret, revise
from app.main import app
from app.schemas import RagRequest
from tests.test_followup import add, drop, put, user_of, wire
from tests.test_plot_search import PROMPTS, post, system_of, valid, world  # noqa: F401
from tests.test_rag_api import body, interpretation
from tests.test_reference_titles import TITLE_CAPABILITIES, probed, with_titles
from tests.test_search_v2 import make_result

ACTOR = "한서율"
TITLE = "모래시계 여관"


def state(semantic=f"{ACTOR}이 나오는 길지 않은 영화", **filters):
    """저장된 이전 해석: 문장에서 읽은 조건만 있다."""
    sources = {f"filters.{key}": "CURRENT_TEXT" for key in filters}
    return interpretation(filters=filters, semanticQuery=semantic, conditionSources=sources)


def request_of(**changes):
    return RagRequest.model_validate(body(**changes))


def results(spec):
    """검색 결과 0편. 이 시험들은 해석과 검색 입력만 본다(가짜 결과의 근거 값은 임의의 조건과 맞지 않는다)."""
    return with_titles(spec, make_result(spec, 0, 0, 0.0))


@pytest.fixture
def titles(monkeypatch):
    """기준 작품·제목 제외를 검색 함수가 지원하는 환경(운영과 같다). 스위치는 시험이 켠다."""
    monkeypatch.setattr(app.state, "search_probe", probed(TITLE_CAPABILITIES), raising=False)


# 언제 칸을 쓰는가 ------------------------------------------------------------------------------


def test_the_answer_field_is_asked_only_when_the_previous_conditions_name_a_person_or_a_reference_title():
    person = request_of(previousInterpretation=state(people=[ACTOR]))
    reference = request_of(previousInterpretation=state(referenceTitles=[TITLE], excludeTitles=[TITLE]))
    assert followup.asks_subject(person, True, True) and followup.asks_subject(reference, True, True)
    # 인물도 기준 작품도 없는 대화, 첫 요청
    assert not followup.asks_subject(
        request_of(previousInterpretation=state(media="movie", countries=["KR"])), True, True
    )
    assert not followup.asks_subject(request_of(), True, True)
    # 직전이 줄거리 찾기 결과인 요청, 스위치 조합이 다른 환경
    assert not followup.asks_subject(person, True, True, True)
    assert not followup.asks_subject(person, True, False) and not followup.asks_subject(person, False, True)


@pytest.mark.parametrize(
    "flags",
    [{"previousChangeNotApplied": True}, {"previousConditionNoticeCode": "TV_RUNTIME_UNSUPPORTED"}],
)
def test_requests_right_after_a_notice_are_not_asked(flags):
    """안내 직후와 직전 변경이 적용되지 않은 요청은 말하지 않은 조건을 유지한다(5.1절). 이 칸을 쓰지 않는다."""
    filters = {"people": [ACTOR], "media": "tv", "runtimeMax": 60}
    request = request_of(previousInterpretation=state(**filters), **flags)
    assert not followup.asks_subject(request, True, True)


def test_the_check_is_a_separate_short_call_sent_with_the_interpretation(world):  # noqa: F811
    """해석 호출은 지금(v1.5)과 글자 하나 다르지 않고, 이어 가는지 묻는 호출이 하나 더 나간다."""
    fake, client = world([wire(find_by="none"), {"answer": "keep"}], db_result=results)
    previous = state(people=[ACTOR, "곽이든"], referenceTitles=[TITLE], excludeTitles=[TITLE], media="movie")
    data = valid(post(client, body(query="다른 거", previousInterpretation=previous)))
    assert len(fake.gemini_calls) == 2
    main, check = fake.gemini_calls
    assert main["generationConfig"]["responseSchema"] == followup.PLOT_RESPONSE_SCHEMA
    assert system_of(fake).startswith(followup.PLOT_RULES) and "<이전 대상>" not in user_of(fake)
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.5"
    assert check["systemInstruction"]["parts"][0]["text"] == followup.SUBJECT_CHECK_SYSTEM
    assert check["generationConfig"]["responseSchema"] == followup.SUBJECT_CHECK_SCHEMA
    assert check["generationConfig"]["responseSchema"]["properties"]["answer"]["enum"] == ["keep", "drop"]
    sent = check["contents"][0]["parts"][0]["text"]
    assert sent == f"<이전 대상>인물: {ACTOR}, 곽이든 | 기준 작품: {TITLE}</이전 대상>\n<이번 말>다른 거</이번 말>"


def test_a_follow_up_without_a_person_or_reference_sends_no_check(world):  # noqa: F811
    """인물도 기준 작품도 없는 대화의 요청은 호출도 입력도 지금과 같다."""
    fake, client = world([wire(find_by="none")], db_result=results)
    previous = state(semantic="길지 않은 한국 영화", media="movie", countries=["KR"], runtimeMax=90)
    data = valid(post(client, body(query="예능 프로그램 추천해줘요", previousInterpretation=previous)))
    assert len(fake.gemini_calls) == 1
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.5"
    assert user_of(fake).splitlines()[-1].startswith("<직전 안내>")


def test_the_check_input_marks_a_missing_person_or_title():
    only_title = request_of(query="영화", previousInterpretation=state(referenceTitles=[TITLE], excludeTitles=[TITLE]))
    assert (
        followup.subject_input(only_title).splitlines()[0] == f"<이전 대상>인물: 없음 | 기준 작품: {TITLE}</이전 대상>"
    )


def test_only_keep_and_drop_are_read_from_the_check():
    assert interpret.previous_subject({"answer": "drop"}) == "drop"
    assert interpret.previous_subject({"answer": "keep"}) == "keep"
    assert interpret.previous_subject({"answer": "maybe"}) is None and interpret.previous_subject({}) is None


@pytest.mark.parametrize("failure", [httpx.Response(500), httpx.Response(200, json={"candidates": []})])
def test_a_failed_check_keeps_the_person_and_the_recommendation_still_answers(world, failure):  # noqa: F811
    """이어 가는지 묻는 호출이 실패해도 추천은 지금처럼 나간다(인물 유지). 다시 보내지 않는다."""
    output = wire(intent="refine", detail_intent="change", set=[put("media", "variety")],
                  semantic_query="볼만한 예능", find_by="none")  # fmt: skip
    fake, client = world([output, failure], db_result=results, max_attempts=3)
    previous = state(people=[ACTOR], media="movie")
    data = valid(post(client, body(query="볼만한 예능 좀 알려줘", previousInterpretation=previous)))
    assert data["interpretation"]["filters"]["people"] == [ACTOR]
    assert len(fake.gemini_calls) == 2  # 해석 한 번, 묻는 호출 한 번(재시도 없음)


def test_a_slow_check_is_dropped_after_the_grace_time(world, monkeypatch):  # noqa: F811
    async def never(app, settings, request, deadline):  # noqa: ARG001
        await asyncio.sleep(60)

    monkeypatch.setattr(followup, "subject_check", never)
    monkeypatch.setattr(followup, "SUBJECT_CHECK_GRACE_SECONDS", 0.01)
    output = wire(intent="refine", detail_intent="change", set=[put("media", "variety")],
                  semantic_query="볼만한 예능", find_by="none")  # fmt: skip
    fake, client = world([output], db_result=results)
    previous = state(people=[ACTOR], media="movie")
    data = valid(post(client, body(query="볼만한 예능 좀 알려줘", previousInterpretation=previous)))
    assert data["interpretation"]["filters"]["people"] == [ACTOR] and data["interpretation"]["filters"]["media"]


def test_the_check_tokens_are_added_to_the_interpretation_record():
    main = {"attempts": 1, "latencyMs": 900.0, "inputTokens": 5000, "outputTokens": 100, "estimatedCostUsd": None}
    extra = {"attempts": 1, "latencyMs": 300.0, "inputTokens": 310, "outputTokens": 8, "estimatedCostUsd": None}
    merged = followup.with_check_tokens(main, extra)
    assert (merged["inputTokens"], merged["outputTokens"], merged["attempts"], merged["latencyMs"]) == (
        5310,
        108,
        1,
        900.0,
    )
    assert followup.with_check_tokens(main, None) is main
    assert followup.with_check_tokens(main, {**extra, "inputTokens": None})["inputTokens"] == 5000


# 표시에 해제를 더하는 규칙 ---------------------------------------------------------------------


def marks_of(**changes):
    return revise.parse_wire(wire(**{"detail_intent": "change", "set": [put("media", "variety")], **changes}))


FLAT = {"people": [ACTOR], "reference_titles": [TITLE], "exclude_titles": [TITLE], "media": "movie"}


def released(marks):
    return [(item.field, item.value, item.quote) for item in marks.releases]


def test_drop_releases_the_person_and_the_reference_title_but_not_the_title_exclusion():
    out = followup.without_subject(marks_of(), "drop", FLAT)
    assert released(out) == [("people", None, None), ("reference_titles", None, None)]
    assert out.sets == marks_of().sets and out.detail_intent == "change"
    only_person = followup.without_subject(marks_of(), "drop", {"people": [ACTOR], "reference_titles": []})
    assert released(only_person) == [("people", None, None)]


@pytest.mark.parametrize("answer", ["keep", None, "none"])
def test_any_other_answer_changes_nothing(answer):
    marks = marks_of()
    assert followup.without_subject(marks, answer, FLAT) is marks


@pytest.mark.parametrize(
    "changes",
    [
        {"detail_intent": "new", "intent": "recommend"},  # 새 요청은 이전 조건을 이미 버린다
        {"detail_intent": "restart", "intent": "recommend"},
        {"detail_intent": "agree_unclear", "set": []},
        {"detail_intent": "clarify", "intent": "clarify", "set": []},
        {"detail_intent": "out_of_scope", "intent": "out_of_scope", "set": []},
        {"detail_intent": "title_search", "intent": "title_search", "set": []},
    ],
)
def test_drop_is_applied_only_to_requests_that_ask_for_a_recommendation_again(changes):
    marks = marks_of(**changes)
    assert followup.without_subject(marks, "drop", FLAT) is marks


def test_drop_also_applies_to_a_request_read_as_the_same_conditions_again():
    """이전과 같은 종류만 다시 말한 완결된 요청은 모델이 same_again으로 읽는다(L-353)."""
    out = followup.without_subject(marks_of(detail_intent="same_again", set=[]), "drop", FLAT)
    assert released(out) == [("people", None, None), ("reference_titles", None, None)]
    assert followup.settle(out).detail_intent == "release"


def test_what_the_sentence_itself_set_or_released_wins():
    named = marks_of(set=[put("people", "주해든")])  # 다른 인물로 바꾼 말
    assert released(followup.without_subject(named, "drop", FLAT)) == [("reference_titles", None, None)]
    freed = marks_of(detail_intent="release", set=[], release=[{**drop("people", ACTOR), "quote": ACTOR}])
    out = followup.without_subject(freed, "drop", {"people": [ACTOR, "곽이든"], "reference_titles": []})
    assert released(out) == [("people", [ACTOR], ACTOR)]  # 한 사람만 풀라는 말을 전체 해제로 넓히지 않는다


# 끝까지 ----------------------------------------------------------------------------------------


def test_a_new_topic_after_a_person_request_drops_only_the_person(world, titles):  # noqa: F811
    """함께 말했던 시간·나라·제목 제외는 남고, 인물만 풀린다. 검색 문장에서도 인물 이름을 지운다."""
    said = f"{ACTOR}이 나오는 웃긴 코미디 영화"
    output = wire(intent="refine", detail_intent="change", set=[add("genres_any", "코미디")],
                  semantic_query=said, find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "drop"}], db_result=results, reference_title_search_enabled=True)
    previous = state(people=[ACTOR], media="movie", runtimeMax=100, countries=["KR"], excludeTitles=["밤의 해안도로"])
    data = valid(post(client, body(query="웃긴 코미디 영화 하나만 골라줘요", previousInterpretation=previous)))
    filters, sources = data["interpretation"]["filters"], data["interpretation"]["conditionSources"]
    assert data["responseType"] == "RECOMMEND"
    assert "people" not in filters and "filters.people" not in sources
    assert filters["media"] == "movie" and filters["countries"] == ["KR"] and filters["runtimeMax"] == 100
    assert filters["excludeTitles"] == ["밤의 해안도로"] and filters["genresAny"]
    assert sources["filters.media"] == "PREVIOUS_INTERPRETATION" and sources["filters.genresAny"] == "CURRENT_TEXT"
    assert ACTOR not in data["interpretation"]["semanticQuery"]
    assert "people" not in fake.db_calls[0]["filters"]  # 검색 입력에도 인물이 없다


def test_keep_leaves_the_person_exactly_as_before(world):  # noqa: F811
    output = wire(intent="refine", detail_intent="change", set=[add("genres_any", "코미디")],
                  semantic_query=f"{ACTOR}이 나오는 코미디 영화", find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "keep"}], db_result=results)
    previous = state(people=[ACTOR], media="movie")
    data = valid(post(client, body(query="코미디로 바꿔줘", previousInterpretation=previous)))
    filters, sources = data["interpretation"]["filters"], data["interpretation"]["conditionSources"]
    assert filters["people"] == [ACTOR] and sources["filters.people"] == "PREVIOUS_INTERPRETATION"
    assert fake.db_calls[0]["filters"]["people"] == [ACTOR]


def test_dropping_a_reference_title_keeps_its_own_exclusion(world, titles):  # noqa: F811
    output = wire(intent="refine", detail_intent="change", set=[put("media", "series")],
                  semantic_query="정주행하기 좋은 드라마", find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "drop"}], db_result=results, reference_title_search_enabled=True)
    previous = state(semantic=f"{TITLE} 같은 영화", referenceTitles=[TITLE], excludeTitles=[TITLE], media="movie")
    data = valid(post(client, body(query="정주행하기 좋은 드라마 알려줘", previousInterpretation=previous)))
    filters = data["interpretation"]["filters"]
    assert data["responseType"] == "RECOMMEND" and "referenceTitles" not in filters
    assert filters["excludeTitles"] == [TITLE] and filters["media"] == "series"


def test_dropping_a_person_also_drops_the_person_id_pair(world):  # noqa: F811
    """ID를 아는 인물의 짝(`personRefs`)과 감독 역할도 인물과 함께 지운다(3절)."""
    pair = {"personId": "12345", "name": ACTOR, "role": "DIRECTOR"}
    output = wire(intent="refine", detail_intent="change", set=[put("media", "variety")],
                  semantic_query="볼만한 예능", find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "drop"}], db_result=results)
    previous = interpretation(
        filters={"people": [ACTOR], "personRefs": [pair], "media": "movie"},
        semanticQuery=f"{ACTOR} 감독의 영화",
        conditionSources={f"filters.{key}": "CURRENT_TEXT" for key in ("people", "personRefs", "media")},
    )
    data = valid(post(client, body(query="볼만한 예능 좀 알려줘", previousInterpretation=previous)))
    filters, sources = data["interpretation"]["filters"], data["interpretation"]["conditionSources"]
    assert "people" not in filters and "personRefs" not in filters
    assert "filters.people" not in sources and "filters.personRefs" not in sources
    assert filters["media"] == "variety"
    assert "people" not in fake.db_calls[0]["filters"] and "person_credits" not in fake.db_calls[0]


def test_the_same_kind_said_again_without_the_name_drops_the_person(world):  # noqa: F811
    """ "{인물} 영화" 다음의 "영화 추천해줘": 종류는 이전 값 그대로 남고 인물만 풀린다."""
    output = wire(intent="refine", detail_intent="same_again", set=[], semantic_query="",
                  find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "drop"}], db_result=results)
    previous = state(people=[ACTOR], media="movie", runtimeMax=100)
    data = valid(post(client, body(query="영화 추천해줘요", previousInterpretation=previous)))
    filters, sources = data["interpretation"]["filters"], data["interpretation"]["conditionSources"]
    assert data["responseType"] == "RECOMMEND"
    assert "people" not in filters and "filters.people" not in sources
    assert filters["media"] == "movie" and filters["runtimeMax"] == 100
    assert ACTOR not in data["interpretation"]["semanticQuery"]
    assert "people" not in fake.db_calls[0]["filters"]


def test_the_same_conditions_again_with_keep_changes_nothing(world):  # noqa: F811
    output = wire(intent="refine", detail_intent="same_again", set=[], semantic_query="",
                  find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "keep"}], db_result=results)
    previous = state(people=[ACTOR], media="movie")
    data = valid(post(client, body(query="다른 거 추천해줘", previousInterpretation=previous)))
    assert data["interpretation"]["filters"]["people"] == [ACTOR]
    assert fake.db_calls[0]["filters"]["people"] == [ACTOR]


def test_a_dropped_reference_title_leaves_the_search_sentence_too(world, titles):  # noqa: F811
    """이전 문장이 이어지는 요청에서도 풀린 기준 작품의 제목은 검색 문장에 남지 않는다(제목 제외는 남는다)."""
    output = wire(intent="refine", detail_intent="same_again", set=[], semantic_query=f"{TITLE}과 비슷한 영화",
                  find_by="none")  # fmt: skip
    fake, client = world([output, {"answer": "drop"}], db_result=results, reference_title_search_enabled=True)
    previous = state(semantic=f"{TITLE}과 비슷한 영화", referenceTitles=[TITLE], excludeTitles=[TITLE], media="movie")
    data = valid(post(client, body(query="영화 추천해줄래요", previousInterpretation=previous)))
    filters = data["interpretation"]["filters"]
    assert "referenceTitles" not in filters and filters["excludeTitles"] == [TITLE]
    assert TITLE not in data["interpretation"]["semanticQuery"] and TITLE not in fake.embed_texts[0]


def test_only_the_dropped_reference_titles_are_added_to_the_names_to_strip():
    gone = (["밤의 해안도로"], [TITLE, "곽이든"], {"min": set()})
    revised = revise.Revised({}, {"released": {"referenceTitles": [TITLE], "people": [ACTOR]}}, "applied")
    names, remaining, runtime = followup.with_dropped_titles(gone, revised)
    assert names == ["밤의 해안도로", TITLE] and remaining == ["곽이든"] and runtime is gone[2]
