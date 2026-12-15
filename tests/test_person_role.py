"""감독 역할 `role`(공통 스키마 2절 "감독 역할 `role`", 3절 `personRefs`, ureka-docs #191 2단계의 첫 적용) 시험.

체류시간 Agent가 감독으로 제안한 인물은 그 인물이 연출한 영화만 추천한다. recommend는 해석에 이름과 역할을 함께
두고, 검색 입력을 만들 때만 그 이름을 `people`에서 빼고 인물 ID 조건 `person_credits`로 보낸다(v3 정의서 3.5절).
Gemini·임베딩·content·DB 함수는 모두 가짜다.

| 묶음 | 확인하는 것 |
|---|---|
| 요청 | `role`의 허용 값, 명시 null과 다른 값의 400, `role`이 없는 요청은 지금과 같음 |
| 검색 입력 | 감독 이름은 `people`에서 빠지고 `person_credits`로, 남는 이름이 없으면 `people` 생략 |
| 근거 | 이름과 인물 ID를 함께 보낸 요청에서 한쪽 근거만 있어도 통과, 둘 다 비면 위반 |
| 지원하지 않는 환경 | 빼고 검색하지 않고 503, 첫 요청은 해석 AI 호출 없이 |
| 후속 요청 | 유지·추가는 역할이 남고 해제·교체·새로 시작은 함께 빠진다, 역할만 바꾸는 요청은 감독 조건 유지 |
"""

import asyncio
import copy
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app import retrieval, search_v2
from app.schemas import Filters, RagRequest, RagResponse
from app.search_v2 import V2, build_search_spec, parse_result
from tests.test_followup import add, drop, put, wire
from tests.test_interpret import model_output
from tests.test_person import PARE, kept_state, marked, rewrite
from tests.test_rag_api import body, client  # noqa: F401  (client는 pytest fixture)
from tests.test_rag_api import post as mock_post
from tests.test_reference_titles import fake_app, probed
from tests.test_retrieval import post, search_picks, valid
from tests.test_retrieval import world as world_v2  # noqa: F401  (world_v3가 쓰는 fixture)
from tests.test_search_v2 import RULES, make_spec, rejected
from tests.test_search_v3 import V3
from tests.test_search_v3 import v3_result as base_result
from tests.test_search_v3 import world as world_v3  # noqa: F401  (fixture 이름을 바꿔 가져온다)

DIRECTOR = {"personId": "21684", "name": "봉준호", "role": "DIRECTOR"}
CREDIT = {"person_id": "21684", "role": "director"}
DIRECTOR_QUERY = "봉준호 감독의 영화 연출작을 추천해 줘"
SUPPORTED = frozenset({"person_credits"})


def probe(monkeypatch, capabilities):
    from app.main import app

    monkeypatch.setattr(app.state, "search_probe", probed(capabilities), raising=False)


def v3_body(filters: dict, contract=V3) -> dict:
    spec = make_spec(filters=filters)
    return build_search_spec(spec, copy.deepcopy(RULES), contract)


def v3_result(sent: dict, *args, **kwargs) -> dict:
    """인물 ID 조건을 지원하는 함수(content V31)의 합성 결과: 지원 조건 이름에 `person_credits`가 있다."""
    raw = base_result(sent, *args, **kwargs)
    raw["metadata"]["capabilities"]["filters"].append("person_credits")
    return raw


def supporting(fake):
    fake.db_result = lambda spec: v3_result(spec, 2, 1, 0.0)
    return fake


def deadline() -> datetime:
    return datetime.now(UTC) + timedelta(seconds=10)


def directed_state(*refs, people=None, **filters):
    return kept_state(*(refs or (DIRECTOR,)), people=people, **filters)


# 요청 ------------------------------------------------------------------------------------------


def test_the_role_is_optional_and_only_director_is_allowed():
    assert RagRequest.model_validate(body(person=DIRECTOR)).person.role == "DIRECTOR"
    plain = RagRequest.model_validate(body(person=PARE)).person
    assert plain.role is None and plain.model_dump(exclude_unset=True) == PARE


@pytest.mark.parametrize("role", [None, "", "director", "ACTOR", "CAST", 1, ["DIRECTOR"]])
def test_a_null_or_unknown_role_is_rejected(role):
    with pytest.raises(ValidationError):
        RagRequest.model_validate(body(person={**DIRECTOR, "role": role}))
    with pytest.raises(ValidationError):
        Filters.model_validate({"people": ["봉준호"], "personRefs": [{**DIRECTOR, "role": role}]})


def test_a_bad_role_is_a_400_before_any_call(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([])
    probe(monkeypatch, SUPPORTED)
    response = post(http, body(query=DIRECTOR_QUERY, person={**DIRECTOR, "role": None}))
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"
    assert fake.gemini_calls == [] and fake.db_calls == []


# 첫 요청과 검색 입력 ----------------------------------------------------------------------------


def test_a_director_is_kept_by_name_and_searched_by_id(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(people=["봉준호"], filters={"media": "movie"}), search_picks()])
    supporting(fake)
    probe(monkeypatch, SUPPORTED)
    data = valid(post(http, body(query=DIRECTOR_QUERY, person=DIRECTOR)))
    RagResponse.model_validate(data)
    state = data["interpretation"]
    assert state["filters"]["people"] == ["봉준호"] and state["filters"]["personRefs"] == [DIRECTOR]
    assert state["conditionSources"]["filters.personRefs"] == "CURRENT_TEXT"
    sent = fake.db_calls[0]["filters"]
    assert sent["person_credits"] == [CREDIT]
    assert "people" not in sent  # 이름도 보내면 출연만 한 작품과 이름이 같은 다른 사람의 작품이 통과한다


def test_a_person_without_a_role_is_searched_by_name_as_before(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(people=["마이클 파레"]), search_picks()])
    probe(monkeypatch, SUPPORTED)
    data = valid(post(http, body(query="Michael Paré의 출연작이나 연출작 추천해 줘", person=PARE)))
    assert data["interpretation"]["filters"]["personRefs"] == [PARE]  # role 키가 생기지 않는다
    sent = fake.db_calls[0]["filters"]
    assert sent["people"] == ["Michael Paré"] and "person_credits" not in sent


def test_a_director_and_a_named_person_are_sent_separately():
    other = {"personId": "777", "name": "Bill Farmer"}
    filters = {"people": ["봉준호", "송강호", "Bill Farmer"], "personRefs": [DIRECTOR, other]}
    sent = v3_body(filters)["filters"]
    assert sent["people"] == ["송강호", "Bill Farmer"]  # 역할이 없는 짝과 ID를 모르는 인물은 이름으로
    assert sent["person_credits"] == [CREDIT]


def test_people_is_omitted_when_only_directors_remain():
    sent = v3_body({"people": ["봉준호"], "personRefs": [DIRECTOR]})["filters"]
    assert "people" not in sent and sent["person_credits"] == [CREDIT]  # 함수는 빈 배열을 거절한다


@pytest.mark.parametrize(
    "director,written",
    [
        ("봉준호", "봉 준호"),
        ("Russell Mulcahy", "russell mulcahy"),
        ("Russell Mulcahy", "RussellMulcahy"),
    ],
)
def test_the_same_name_written_differently_is_not_searched_by_name(director, written):
    """검색 함수는 띄어쓰기와 대소문자를 무시하고 이름을 견준다. 표기만 다른 감독 이름이 남으면 이름으로도 찾는다."""
    ref = {"personId": "21684", "name": director, "role": "DIRECTOR"}
    sent = v3_body({"people": [director, written, "송강호"], "personRefs": [ref]})["filters"]
    assert sent["people"] == ["송강호"] and sent["person_credits"] == [CREDIT]
    only = v3_body({"people": [director, written], "personRefs": [ref]})["filters"]
    assert "people" not in only


def test_a_different_person_with_a_similar_name_is_still_searched_by_name():
    sent = v3_body({"people": ["봉준호", "봉준수"], "personRefs": [DIRECTOR]})["filters"]
    assert sent["people"] == ["봉준수"]


def test_two_directors_keep_the_order_of_the_pairs():
    second = {"personId": "5", "name": "박찬욱", "role": "DIRECTOR"}
    sent = v3_body({"people": ["박찬욱", "봉준호"], "personRefs": [DIRECTOR, second]})["filters"]
    assert sent["person_credits"] == [CREDIT, {"person_id": "5", "role": "director"}] and "people" not in sent


def test_the_v2_function_never_receives_the_id_condition():
    rejected(lambda: v3_body({"people": ["봉준호"], "personRefs": [DIRECTOR]}, contract=V2))


@pytest.mark.parametrize(
    "credits",
    [
        [],
        [{"role": "director"}],
        [{"person_id": "021684", "role": "director"}],
        [{"person_id": 21684, "role": "director"}],
        [{"person_id": "21684", "role": "cast"}],
        [{"person_id": "21684", "role": None}],
        [{"person_id": "21684", "role": "director", "name": "봉준호"}],
        [CREDIT, {"person_id": "21684"}],
        [{"person_id": str(n + 1)} for n in range(101)],
    ],
)
def test_a_malformed_id_condition_is_stopped_before_the_function(credits):
    sent = v3_body({"people": ["봉준호"], "personRefs": [DIRECTOR]})
    sent["filters"]["person_credits"] = credits
    rejected(lambda: search_v2.validate_body(sent, V3))


# 근거 ------------------------------------------------------------------------------------------


def both_sent():
    return v3_body({"people": ["봉준호", "송강호"], "personRefs": [DIRECTOR]})


def test_one_side_of_the_evidence_may_be_empty():
    sent = both_sent()
    by_credit = v3_result(sent)
    for row in (*by_credit["relevance"], *by_credit["famous"]):
        row["filter_evidence"]["people"] = []  # 감독의 연출작이고 송강호는 나오지 않는 작품
    assert parse_result(by_credit, sent).relevance
    by_name = v3_result(sent)
    for row in (*by_name["relevance"], *by_name["famous"]):
        row["filter_evidence"]["person_credits"] = []
    assert parse_result(by_name, sent).relevance


def test_a_row_that_matches_neither_is_a_violation():
    sent = both_sent()
    raw = v3_result(sent)
    raw["relevance"][0]["filter_evidence"].update(people=[], person_credits=[])
    rejected(lambda: parse_result(raw, sent))


@pytest.mark.parametrize(
    "evidence",
    [
        [],  # 인물 ID만 보낸 요청의 근거는 비어 있지 않다
        [{"person_id": "999", "role": "director"}],  # 요청하지 않은 인물
        [{"person_id": "21684"}],  # 받은 모양과 다르다
        ["21684"],
        None,
    ],
)
def test_the_id_evidence_is_a_subset_of_the_request(evidence):
    sent = v3_body({"people": ["봉준호"], "personRefs": [DIRECTOR]})
    raw = v3_result(sent)
    raw["relevance"][0]["filter_evidence"]["person_credits"] = evidence
    rejected(lambda: parse_result(raw, sent))


def test_the_name_evidence_stays_required_without_the_id_condition():
    sent = v3_body({"people": ["송강호"]})
    raw = v3_result(sent)
    raw["relevance"][0]["filter_evidence"]["people"] = []
    rejected(lambda: parse_result(raw, sent))


def test_the_function_must_report_the_id_condition_as_applied():
    sent = v3_body({"people": ["봉준호"], "personRefs": [DIRECTOR]})
    raw = v3_result(sent)
    raw["metadata"]["capabilities"]["applied_filters"].remove("person_credits")
    rejected(lambda: parse_result(raw, sent))


# 지원하지 않는 환경 ------------------------------------------------------------------------------


def test_support_needs_v3_and_a_live_probe():
    from app.config import Settings

    v3, v2 = (Settings(_env_file=None, search_function=name) for name in ("v3", "v2"))
    assert retrieval.credits_supported(fake_app(SUPPORTED), v3)
    assert not retrieval.credits_supported(fake_app(SUPPORTED), v2)
    assert not retrieval.credits_supported(fake_app(frozenset()), v3)
    assert not retrieval.credits_supported(fake_app(SUPPORTED, fatal=True), v3)


@pytest.mark.parametrize("function,capabilities", [("v3", frozenset()), ("v2", SUPPORTED)])
def test_an_unsupported_first_request_ends_before_the_model(world_v3, monkeypatch, function, capabilities):  # noqa: F811
    fake, http = world_v3([], search_function=function)
    probe(monkeypatch, capabilities)
    response = post(http, body(query=DIRECTOR_QUERY, person=DIRECTOR))
    assert response.status_code == 503 and response.json()["error"]["code"] == "COMMON_SERVICE_UNAVAILABLE"
    assert fake.gemini_calls == [] and fake.db_calls == []  # 해석 AI도 검색도 부르지 않는다


def test_a_person_without_a_role_does_not_need_the_id_condition(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(people=["마이클 파레"]), search_picks()])
    probe(monkeypatch, frozenset())
    valid(post(http, body(query="Michael Paré의 출연작이나 연출작 추천해 줘", person=PARE)))
    assert fake.db_calls[0]["filters"]["people"] == ["Michael Paré"]


def test_an_unsupported_followup_ends_without_searching(world_v3, monkeypatch):  # noqa: F811
    """저장된 감독 조건이 남은 후속 요청: 이름 검색으로 바꾸거나 조건을 빼지 않고 끝낸다."""
    fake, http = world_v3([model_output(intent="refine", people=["봉준호"])])
    probe(monkeypatch, frozenset())
    response = post(http, body(query="다른 거 보여줘", previousInterpretation=directed_state()))
    assert response.status_code == 503 and fake.db_calls == []


def test_a_followup_that_released_the_director_still_searches(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(intent="refine", filters={"genres_any": ["액션"]}), search_picks()])
    probe(monkeypatch, frozenset())
    data = valid(post(http, body(query="배우 조건은 빼줘", previousInterpretation=directed_state(genresAny=[28]))))
    assert "personRefs" not in data["interpretation"]["filters"]
    assert "person_credits" not in fake.db_calls[0]["filters"]


def test_support_lost_after_embedding_ends_the_request(monkeypatch):
    """임베딩 전에는 지원하던 환경이 함수를 부르기 직전에 아니게 되면, 조건을 빼지 않고 끝낸다."""
    from app.config import Settings

    settings = Settings(_env_file=None, search_function="v3", gemini_api_key="synthetic", pg_dsn="postgresql://x")
    calls = []

    async def embed(app, settings, query, deadline, trace):
        return [1.0] + [0.0] * 1023, 1

    async def call_function(settings, vector, sent, deadline):
        calls.append(sent)
        return v3_result(sent)

    monkeypatch.setattr(search_v2, "embed", embed)
    monkeypatch.setattr(search_v2, "call_function", call_function)
    source = search_v2.SearchV2Source(fake_app(SUPPORTED), settings)
    monkeypatch.setattr(source, "rules", lambda: copy.deepcopy(RULES))
    spec = make_spec(filters={"people": ["봉준호"], "personRefs": [DIRECTOR]})
    rejected(lambda: asyncio.run(source.fetch(spec, deadline(), credits_now=lambda: False)))
    assert calls == []
    asyncio.run(source.fetch(spec, deadline(), credits_now=lambda: True))
    assert calls[0]["filters"]["person_credits"] == [CREDIT]


# 0편 ------------------------------------------------------------------------------------------


def test_zero_results_use_the_name_in_the_people_notice(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(people=["봉준호"])])
    fake.db_result = lambda spec: v3_result(spec, 0, 0, 0.0)
    probe(monkeypatch, SUPPORTED)
    data = valid(post(http, body(query=DIRECTOR_QUERY, person=DIRECTOR)))
    assert data["recommendations"] == [] and data["messageCode"] == "M1"
    assert data["interpretation"]["filters"]["people"] == ["봉준호"]  # 안내는 해석의 이름을 읽는다
    plain, _ = world_v3([model_output(people=["봉준호"])])
    plain.db_result = lambda spec: v3_result(spec, 0, 0, 0.0)
    by_name = valid(post(_, body(query="봉준호 영화 추천해 줘")))
    assert data["notice"] == by_name["notice"]  # 이름으로 찾은 0편과 같은 인물 안내


# 후속 요청 --------------------------------------------------------------------------------------


class TestMarkedFollowup:
    """변경 표시 경로(`FOLLOWUP_MARKS_ENABLED`): 역할은 짝과 함께 유지되고 함께 빠진다."""

    def follow(self, query, *refs, **filters):
        return body(query=query, previousInterpretation=directed_state(*refs, **filters))

    def test_the_same_conditions_keep_the_role(self):
        state = marked(self.follow("다른 거 보여줘"), wire())
        assert state["filters"]["people"] == ["봉준호"] and state["filters"]["personRefs"] == [DIRECTOR]
        assert state["conditionSources"]["filters.personRefs"] == "PREVIOUS_INTERPRETATION"

    def test_changing_another_condition_keeps_the_role(self):
        output = wire(detail_intent="change", set=[put("genres_any", "스릴러")])
        state = marked(self.follow("스릴러로 바꿔줘", genresAny=[28]), output)
        assert state["filters"]["personRefs"] == [DIRECTOR]

    def test_releasing_the_person_drops_the_role(self):
        output = wire(detail_intent="release", release=[drop("people")])
        state = marked(self.follow("감독 조건은 빼줘", genresAny=[28]), output)
        assert "people" not in state["filters"] and "personRefs" not in state["filters"]

    def test_replacing_the_person_drops_the_role(self):
        output = wire(detail_intent="change", set=[put("people", "박찬욱")])
        state = marked(self.follow("박찬욱으로 바꿔줘"), output)
        assert state["filters"]["people"] == ["박찬욱"] and "personRefs" not in state["filters"]

    def test_starting_over_drops_the_role(self):
        output = wire(intent="recommend", detail_intent="restart", set=[put("genres_any", "액션")])
        state = marked(self.follow("처음부터 다시, 액션 영화로"), output)
        assert "people" not in state["filters"] and "personRefs" not in state["filters"]

    def test_adding_a_person_keeps_the_role_and_searches_either(self):
        output = wire(detail_intent="change", set=[add("people", "송강호")])
        state = marked(self.follow("송강호도 넣어줘"), output)
        assert state["filters"]["people"] == ["봉준호", "송강호"] and state["filters"]["personRefs"] == [DIRECTOR]
        sent = v3_body(state["filters"])["filters"]
        assert sent["people"] == ["송강호"] and sent["person_credits"] == [CREDIT]

    def test_the_model_adding_the_same_name_with_a_space_does_not_reopen_the_name_search(self):
        """해석 AI가 감독 이름을 띄어쓰기만 다르게 더해도, 검색 입력에는 이름 조건이 생기지 않는다."""
        output = wire(detail_intent="change", set=[add("people", "봉 준호")])
        state = marked(self.follow("봉 준호 출연작도 보여줘"), output)
        assert state["filters"]["people"] == ["봉준호", "봉 준호"]  # 해석은 모델이 낸 대로 둔다
        sent = v3_body(state["filters"])["filters"]
        assert sent["person_credits"] == [CREDIT] and "people" not in sent

    @pytest.mark.parametrize(
        "output",
        [
            wire(),  # 모델이 조건 변화가 없다고 본 경우
            wire(detail_intent="change", set=[put("people", "봉준호")]),  # 같은 인물을 다시 적은 경우
            wire(detail_intent="change", set=[add("people", "봉준호")]),
        ],
    )
    def test_asking_for_the_other_role_keeps_the_director_condition(self, output):
        """역할만 바꾸는 요청("출연작도 보여줘")은 지원하지 않는다: 감독 조건을 그대로 둔다(알려진 한계)."""
        state = marked(self.follow("출연작도 보여줘"), output)
        assert state["filters"]["people"] == ["봉준호"] and state["filters"]["personRefs"] == [DIRECTOR]
        sent = v3_body(state["filters"])["filters"]
        assert sent["person_credits"] == [CREDIT] and "people" not in sent  # 출연만 한 작품은 여전히 찾지 않는다


def test_the_rewrite_path_keeps_the_role_when_the_name_stays():
    payload = body(query="다른 거 보여줘", previousInterpretation=directed_state())
    state = rewrite(payload, model_output(intent="refine", people=["봉준호"]))
    assert state["filters"]["personRefs"] == [DIRECTOR]
    Filters.model_validate(state["filters"])


def test_a_followup_request_searches_by_id_through_the_whole_pipeline(world_v3, monkeypatch):  # noqa: F811
    fake, http = world_v3([model_output(intent="refine", people=["봉준호"]), search_picks()])
    supporting(fake)
    probe(monkeypatch, SUPPORTED)
    data = valid(post(http, body(query="다른 거 보여줘", previousInterpretation=directed_state())))
    assert data["interpretation"]["filters"]["personRefs"] == [DIRECTOR]
    sent = fake.db_calls[0]["filters"]
    assert sent["person_credits"] == [CREDIT] and "people" not in sent


# 모의 모드 --------------------------------------------------------------------------------------


def test_mock_mode_returns_the_role(client):  # noqa: F811
    data = mock_post(client, body(query=DIRECTOR_QUERY, person=DIRECTOR)).json()
    RagResponse.model_validate(data)
    assert data["interpretation"]["filters"] == {"people": ["봉준호"], "personRefs": [DIRECTOR]}
    again = mock_post(client, body(query="다른 거 보여줘", previousInterpretation=data["interpretation"]))
    assert again.status_code == 200
