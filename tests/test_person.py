"""정해진 인물 전달(공통 스키마 2절 `person`, 3절 `personRefs`, ureka-docs #191 1단계, 이슈 #114) 시험.

체류시간 Agent의 인물 추천에서 chat이 인물 ID와 이름을 따로 보낸다. recommend는 해석이 뽑은 이름 대신 받은 이름을
글자 그대로 검색에 쓰고, ID와 이름의 짝을 해석에 담아 돌려준다. Gemini·임베딩·content·DB 함수는 모두 가짜다.

| 묶음 | 확인하는 것 |
|---|---|
| 요청 | 형식, 앞뒤 공백, 명시 null, 장르 추천·후속 요청의 400 |
| 첫 요청 | 모델이 이름을 바꿔 써도 받은 이름이 해석·검색 입력에 그대로, 되묻기·범위 밖은 그대로 |
| 후속 요청 | 유지·추가는 짝이 남고 해제·교체는 빠진다(두 경로), 모델 입력에 짝이 실리지 않는다 |
| 모의 모드 | 실제 모드와 같은 모양으로 돌려준다 |
"""

import json
import unicodedata

import pytest

from app import followup, interpret, search_v2
from app.schemas import Filters, RagRequest, RagResponse
from tests.test_followup import add, drop, put, wire
from tests.test_interpret import model_output
from tests.test_rag_api import body, client, interpretation  # noqa: F401  (client는 pytest fixture)
from tests.test_rag_api import post as mock_post
from tests.test_retrieval import post, search_picks, valid, world  # noqa: F401  (world는 pytest fixture)
from tests.test_search_v2 import make_result

PARE = {"personId": "12345", "name": "Michael Paré"}  # DB에 한글 이름이 없는 인물의 모양
NFD_NAME = unicodedata.normalize("NFD", "조찬현")  # DB에 자모가 풀려 저장된 이름의 모양
AGENT_QUERY = "Michael Paré의 출연작이나 연출작 추천해 줘"


def kept_state(*refs, people=None, **filters):
    """인물 짝이 저장된 이전 해석."""
    names = people if people is not None else [ref["name"] for ref in refs]
    sources = {f"filters.{key}": "CURRENT_TEXT" for key in ("people", "personRefs", *filters)}
    return interpretation(
        intent="recommend",
        filters={"people": names, "personRefs": list(refs), **filters},
        semanticQuery="마이클 파레의 출연작",
        conditionSources=sources,
    )


def rewrite(payload, output):
    """스위치가 꺼진 후속 경로(조건 전체 다시 쓰기)의 해석 결과. 서비스와 같이 짝을 떼고 해석한 뒤 붙인다."""
    request = RagRequest.model_validate(payload)
    result = interpret._interpreted(interpret.without_person_refs(request), output, None, {"intent": None})
    return interpret.with_person_refs(request, result).interpretation


def marked(payload, output):
    """변경 표시 경로의 해석 결과. 서비스와 같이 짝을 떼고 해석한 뒤 붙인다."""
    request = RagRequest.model_validate(payload)
    releases = [{**item, "quote": payload["query"]} for item in output["release"]]
    stripped = interpret.without_person_refs(request)
    result = followup.interpreted(stripped, {**output, "release": releases}, None, {"intent": None}, {})
    return interpret.with_person_refs(request, result).interpretation


# 요청 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "person",
    [
        None,
        {},
        {"personId": "12345"},
        {"name": "Michael Paré"},
        {"personId": 12345, "name": "Michael Paré"},
        {"personId": "0", "name": "Michael Paré"},
        {"personId": "012", "name": "Michael Paré"},
        {"personId": "1" * 19, "name": "Michael Paré"},
        {"personId": "12345", "name": ""},
        {"personId": "12345", "name": " Michael Paré"},
        {"personId": "12345", "name": "Michael Paré\n"},
        {"personId": "12345", "name": "가" * 101},
        {"personId": "12345", "name": "Michael Paré", "role": "cast"},
    ],
)
def test_malformed_person_is_rejected(client, person):  # noqa: F811
    response = mock_post(client, body(query=AGENT_QUERY, person=person))
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_person_is_only_for_the_first_chat_request(client):  # noqa: F811
    genre = body(requestKind="GENRE", query=None, person=PARE)
    follow = body(query="다른 거 보여줘", previousInterpretation=interpretation(), person=PARE)
    for payload in (genre, follow):
        response = mock_post(client, payload)
        assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_longest_valid_values_are_accepted(client):  # noqa: F811
    person = {"personId": "9" * 18, "name": "가" * 100}
    data = mock_post(client, body(query=AGENT_QUERY, person=person)).json()
    assert data["interpretation"]["filters"]["personRefs"] == [person]


@pytest.mark.parametrize(
    "filters",
    [
        {"personRefs": [PARE]},  # 이름이 people에 없다
        {"people": ["마이클 파레"], "personRefs": [PARE]},  # 글자가 다르다
        {"people": ["Michael Paré"], "personRefs": []},
        {"people": ["Michael Paré"], "personRefs": None},
        {"people": ["Michael Paré", "Bill Farmer"], "personRefs": [PARE, {**PARE, "name": "Bill Farmer"}]},
        {"people": ["Michael Paré"], "personRefs": [PARE, PARE]},
    ],
)
def test_previous_interpretation_with_broken_person_refs_is_rejected(client, filters):  # noqa: F811
    payload = body(query="다른 거 보여줘", previousInterpretation=interpretation(filters=filters))
    assert mock_post(client, payload).status_code == 400


# 첫 요청 --------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_people", [["마이클 파레"], [], ["마이클 파레", "톰 행크스"], ["Michael Paré"]])
def test_the_given_name_replaces_whatever_the_model_extracted(world, model_people):  # noqa: F811
    output = model_output(people=model_people, semantic_query="마이클 파레의 출연작")
    fake, http = world([output, search_picks()])
    data = valid(post(http, body(query=AGENT_QUERY, person=PARE)))
    state = data["interpretation"]
    assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]
    assert state["conditionSources"]["filters.people"] == "CURRENT_TEXT"
    assert state["conditionSources"]["filters.personRefs"] == "CURRENT_TEXT"
    assert state["semanticQuery"] == "마이클 파레의 출연작"  # 검색 문장은 1단계에서 고치지 않는다
    sent = fake.db_calls[0]
    assert sent["filters"]["people"] == ["Michael Paré"]
    assert "person_refs" not in sent["filters"] and "personRefs" not in json.dumps(sent)  # ID는 검색에 보내지 않는다


def test_a_name_that_is_not_nfc_reaches_the_search_unchanged(world):  # noqa: F811
    assert NFD_NAME != unicodedata.normalize("NFC", NFD_NAME)
    person = {"personId": "4130529", "name": NFD_NAME}
    fake, http = world([model_output(people=["조찬현"]), search_picks()])
    data = valid(post(http, body(query=f"{NFD_NAME}의 출연작이나 연출작 추천해 줘", person=person)))
    assert data["interpretation"]["filters"]["people"] == [NFD_NAME]
    assert data["interpretation"]["filters"]["personRefs"] == [person]
    assert fake.db_calls[0]["filters"]["people"] == [NFD_NAME]


def test_zero_results_follow_the_existing_people_rule(world):  # noqa: F811
    fake, http = world([model_output(people=["마이클 파레"])], db_result=lambda spec: make_result(spec, 0, 0, 0.0))
    data = valid(post(http, body(query=AGENT_QUERY, person=PARE)))
    assert data["recommendations"] == [] and data["messageCode"] == "M1"
    assert data["interpretation"]["filters"]["personRefs"] == [PARE]


@pytest.mark.parametrize("intent", ["clarify", "out_of_scope"])
def test_other_interpretations_are_returned_as_they_are(world, intent):  # noqa: F811
    output = model_output(intent=intent, semantic_query="", clarify_question="어떤 작품을 찾으세요?")
    fake, http = world([output])
    data = valid(post(http, body(query=AGENT_QUERY, person=PARE)))
    assert data["responseType"] in ("CLARIFY", "OUT_OF_SCOPE")
    assert "personRefs" not in data["interpretation"]["filters"] and fake.db_calls == []


def test_requests_without_person_are_untouched(world):  # noqa: F811
    fake, http = world([model_output(people=["마이클 파레"]), search_picks()])
    data = valid(post(http, body(query=AGENT_QUERY)))
    assert data["interpretation"]["filters"] == {"people": ["마이클 파레"]}
    assert "filters.personRefs" not in data["interpretation"]["conditionSources"]


def test_person_refs_never_enter_the_search_filters():
    spec = search_v2.SearchSpec(
        query="마이클 파레의 출연작",
        filters={"people": ["Michael Paré"], "personRefs": [PARE]},
        conditions={},
        excluded_ids=[],
    )
    assert search_v2.build_filters(spec) == {"people": ["Michael Paré"]}


# 후속 요청: 조건 전체 다시 쓰기(스위치 꺼짐) ----------------------------------------------------


def test_rewrite_path_keeps_the_pair_and_the_exact_name():
    payload = body(query="다른 거 보여줘", previousInterpretation=kept_state(PARE))
    state = rewrite(payload, model_output(intent="refine", people=["Michael Paré"]))
    assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]
    assert state["conditionSources"]["filters.personRefs"] == "PREVIOUS_INTERPRETATION"
    Filters.model_validate(state["filters"])


def test_rewrite_path_follows_the_model_when_it_drops_or_rewrites_the_name():
    """알려진 한계(공통 스키마 3절): 이 경로는 모델이 다시 쓴 조건을 그대로 따른다.

    모델이 이름을 빠뜨리거나 다르게 쓰면 이전 이름이 남지 않고, 이름이 없어진 짝도 함께 빠진다. 변경 표시 경로
    (`FOLLOWUP_MARKS_ENABLED`)는 표시하지 않은 조건을 코드가 이전 값 그대로 이어받아 이런 일이 없다.
    """
    previous = kept_state(PARE, genresAny=[28])
    dropped = rewrite(
        body(query="다른 거 보여줘", previousInterpretation=previous),
        model_output(intent="refine", filters={"genres_any": ["액션"]}),
    )
    assert "people" not in dropped["filters"] and "personRefs" not in dropped["filters"]
    rewritten = rewrite(
        body(query="다른 거 보여줘", previousInterpretation=previous),
        model_output(intent="refine", filters={"genres_any": ["액션"]}, people=["마이클 파레"]),
    )
    assert rewritten["filters"]["people"] == ["마이클 파레"] and "personRefs" not in rewritten["filters"]
    assert "filters.personRefs" not in rewritten["conditionSources"]


def test_rewrite_path_drops_the_pair_when_the_person_is_released():
    payload = body(query="배우 조건은 빼줘", previousInterpretation=kept_state(PARE, genresAny=[28]))
    state = rewrite(payload, model_output(intent="refine", filters={"genres_any": ["액션"]}))
    assert "people" not in state["filters"] and "personRefs" not in state["filters"]
    assert "filters.personRefs" not in state["conditionSources"]


def test_rewrite_path_restores_a_name_that_the_cleaning_normalized():
    person = {"personId": "4130529", "name": NFD_NAME}
    payload = body(query="다른 거 보여줘", previousInterpretation=kept_state(person))
    state = rewrite(payload, model_output(intent="refine", people=["조찬현"]))  # 모델은 NFC로 다시 쓴다
    assert state["filters"]["people"] == [NFD_NAME] and state["filters"]["personRefs"] == [person]
    assert state["conditionSources"]["filters.people"] == "PREVIOUS_INTERPRETATION"


def test_rewrite_path_replaces_and_adds_as_the_model_wrote():
    replaced = rewrite(
        body(query="송강호로 바꿔줘", previousInterpretation=kept_state(PARE)),
        model_output(intent="refine", people=["송강호"]),
    )
    assert replaced["filters"]["people"] == ["송강호"] and "personRefs" not in replaced["filters"]
    added = rewrite(
        body(query="송강호도 넣어줘", previousInterpretation=kept_state(PARE)),
        model_output(intent="refine", people=["Michael Paré", "송강호"]),
    )
    assert added["filters"]["people"] == ["Michael Paré", "송강호"] and added["filters"]["personRefs"] == [PARE]


def test_rewrite_path_handles_two_pairs():
    other = {"personId": "777", "name": "Bill Farmer"}
    payload = body(query="다른 거 보여줘", previousInterpretation=kept_state(PARE, other))
    state = rewrite(payload, model_output(intent="refine", people=["Bill Farmer"]))
    assert state["filters"]["people"] == ["Bill Farmer"] and state["filters"]["personRefs"] == [other]
    assert state["conditionSources"]["filters.personRefs"] == "CURRENT_TEXT"  # 이전 값에서 달라졌다


def test_a_change_that_is_not_applied_returns_the_previous_interpretation_with_its_pairs():
    previous = kept_state(PARE)
    request = RagRequest.model_validate(
        body(query="응", previousInterpretation=previous, previousChangeNotApplied=True)
    )
    stripped = interpret.without_person_refs(request)
    assert "personRefs" not in stripped.previousInterpretation.model_dump(exclude_unset=True)["filters"]
    assert stripped.previousChangeNotApplied is True and "person" not in stripped.model_fields_set
    notice = interpret._change_notice(stripped, None, "CONDITION_TARGET_UNSPECIFIED")
    assert interpret.with_person_refs(request, notice).interpretation == previous


def test_requests_without_pairs_are_passed_through_untouched():
    request = RagRequest.model_validate(body(query="다른 거 보여줘", previousInterpretation=interpretation()))
    assert interpret.without_person_refs(request) is request
    first = RagRequest.model_validate(body(query=AGENT_QUERY, person=PARE))
    assert interpret.without_person_refs(first) is first


# 후속 요청: 변경 표시(FOLLOWUP_MARKS_ENABLED) ---------------------------------------------------


@pytest.mark.usefixtures("followup_marks")
class TestMarkedFollowup:
    def follow(self, query, *refs, **filters):
        return body(query=query, previousInterpretation=kept_state(*(refs or (PARE,)), **filters))

    def test_same_conditions_keep_the_pair(self):
        state = marked(self.follow("다른 거 보여줘"), wire())
        assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]
        assert state["conditionSources"]["filters.personRefs"] == "PREVIOUS_INTERPRETATION"

    def test_changing_another_condition_keeps_the_pair(self):
        output = wire(detail_intent="change", set=[put("genres_any", "코미디")])
        state = marked(self.follow("코미디로 바꿔줘", genresAny=[28]), output)
        assert state["filters"]["personRefs"] == [PARE] and state["filters"]["people"] == ["Michael Paré"]

    def test_releasing_the_person_drops_the_pair(self):
        output = wire(detail_intent="release", release=[drop("people")])
        state = marked(self.follow("배우 조건은 빼줘", genresAny=[28]), output)
        assert "people" not in state["filters"] and "personRefs" not in state["filters"]
        assert "filters.personRefs" not in state["conditionSources"]

    def test_replacing_the_person_drops_the_pair_and_searches_the_new_name(self):
        output = wire(detail_intent="change", set=[put("people", "송강호")])
        state = marked(self.follow("송강호로 바꿔줘"), output)
        assert state["filters"]["people"] == ["송강호"] and "personRefs" not in state["filters"]

    def test_adding_a_person_keeps_the_pair_and_adds_only_the_name(self):
        output = wire(detail_intent="change", set=[add("people", "송강호")])
        state = marked(self.follow("송강호도 넣어줘"), output)
        assert state["filters"]["people"] == ["Michael Paré", "송강호"] and state["filters"]["personRefs"] == [PARE]
        assert state["conditionSources"]["filters.personRefs"] == "PREVIOUS_INTERPRETATION"

    def test_adding_a_person_keeps_a_name_that_is_not_nfc(self):
        person = {"personId": "4130529", "name": NFD_NAME}
        output = wire(detail_intent="change", set=[add("people", "송강호")])
        state = marked(self.follow("송강호도 넣어줘", person), output)
        assert state["filters"]["people"] == [NFD_NAME, "송강호"] and state["filters"]["personRefs"] == [person]

    @pytest.mark.parametrize("said", [NFD_NAME, unicodedata.normalize("NFC", NFD_NAME)])
    def test_releasing_a_name_that_is_not_nfc_drops_the_pair(self, said):
        person = {"personId": "4130529", "name": NFD_NAME}
        output = wire(detail_intent="release", release=[drop("people", said)])
        state = marked(self.follow("조찬현은 빼줘", person, genresAny=[28]), output)
        assert "people" not in state["filters"] and "personRefs" not in state["filters"]
        assert "filters.personRefs" not in state["conditionSources"]

    def test_releasing_one_of_two_keeps_the_other_name_that_is_not_nfc(self):
        person = {"personId": "4130529", "name": NFD_NAME}
        output = wire(detail_intent="release", release=[drop("people", "Michael Paré")])
        state = marked(self.follow("Michael Paré는 빼줘", PARE, person), output)
        assert state["filters"]["people"] == [NFD_NAME] and state["filters"]["personRefs"] == [person]

    def test_releasing_the_name_that_is_not_nfc_keeps_the_other(self):
        person = {"personId": "4130529", "name": NFD_NAME}
        output = wire(detail_intent="release", release=[drop("people", "조찬현")])
        state = marked(self.follow("조찬현은 빼줘", PARE, person), output)
        assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]

    def test_starting_over_drops_the_pair(self):
        output = wire(intent="recommend", detail_intent="restart", set=[put("genres_any", "액션")])
        state = marked(self.follow("처음부터 다시, 액션 영화로"), output)
        assert "people" not in state["filters"] and "personRefs" not in state["filters"]

    def test_one_of_two_pairs_survives_a_named_release(self):
        other = {"personId": "777", "name": "Bill Farmer"}
        output = wire(detail_intent="release", release=[drop("people", "Bill Farmer")])
        state = marked(self.follow("Bill Farmer는 빼줘", PARE, other), output)
        assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]
        assert state["conditionSources"]["filters.personRefs"] == "CURRENT_TEXT"  # 이전 값에서 달라졌다


def test_the_pairs_are_not_shown_to_the_model():
    request = RagRequest.model_validate(body(query="다른 거 보여줘", previousInterpretation=kept_state(PARE)))
    plain = RagRequest.model_validate(
        body(
            query="다른 거 보여줘",
            previousInterpretation=interpretation(
                intent="recommend", filters={"people": ["Michael Paré"]}, semanticQuery="마이클 파레의 출연작"
            ),
        )
    )
    for build in (interpret.user_input, followup.user_input):
        assert build(request, {}) == build(plain, {})  # 짝이 있든 없든 모델 입력은 같다
        assert "12345" not in build(request, {}) and "personRefs" not in build(request, {})


# 모의 모드 ------------------------------------------------------------------------------------


def test_mock_mode_returns_the_same_shape(client):  # noqa: F811
    data = mock_post(client, body(query=AGENT_QUERY, person=PARE)).json()
    RagResponse.model_validate(data)
    state = data["interpretation"]
    assert state["filters"] == {"people": ["Michael Paré"], "personRefs": [PARE]}
    assert state["conditionSources"]["filters.personRefs"] == "CURRENT_TEXT"
    # chat이 저장한 해석을 다음 요청에 돌려줘도 받는다(모의 응답은 필터를 이어받지 않는다)
    again = mock_post(client, body(query="다른 거 보여줘", previousInterpretation=state))
    assert again.status_code == 200 and "personRefs" not in again.json()["interpretation"]["filters"]
    plain = mock_post(client, body(query=AGENT_QUERY)).json()
    assert plain["interpretation"]["filters"] == {}


def test_a_followup_request_carries_the_pair_through_the_whole_pipeline(world):  # noqa: F811
    """요청 경로 전체: 저장된 짝이 있는 후속 요청이 해석·검색을 지나 응답까지 간다(스위치 꺼짐 경로)."""
    fake, http = world([model_output(intent="refine", people=["Michael Paré"]), search_picks()])
    data = valid(post(http, body(query="다른 거 보여줘", previousInterpretation=kept_state(PARE))))
    state = data["interpretation"]
    assert state["filters"]["people"] == ["Michael Paré"] and state["filters"]["personRefs"] == [PARE]
    assert fake.db_calls[0]["filters"]["people"] == ["Michael Paré"]
    assert "12345" not in json.dumps(fake.gemini_calls[0], ensure_ascii=False)  # 인물 ID는 모델에 보내지 않는다
