"""질문에서 뺀 나라·원어를 검색 함수 v3에 넘기는 시험(이슈 #90 후속). 합성 데이터와 가짜 DB 함수만 쓴다.

정본: ureka-docs `db/erd-v1.1/18_검색함수_v3_인터페이스_정의서.md` 3.3·3.4절, `api/recommend-rag-v1_공통스키마.md` 3절.
- 함수가 `capabilities.filters`로 이름을 알린 칸만 보낸다. v2이거나 알리지 않았으면 빼고 검색하며 안내하지 않는다.
- 포함 칸과 같은 코드가 있으면 함수가 거절하므로 recommend가 부르기 전에 끝낸다.
- 통과한 작품의 근거는 늘 빈 배열이다.
"""

import copy

import pytest

from app import retrieval
from app.config import Settings
from app.search_v2 import V2, build_search_spec, parse_result, validate_body
from tests.test_interpret import model_output
from tests.test_rag_api import body, interpretation
from tests.test_reference_titles import fake_app
from tests.test_retrieval import post, search_picks, valid
from tests.test_retrieval import world as world_v2  # noqa: F401  (world_v3가 쓰는 fixture)
from tests.test_search_v2 import RULES, make_spec, rejected
from tests.test_search_v3 import V3, v3_result, v3_spec
from tests.test_search_v3 import world as world_v3  # noqa: F401  (fixture 이름을 바꿔 가져온다)

BOTH = frozenset({"countries_none", "languages_none"})
EXCLUDING = {"countriesNone": ["JP"], "languagesNone": ["zh", "cn"]}


def settings(function: str) -> Settings:
    return Settings(_env_file=None, search_function=function)


def v3_body_with(filters: dict, contract=V3) -> dict:
    spec = v3_spec()
    spec = spec.model_copy(update={"filters": {**spec.filters, **filters}})
    return build_search_spec(spec, copy.deepcopy(RULES), contract)


# ------------------------------------------------------------------ 넘길지 정하기


@pytest.mark.parametrize(
    ("function", "capabilities", "expected"),
    [
        ("v3", BOTH, {"countriesNone", "languagesNone"}),
        ("v3", {"countries_none"}, {"countriesNone"}),  # 칸마다 따로 정한다
        ("v3", {"languages_none"}, {"languagesNone"}),
        ("v3", {"media"}, set()),  # 반영 전의 함수
        ("v3", None, set()),  # 준비 점검이 아직 성공하지 않음
        ("v2", BOTH, set()),  # v2 함수는 이 조건을 모른다
    ],
)
def test_only_the_names_the_v3_function_announced_are_sent(function, capabilities, expected):
    assert retrieval.exclusions_sendable(fake_app(capabilities), settings(function)) == expected


def test_names_from_a_probe_that_is_no_longer_valid_are_not_used():
    assert retrieval.exclusions_sendable(fake_app(BOTH, fatal=True), settings("v3")) == frozenset()


# ------------------------------------------------------------------ 검색 입력


def test_v3_body_carries_both_exclusions_under_the_function_names():
    sent = v3_body_with({"countries": ["KR"], **EXCLUDING})["filters"]
    assert sent["countries"] == ["KR"] and sent["countries_none"] == ["JP"] and sent["languages_none"] == ["zh", "cn"]
    assert "countriesNone" not in sent and "languagesNone" not in sent


def test_exclusions_are_never_sent_to_v2():
    spec = make_spec(filters={"media": "movie", "countriesNone": ["JP"]}, conditions={})
    rejected(lambda: build_search_spec(spec, copy.deepcopy(RULES), V2))  # 503, 함수를 부르지 않는다


@pytest.mark.parametrize(
    "filters",
    [
        {"countries_none": ["jp"]},  # 나라는 대문자
        {"languages_none": ["JA"]},  # 원어는 소문자
        {"countries_none": []},
        {"countries_none": ["JP", "JP"]},
        {"countries_none": [f"{a}{b}" for a in "ABCD" for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]},  # 104개
        {"countries": ["JP"], "countries_none": ["JP"]},  # 함수가 거절하는 겹침
        {"languages": ["ja"], "languages_none": ["ja"]},
    ],
)
def test_exclusions_outside_the_contract_stop_before_the_call(filters):
    built = v3_body_with({})
    built["filters"] = {**built["filters"], **filters}
    rejected(lambda: validate_body(built, V3))


def test_empty_exclusion_in_the_interpretation_is_no_condition():
    sent = v3_body_with({"countriesNone": []})["filters"]
    assert "countries_none" not in sent


# ------------------------------------------------------------------ 응답 검사


def test_passing_titles_have_empty_evidence_for_the_exclusions():
    built = v3_body_with(EXCLUDING)
    result = parse_result(v3_result(built), built)
    assert result.relevance and result.search_record["applied_filters"].count("countries_none") == 1


@pytest.mark.parametrize("key", ["countries_none", "languages_none"])
def test_evidence_that_names_an_excluded_code_is_a_violation(key):
    built = v3_body_with(EXCLUDING)
    raw = v3_result(built)
    raw["relevance"][0]["filter_evidence"][key] = built["filters"][key][:1]
    rejected(lambda: parse_result(raw, built))


def test_function_that_does_not_announce_the_sent_name_is_a_violation():
    built = v3_body_with(EXCLUDING)
    raw = v3_result(built)
    raw["metadata"]["capabilities"]["filters"].remove("languages_none")
    rejected(lambda: parse_result(raw, built))


def test_function_that_did_not_apply_the_sent_exclusion_is_a_violation():
    built = v3_body_with(EXCLUDING)
    raw = v3_result(built)
    raw["metadata"]["capabilities"]["applied_filters"].remove("countries_none")
    for row in raw["relevance"] + raw["famous"]:
        row["filter_evidence"].pop("countries_none")
    rejected(lambda: parse_result(raw, built))


# ------------------------------------------------------------------ 끝까지 연결 (요청 → 해석 → 검색)


def previous_excluding():
    previous = interpretation(intent="refine", filters=dict(EXCLUDING), semanticQuery="잔잔한 영화")
    previous["conditionSources"] = {"filters.countriesNone": "CURRENT_TEXT", "filters.languagesNone": "CURRENT_TEXT"}
    return previous


def probe(monkeypatch, capabilities):
    from app.main import app
    from tests.test_reference_titles import probed

    monkeypatch.setattr(app.state, "search_probe", probed(capabilities), raising=False)


def capture_candidates(monkeypatch) -> list:
    seen = []
    real = retrieval.recommend

    async def spy(app, settings, request, interpreted, candidates, *rest):
        seen.append(candidates)
        return await real(app, settings, request, interpreted, candidates, *rest)

    monkeypatch.setattr(retrieval, "recommend", spy)
    return seen


def test_carried_exclusions_reach_v3_when_the_function_supports_them(world_v3, monkeypatch):  # noqa: F811
    fake, client = world_v3([model_output(intent="refine"), search_picks()])
    probe(monkeypatch, BOTH)
    seen = capture_candidates(monkeypatch)
    data = valid(post(client, body(query="더 보여 줘", previousInterpretation=previous_excluding())))
    sent = fake.db_calls[0]["filters"]
    assert sent["countries_none"] == ["JP"] and sent["languages_none"] == ["zh", "cn"]
    assert data["interpretation"]["filters"]["countriesNone"] == ["JP"]  # 해석에도 그대로 남는다
    assert "held_exclusions" not in seen[0].search_record


def test_only_the_announced_exclusion_reaches_v3(world_v3, monkeypatch):  # noqa: F811
    fake, client = world_v3([model_output(intent="refine"), search_picks()])
    probe(monkeypatch, {"countries_none"})
    seen = capture_candidates(monkeypatch)
    data = valid(post(client, body(query="더 보여 줘", previousInterpretation=previous_excluding())))
    sent = fake.db_calls[0]["filters"]
    assert sent["countries_none"] == ["JP"] and "languages_none" not in sent
    assert data["interpretation"]["filters"]["languagesNone"] == ["zh", "cn"]  # 넘기지 못해도 해석에는 남는다
    assert seen[0].search_record["held_exclusions"] == ["languagesNone"]  # 값은 남기지 않는다
    assert data["responseType"] == "RECOMMEND"  # 안내하지 않는다


def test_v2_keeps_exclusions_in_the_interpretation_only(world_v3, monkeypatch):  # noqa: F811
    fake, client = world_v3([model_output(intent="refine"), search_picks()], search_function="v2")
    probe(monkeypatch, BOTH)
    seen = capture_candidates(monkeypatch)
    data = valid(post(client, body(query="더 보여 줘", previousInterpretation=previous_excluding())))
    sent = fake.db_calls[0]["filters"]
    assert "countries_none" not in sent and "languages_none" not in sent
    assert data["interpretation"]["filters"]["countriesNone"] == ["JP"]
    assert seen[0].search_record["held_exclusions"] == ["countriesNone", "languagesNone"]
