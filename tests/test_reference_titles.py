"""기준 작품("○○ 같은")과 제목 제외("○○은 빼고")를 검색 함수에 넘기는 경로 시험 (이슈 #80).

계약: ureka-docs 검색 함수 v2 정의서 3.3절·3.5절·5절·8.1절, 공통 스키마 5.1절 "기준 작품과 제목 제외의 전환".
Gemini·임베딩·content·검색 함수는 모두 가짜다(유료 호출 없음). 실제 검색 함수가 이 입력을 받는지는 content의
구현이 병합된 뒤 실제 DB로 따로 확인한다.
"""

import copy
import json
import math
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import readiness, retrieval
from app.config import Settings, get_settings
from app.main import app
from app.messages import (
    IGNORED_RUNTIME_NOTICE,
    PEOPLE_ZERO_NOTICE,
    REFERENCE_ZERO_NOTICE,
    TV_EXCLUDED_NOTICE,
    ZERO_NOTICE,
)
from app.schemas import RagResponse
from app.search_v2 import (
    TITLE_CAPABILITIES,
    expected_applied,
    parse_result,
    titles_sendable,
    validate_body,
)
from tests.test_interpret import model_output
from tests.test_rag_api import TOKEN, body, interpretation
from tests.test_retrieval import World, post, search_picks
from tests.test_search_v2 import EXAMPLES, build, make_result, make_spec, rejected, uid

REFERENCE = "REFERENCE_TITLE_UNSUPPORTED"
EXCLUDE = "EXCLUDE_TITLE_UNSUPPORTED"
TV_RUNTIME = "TV_RUNTIME_UNSUPPORTED"
FOUND, OTHER = uid(901, 4), uid(902, 4)
LONG = "가" * 200
TOO_LONG = "가" * 201
BASE_KEYS = {
    "contract_version", "mapping_version", "policy_version", "embedding_profile", "filter_groups", "filters",
    "ott_provider_ids", "excluded_content_ids", "preference", "region", "offer_type", "relevance_limit",
    "famous_limit",
}  # fmt: skip


def title_spec(reference=(), exclude=(), send=True, weight=0.5, **filters):
    values = dict(filters)
    if reference:
        values["referenceTitles"] = list(reference)
    if exclude:
        values["excludeTitles"] = list(exclude)
    return make_spec(filters=values, send_titles=send, reference_weight=weight)


def with_titles(spec: dict, result: dict, reference=None, exclude=None) -> dict:
    """합성 검색 결과에 제목 입력의 반환(title_matches, 제외 제목의 적용 조건·근거)을 붙인다.

    reference·exclude는 제목마다의 결과다(기준: 찾은 ID 또는 None, 제외: ID 목록). 생략하면 모두 찾지 못한 것이다.
    """
    result = copy.deepcopy(result)
    matches = {}
    if "reference_titles" in spec:
        found = reference if reference is not None else [None] * len(spec["reference_titles"])
        matches["reference"] = [
            {"title": t, "content_id": i} for t, i in zip(spec["reference_titles"], found, strict=True)
        ]
    if "exclude_titles" in spec:
        found = exclude if exclude is not None else [[] for _ in spec["exclude_titles"]]
        matches["exclude"] = [
            {"title": t, "content_ids": i} for t, i in zip(spec["exclude_titles"], found, strict=True)
        ]
        capabilities = result["metadata"]["capabilities"]
        capabilities["applied_filters"] = sorted({*capabilities["applied_filters"], "exclude_titles"})
        for row in (*result["relevance"], *result["famous"]):
            row["filter_evidence"]["exclude_titles"] = False
    if matches:
        result["metadata"]["title_matches"] = matches
        capabilities = result["metadata"]["capabilities"]
        capabilities["filters"] = sorted({*capabilities["filters"], *TITLE_CAPABILITIES})
    return result


def nothing_found(spec: dict) -> dict:
    """기준 작품을 하나도 찾지 못해 함수가 검색하지 않은 응답(정의서 3.5절·5절)."""
    result = with_titles(spec, make_result(spec, 0, 0, 0.0))
    result["metadata"]["semantic_pool_size"] = 0
    return result


# 입력 조립 ------------------------------------------------------------------------------------


def test_request_without_titles_keeps_the_same_keys():
    assert set(build(title_spec())) == BASE_KEYS  # 넘기는 요청이어도 제목 조건이 없으면 지금과 같은 입력이다
    assert set(build(make_spec())) == BASE_KEYS


def test_titles_go_to_the_top_level_and_not_into_filters():
    spec = build(title_spec(["인셉션", "인터스텔라"], ["기생충"], media="movie"))
    assert spec["reference_titles"] == ["인셉션", "인터스텔라"] and spec["reference_weight"] == 0.5
    assert spec["exclude_titles"] == ["기생충"]
    assert spec["filters"] == {"media": "movie"}
    assert set(spec) == BASE_KEYS | {"reference_titles", "reference_weight", "exclude_titles"}


def test_only_the_inputs_that_have_titles_are_sent():
    assert set(build(title_spec(["인셉션"]))) == BASE_KEYS | {"reference_titles", "reference_weight"}
    assert set(build(title_spec(exclude=["기생충"]))) == BASE_KEYS | {"exclude_titles"}  # 비율은 기준 작품과만 간다


def test_a_title_written_twice_never_reaches_the_function():
    # 해석 결과의 제목 목록은 중복을 허용하지 않는다(기존 규칙). 함수도 중복을 거절하므로 보내기 전에 끝낸다
    rejected(lambda: build(title_spec(["인셉션", "인셉션"])))
    rejected(lambda: build(title_spec(exclude=["기생충", "기생충"])))


@pytest.mark.parametrize("filters", [{"referenceTitles": ["인셉션"]}, {"excludeTitles": ["기생충"]}])
def test_titles_are_not_searched_when_the_request_does_not_send_them(filters):
    rejected(lambda: build(make_spec(filters=filters)))  # 지금의 동작: 조건을 빼고 검색하지 않는다


def test_episode_scope_is_still_never_searched():
    rejected(lambda: build(make_spec(filters={"scopeNote": "episode"}, send_titles=True, reference_weight=0.5)))


def test_reference_titles_are_not_sent_without_a_weight():
    rejected(lambda: build(title_spec(["인셉션"], weight=None)))
    assert "reference_weight" not in build(title_spec(exclude=["기생충"], weight=None))  # 제외만이면 비율이 필요 없다


@pytest.mark.parametrize("weight", [0, 1, 0.0, 1.0, 0.25])
def test_weight_boundaries_are_accepted(weight):
    assert build(title_spec(["인셉션"], weight=weight))["reference_weight"] == weight


@pytest.mark.parametrize("weight", [-0.01, 1.01, math.nan, math.inf, True, "0.5", None])
def test_weight_outside_zero_to_one_is_rejected_before_the_search(weight):
    spec = build(title_spec(["인셉션"]))
    spec["reference_weight"] = weight
    rejected(lambda: validate_body(spec))


@pytest.mark.parametrize(
    ("reference", "exclude", "ok"),
    [
        (["가", "나", "다"], [], True),  # 기준 제목 3개
        (["가", "나", "다", "라"], [], False),  # 4개
        ([LONG], [LONG + " "[:0]], True),  # 200자
        ([TOO_LONG], [], False),  # 201자
        ([], [TOO_LONG], False),
        ([], [f"제목 {n}" for n in range(100)], True),  # 제외 제목 100개
        ([" \t"], [], False),  # 띄어쓰기를 없애면 빈 글자
        ([], ["　"], False),
    ],
)
def test_title_limits(reference, exclude, ok):
    filters = {"referenceTitles": reference, "excludeTitles": exclude}
    assert titles_sendable(filters) is ok
    if ok:
        build(title_spec(reference, exclude))
    else:
        rejected(lambda: build(title_spec(reference, exclude)))  # 넘기기로 한 요청에 섞여 들어와도 보내지 않는다


def test_more_than_100_exclude_titles_cannot_be_sent():
    assert titles_sendable({"excludeTitles": [f"제목 {n}" for n in range(101)]}) is False


def test_reference_titles_and_weight_go_together_or_not_at_all():
    spec = build(title_spec(["인셉션"]))
    for missing in ("reference_titles", "reference_weight"):
        broken = {key: value for key, value in spec.items() if key != missing}
        rejected(lambda broken=broken: validate_body(broken))


def test_unknown_top_level_key_is_still_rejected():
    spec = build(title_spec(["인셉션"]))
    rejected(lambda: validate_body({**spec, "reference_title": ["인셉션"]}))


def test_titles_that_fit_each_limit_can_still_exceed_the_whole_size():
    # 200자 한글 제목 100개(약 60KB)에 제외 ID 200개를 더하면 64KB를 넘는다. 전체 크기 검사는 새 입력에도
    # 그대로 적용된다(정의서 3.5절). 제목만으로는 넘지 않는다는 것도 함께 본다
    titles = [f"{n:03d}" + "가" * 197 for n in range(100)]
    assert titles_sendable({"excludeTitles": titles}) is True
    build(title_spec(exclude=titles))
    many_ids = [uid(n, 4) for n in range(1, 201)]
    spec = make_spec(filters={"excludeTitles": titles}, excluded=many_ids, send_titles=True, reference_weight=0.5)
    rejected(lambda: build(spec))


def test_exclude_titles_is_an_applied_condition_and_reference_titles_is_not():
    spec = build(title_spec(["인셉션"], ["기생충"], media="movie"))
    assert expected_applied(spec) == {"media", "exclude_titles"}


# 반환 검증 ------------------------------------------------------------------------------------


def parsed(spec, result):
    return parse_result(result, spec)


def test_result_with_matches_is_accepted():
    spec = build(title_spec(["인셉션", "없는 제목"], ["기생충", "없는 제목"]))
    result = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND, None], [[OTHER, uid(903, 4)], []])
    candidates = parsed(spec, result)
    assert len(candidates.relevance) == 2 and candidates.reference_missing is False  # 일부만 찾아도 검색한 결과다


def test_exclude_only_zero_result_is_a_normal_zero_result():
    spec = build(title_spec(exclude=["기생충"]))
    result = with_titles(spec, make_result(spec, 0, 0, 0.0), exclude=[[OTHER]])
    assert parsed(spec, result).reference_missing is False


def test_no_reference_found_is_marked_and_carries_no_candidates():
    spec = build(title_spec(["없는 제목", "또 없는 제목"], ["기생충"]))
    candidates = parsed(spec, nothing_found(spec))
    assert candidates.reference_missing is True
    assert candidates.relevance == [] and candidates.famous == []


@pytest.mark.skipif(not EXAMPLES.exists(), reason="ureka-docs 공용 예시가 없다")
def test_shared_example_of_no_reference_found_is_accepted():
    request = json.loads((EXAMPLES / "request.example.json").read_text())["p_spec"]
    request = {
        **request,
        "reference_titles": ["없는 작품 제목"],
        "reference_weight": 0.5,
        "exclude_titles": ["예시 작품 B"],
    }
    result = json.loads((EXAMPLES / "result_reference_none.example.json").read_text())
    assert parse_result(result, request).reference_missing is True


def broken_results():
    spec = build(title_spec(["인셉션", "테넷"], ["기생충"]))
    good = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND, None], [[OTHER]])

    def change(edit):
        result = copy.deepcopy(good)
        edit(result)
        return spec, result

    def matches(result):
        return result["metadata"]["title_matches"]

    yield "title_matches가 없음", change(lambda r: r["metadata"].pop("title_matches"))
    yield "기준 묶음이 없음", change(lambda r: matches(r).pop("reference"))
    yield "제외 묶음이 없음", change(lambda r: matches(r).pop("exclude"))
    yield "모르는 묶음", change(lambda r: matches(r).update(extra=[]))
    yield "기준 제목 수가 다름", change(lambda r: matches(r)["reference"].pop())
    yield "기준 제목 순서가 다름", change(lambda r: matches(r)["reference"].reverse())
    yield "기준 제목이 요청과 다름", change(lambda r: matches(r)["reference"][0].update(title="인 셉션"))
    yield "기준 ID가 UUID가 아님", change(lambda r: matches(r)["reference"][0].update(content_id="1"))
    yield "기준 항목에 모르는 키", change(lambda r: matches(r)["reference"][0].update(score=1))
    yield "기준 묶음이 목록이 아님", change(lambda r: matches(r).update(reference={}))
    yield "제외 제목이 요청과 다름", change(lambda r: matches(r)["exclude"][0].update(title="기생"))
    yield "제외 ID가 목록이 아님", change(lambda r: matches(r)["exclude"][0].update(content_ids=None))
    yield "제외 ID가 UUID가 아님", change(lambda r: matches(r)["exclude"][0].update(content_ids=["x"]))
    yield "제외 ID가 겹침", change(lambda r: matches(r)["exclude"][0].update(content_ids=[OTHER, OTHER]))
    yield "제외 근거가 참", change(lambda r: r["relevance"][0]["filter_evidence"].update(exclude_titles=True))
    yield "제외 근거가 없음", change(lambda r: r["relevance"][0]["filter_evidence"].pop("exclude_titles"))
    yield (
        "적용 조건에 제외 제목이 없음",
        change(lambda r: r["metadata"]["capabilities"]["applied_filters"].remove("exclude_titles")),
    )
    returned = good["relevance"][0]["content_id"]
    yield "기준 작품이 후보에 나옴", change(lambda r: matches(r)["reference"][0].update(content_id=returned))
    yield (
        "기준 작품이 대문자 ID로 후보에 나옴",
        change(lambda r: matches(r)["reference"][0].update(content_id=returned.upper())),
    )
    yield "제목으로 뺀 작품이 후보에 나옴", change(lambda r: matches(r)["exclude"][0].update(content_ids=[returned]))
    yield "하나도 못 찾았는데 후보가 있음", change(lambda r: matches(r)["reference"][0].update(content_id=None))


@pytest.mark.parametrize(("name", "case"), list(broken_results()), ids=[name for name, _ in broken_results()])
def test_result_that_breaks_the_title_contract_is_rejected(name, case):
    spec, result = case
    rejected(lambda: parsed(spec, result))


def test_no_reference_found_with_a_searched_pool_is_rejected():
    spec = build(title_spec(["없는 제목"]))
    result = nothing_found(spec)
    result["metadata"]["semantic_pool_size"] = 1  # 검색하지 않았다면 풀도 0이어야 한다
    rejected(lambda: parsed(spec, result))


@pytest.mark.parametrize("shown", ["인셉션", "인 셉션", " 인셉션 "])
def test_candidate_whose_title_is_a_reference_title_is_rejected_even_under_another_id(shown):
    # 함수가 고른 한 편(FOUND)과 다른 ID의 같은 제목 작품: 일치한 작품 전부가 빠졌어야 한다(3.5절)
    spec = build(title_spec(["인셉션"]))
    result = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND])
    result["relevance"][1]["title"] = shown
    rejected(lambda: parsed(spec, result))


@pytest.mark.parametrize("slot", ["relevance", "famous"])
def test_candidate_whose_title_is_an_exclude_title_is_rejected_even_when_none_was_reported(slot):
    spec = build(title_spec(exclude=["The Host"]))
    result = with_titles(spec, make_result(spec, 2, 1, 0.0), exclude=[[]])  # 함수는 찾지 못했다고 함
    result[slot][0]["title"] = "The  Host"  # 빈칸만 다르다. 어떤 로캘에서도 같은 제목
    rejected(lambda: parsed(spec, result))


@pytest.mark.parametrize(
    ("asked", "shown"),
    [
        ("ΟΣ", "ος"),  # DB(libc)는 οσ와 ος로 다르게 본다. Python lower()는 둘 다 ος다
        ("ÉTÉ", "été"),  # 영문 밖의 대소문자는 DB 로캘에 달렸다
        ("인셉션", "인\u3000셉션"),  # 빈칸(U+0020)이 아닌 공백 문자
        ("İstanbul", "istanbul"),
        ("Istanbul", "istanbul"),  # ICU 터키어 로캘은 ıstanbul과 istanbul로 다르게 본다
        ("The Host", "the host"),
        ("인셉션", "\u00a0인셉션"),  # DB 원문의 앞 공백 문자. 후보 모델은 다듬지만 대조는 원문으로 한다
        ("인셉션", "인셉션\u00a0"),
    ],
)
def test_title_comparison_that_may_differ_from_the_database_does_not_reject(asked, shown):
    # DB와 판정이 같다고 보장되지 않는 꼴로는 바른 응답을 503으로 끝내지 않는다(ID 대조는 그대로 한다)
    for titles in ({"reference": [asked]}, {"exclude": [asked]}):
        spec = build(title_spec(**titles))
        result = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND] if "reference" in titles else None)
        result["relevance"][0]["title"] = shown
        assert len(parsed(spec, result).relevance) == 2


def test_candidate_whose_title_only_contains_the_asked_title_is_kept():
    spec = build(title_spec(["인셉션"], ["기생충"]))
    result = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND], [[OTHER]])
    result["relevance"][0]["title"] = "인셉션 2"  # 부분 일치는 같은 제목이 아니다
    result["relevance"][1]["title"] = "기생충: 흑백판"
    assert len(parsed(spec, result).relevance) == 2


@pytest.mark.parametrize("missing", sorted(TITLE_CAPABILITIES))
@pytest.mark.parametrize("titles", [{"reference": ["인셉션"]}, {"exclude": ["기생충"]}], ids=["기준만", "제외만"])
def test_result_of_a_title_request_must_report_both_supported_names(titles, missing):
    # reference_titles는 applied_filters에 없어, 기준 작품만 있는 요청은 이 검사가 없으면 두 이름이 빠져도 통과한다
    spec = build(title_spec(**titles))
    result = with_titles(spec, make_result(spec, 2, 1, 0.0), [FOUND] if "reference" in titles else None)
    parsed(spec, result)
    result["metadata"]["capabilities"]["filters"].remove(missing)
    rejected(lambda: parsed(spec, result))


def test_result_of_a_request_without_titles_is_accepted_with_or_without_the_new_names():
    spec = build(make_spec())
    result = make_result(spec, 1, 0, 0.0)
    assert not TITLE_CAPABILITIES & set(result["metadata"]["capabilities"]["filters"])
    parsed(spec, result)  # 반영 전의 함수
    result["metadata"]["capabilities"]["filters"] += sorted(TITLE_CAPABILITIES)
    parsed(spec, result)  # 반영 뒤의 함수


def test_title_matches_on_a_request_without_titles_is_rejected():
    spec = build(make_spec())
    result = make_result(spec, 1, 0, 0.0)
    result["metadata"]["title_matches"] = {"reference": []}
    rejected(lambda: parsed(spec, result))  # 제목 입력이 없는 요청의 반환은 지금과 같아야 한다


# 요청마다의 판단 ------------------------------------------------------------------------------


def probed(capabilities, **changes):
    """방금 성공한 준비 점검의 상태. changes로 위반·만료·연속 실패를 만든다."""
    state = readiness.ProbeState(last_success=time.monotonic(), capabilities=frozenset(capabilities))
    for name, value in changes.items():
        setattr(state, name, value)
    return state


def fake_app(capabilities=None, **changes):
    class State:
        pass

    class App:
        state = State()

    if capabilities is not None:
        App.state.search_probe = probed(capabilities, **changes)
    return App


def switch(enabled=True):
    return Settings(_env_file=None, reference_title_search_enabled=enabled)


@pytest.mark.parametrize(
    ("enabled", "capabilities", "filters", "expected"),
    [
        (True, TITLE_CAPABILITIES, {"referenceTitles": ["인셉션"], "excludeTitles": ["기생충"]}, True),
        (False, TITLE_CAPABILITIES, {"referenceTitles": ["인셉션"]}, False),  # 스위치가 꺼짐
        (True, None, {"referenceTitles": ["인셉션"]}, False),  # 아직 점검이 성공한 적 없음
        (True, {"reference_titles"}, {"referenceTitles": ["인셉션"]}, False),  # 함수가 한쪽만 안다고 함
        (True, {"media"}, {"excludeTitles": ["기생충"]}, False),  # 반영 전의 함수
        (True, TITLE_CAPABILITIES, {"referenceTitles": ["가", "나", "다", "라"]}, False),  # 보낼 수 없는 제목
        (True, TITLE_CAPABILITIES, {"referenceTitles": ["인셉션"], "excludeTitles": [TOO_LONG]}, False),
    ],
)
def test_titles_are_sent_only_when_switch_database_and_titles_all_allow(enabled, capabilities, filters, expected):
    state = interpretation(filters=filters)
    assert retrieval.title_search_supported(fake_app(capabilities), switch(enabled), state) is expected


@pytest.mark.parametrize(
    "changes",
    [
        {"fatal": True},  # 점검이 계약·설정·권한 위반을 확인함
        {"last_success": -readiness.MAX_AGE_SECONDS - 1},  # 마지막 성공이 오래됨
        {"last_success": None},
        {"transient_failures": readiness.TRANSIENT_FAILURES_ALLOWED + 1},  # 일시 실패가 이어짐
    ],
)
def test_supported_names_are_not_used_while_the_probe_result_is_not_valid(changes):
    if changes.get("last_success", 0) is not None and "last_success" in changes:
        changes = {"last_success": time.monotonic() + changes["last_success"]}
    state = interpretation(filters={"referenceTitles": ["인셉션"]})
    assert retrieval.title_search_supported(fake_app(TITLE_CAPABILITIES, **changes), switch(), state) is False
    assert readiness.search_capabilities(fake_app(TITLE_CAPABILITIES, **changes)) == frozenset()


def test_supported_names_survive_the_allowed_transient_failures():
    held = fake_app(TITLE_CAPABILITIES, transient_failures=readiness.TRANSIENT_FAILURES_ALLOWED)
    assert retrieval.title_search_supported(held, switch(), interpretation(filters={"referenceTitles": ["인셉션"]}))


def test_switch_is_off_by_default_and_weight_is_half(monkeypatch):
    monkeypatch.delenv("REFERENCE_TITLE_SEARCH_ENABLED", raising=False)
    monkeypatch.delenv("REFERENCE_WEIGHT", raising=False)
    settings = Settings(_env_file=None)
    assert settings.reference_title_search_enabled is False and settings.reference_weight == 0.5


def test_probe_remembers_what_the_function_says_it_supports(monkeypatch, tmp_path):
    from tests.test_search_v2 import RULES

    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(RULES))
    settings = Settings(
        _env_file=None, mock_mode=False, internal_service_token=TOKEN, gemini_api_key="synthetic",
        content_base_url="http://content.test", pg_dsn="postgresql://synthetic", mapping_file=str(mapping),
        search_enabled=True,
    )  # fmt: skip

    def result_with(extra):
        async def search(settings, vector, spec, deadline):
            result = make_result(spec, 0, 0, 0.0)
            capabilities = result["metadata"]["capabilities"]
            capabilities["filters"] = sorted({*capabilities["filters"], *extra})
            return result

        return search

    import asyncio

    for extra, expected in ((TITLE_CAPABILITIES, True), (set(), False)):
        monkeypatch.setattr("app.readiness.search_v2", result_with(extra))
        readiness.SEEN_CAPABILITIES.clear()
        assert asyncio.run(readiness.probe(settings)) == readiness.OK
        assert (TITLE_CAPABILITIES <= readiness.SEEN_CAPABILITIES) is expected


def test_monitor_keeps_the_supported_names_of_the_last_successful_probe(monkeypatch, tmp_path):
    from tests.test_readiness import Loop, make_settings
    from tests.test_search_v2 import RULES

    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(RULES))
    results = iter([("ok", {"media", *TITLE_CAPABILITIES}), ("transient", None), ("ok", {"media"})])
    seen = []

    class Reporting(Loop):
        async def probe(self, _settings, rules=None):
            kind, names = next(results)
            if names is not None:  # 실제 probe는 성공했을 때만 채운다
                readiness.SEEN_CAPABILITIES.update(names)
            return kind

        async def sleep(self, seconds):
            state = getattr(self.holder.state, "search_probe", None)
            seen.append(state.capabilities if state else None)
            await super().sleep(seconds)

    loop = Reporting(monkeypatch, [], stop_after=4)
    loop.run(make_settings(str(mapping)))
    first, after_failure, rolled_back = seen[1:4]  # seen[0]은 첫 점검 전의 대기다
    assert TITLE_CAPABILITIES <= first
    assert after_failure == first  # 점검이 실패하면 마지막으로 확인한 값을 그대로 둔다
    assert rolled_back == frozenset({"media"})  # 이전 점검의 이름이 남지 않는다(함수를 되돌린 환경)


# 끝까지 연결 ----------------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path, monkeypatch):
    """test_retrieval의 world에 기준 작품 스위치와 "함수가 지원한다고 알려 온 조건"을 더한 것."""

    def start(replies, enabled=True, capabilities=TITLE_CAPABILITIES, probe=None, **kwargs):
        probe = probe or {}
        fake = World(tmp_path, monkeypatch, replies, **kwargs)
        settings = Settings(
            _env_file=None, mock_mode=False, internal_service_token=TOKEN, gemini_api_key="synthetic",
            content_base_url="http://content.test", pg_dsn="postgresql://synthetic", mapping_file=fake.mapping,
            search_enabled=True, condition_notice_enabled=True, max_attempts=1,
            reference_title_search_enabled=enabled,
        )  # fmt: skip
        app.dependency_overrides[get_settings] = lambda: settings
        app.state.genai_transport = httpx.MockTransport(fake.gemini)
        app.state.embedding_transport = httpx.MockTransport(fake.embedding)
        app.state.catalog_transport = httpx.MockTransport(fake.content)
        app.state.genai_sleep = fake.sleep
        app.state.embedding_sleep = fake.sleep
        app.state.catalog_cache = None
        app.state.search_probe = probed(capabilities, **probe)
        return fake, TestClient(app)

    yield start
    app.dependency_overrides.clear()
    for name in (
        "genai_transport", "embedding_transport", "catalog_transport", "genai_sleep", "embedding_sleep",
        "catalog_cache", "search_probe",
    ):  # fmt: skip
        if hasattr(app.state, name):
            delattr(app.state, name)
    get_settings.cache_clear()


def valid(response) -> dict:
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    return data


def found(spec):
    return with_titles(
        spec,
        make_result(spec, 2, 1, 0.0),
        [FOUND] * len(spec.get("reference_titles", [])) or None,
        [[OTHER] for _ in spec.get("exclude_titles", [])] or None,
    )


def test_reference_title_is_searched_and_recommended(world):
    fake, client = world([model_output(reference_titles=["인셉션"]), search_picks()], db_result=found)
    data = valid(post(client, body(query="인셉션 같은 영화 추천해 줘")))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    assert data["interpretation"]["filters"]["referenceTitles"] == ["인셉션"]  # 조건은 해석에 그대로 남는다
    (spec,) = fake.db_calls
    assert spec["reference_titles"] == ["인셉션"] and spec["reference_weight"] == 0.5
    assert "exclude_titles" not in spec and "referenceTitles" not in spec["filters"]


def test_exclude_title_is_searched_and_recommended(world):
    fake, client = world([model_output(exclude_titles=["기생충"]), search_picks()], db_result=found)
    data = valid(post(client, body(query="기생충은 빼고 추천해 줘")))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    (spec,) = fake.db_calls
    assert spec["exclude_titles"] == ["기생충"] and "reference_titles" not in spec and "reference_weight" not in spec


def test_no_reference_found_ends_without_selection_and_asks_to_check_the_title(world):
    fake, client = world([model_output(reference_titles=["없는 제목"])], db_result=nothing_found)
    data = valid(post(client, body(query="없는 제목 같은 영화 추천해 줘")))
    assert (data["responseType"], data["recommendations"], data["messageCode"]) == ("RECOMMEND", [], "M1")
    assert data["notice"] == REFERENCE_ZERO_NOTICE and data["shortage"] is True
    assert len(fake.gemini_calls) == 1  # 해석뿐이다. 작품 선택·이유 생성·보충을 하지 않는다
    assert len(fake.db_calls) == 1  # 조건을 풀거나 기준 작품 없이 다시 검색하지 않는다
    assert set(data["metadata"]["execution"]) == {"interpret", "embedding", "search"}  # 검색한 0편과 같은 기록


def test_reference_found_but_nothing_matches_is_the_usual_zero_notice(world):
    def zero(spec):
        return with_titles(spec, make_result(spec, 0, 0, 0.0), [FOUND])

    for output, notice in (
        (model_output(reference_titles=["인셉션"]), ZERO_NOTICE),
        (model_output(reference_titles=["인셉션"], people=["배우 가"]), PEOPLE_ZERO_NOTICE),
    ):
        _, client = world([output], db_result=zero)
        data = valid(post(client, body()))
        assert data["recommendations"] == [] and data["notice"] == notice


def test_no_reference_found_notice_comes_before_the_people_notice(world):
    _, client = world([model_output(reference_titles=["없는 제목"], people=["배우 가"])], db_result=nothing_found)
    assert valid(post(client, body()))["notice"] == REFERENCE_ZERO_NOTICE


def test_no_reference_found_does_not_say_tv_was_excluded(world):
    # 매체를 말하지 않고 시간 조건만 있어도, 검색하지 않았으면 "TV를 제외했다"고 하지 않는다
    for runtime in ({"runtime_max": 90}, {"runtime_min": 120}, {"runtime_min": 60, "runtime_max": 90}):
        output = model_output(reference_titles=["없는 제목"], filters=runtime)
        _, client = world([output], db_result=nothing_found)
        data = valid(post(client, body(query="없는 제목 같은 90분 이내 작품")))
        assert data["recommendations"] == [] and data["notice"] == REFERENCE_ZERO_NOTICE


def test_reference_found_with_runtime_still_says_tv_was_excluded(world):
    output = model_output(reference_titles=["인셉션"], filters={"runtime_max": 90})

    def short(spec):  # 근거의 러닝타임이 조건 안에 있어야 어댑터가 받는다
        return with_titles(spec, make_result(spec, 2, 1, 0.0, runtime_minutes=80), [FOUND])

    _, client = world([output, search_picks()], db_result=short)
    data = valid(post(client, body(query="인셉션 같은 90분 이내 작품")))
    assert len(data["recommendations"]) == 3 and data["notice"] == TV_EXCLUDED_NOTICE

    def zero(spec):
        return with_titles(spec, make_result(spec, 0, 0, 0.0), [FOUND])

    _, client = world([output], db_result=zero)  # 찾았지만 0편: 검색은 했으므로 그대로 알린다
    assert valid(post(client, body()))["notice"] == f"{ZERO_NOTICE} {TV_EXCLUDED_NOTICE}"


def test_no_reference_found_with_series_runtime_keeps_the_policy_notice(world):
    output = model_output(reference_titles=["없는 제목"], filters={"media": "series", "runtime_max": 60})
    _, client = world([output], db_result=nothing_found)
    data = valid(post(client, body()))  # 이 안내는 검색 결과가 아니라 조건 정책을 알리는 것이라 그대로 붙는다
    assert data["notice"] == f"{REFERENCE_ZERO_NOTICE} {IGNORED_RUNTIME_NOTICE}"
    assert data["metadata"]["ignoredConditions"]


def notice_only(world, output, payload=None, **options):
    """검색하지 않고 안내로 끝난 응답. 검색 함수·임베딩·생성을 부르지 않았는지도 본다."""
    fake, client = world([output], **options)
    data = valid(post(client, payload or body()))
    assert data["responseType"] == "CONDITION_NOTICE"
    assert fake.db_calls == [] and fake.embed_texts == [] and len(fake.gemini_calls) == 1
    return data


def test_reference_with_tv_runtime_gets_the_tv_runtime_notice_when_titles_are_sent(world):
    output = model_output(reference_titles=["인셉션"], filters={"media": "tv", "runtime_max": 60})
    data = notice_only(world, output)
    assert data["messageCode"] == TV_RUNTIME  # ②: 기준 작품은 넘길 수 있으므로 남은 미지원 조건은 TV 시간이다
    assert data["interpretation"]["filters"]["referenceTitles"] == ["인셉션"]


def test_episode_scope_is_still_first_when_titles_are_sent(world):
    data = notice_only(world, model_output(reference_titles=["인셉션"], scope_note="episode"))
    assert data["messageCode"] == "EPISODE_TARGET_UNSUPPORTED"


@pytest.mark.parametrize(
    ("output", "code"),
    [
        (model_output(reference_titles=["가", "나", "다", "라"]), REFERENCE),  # 기준 제목 4개
        (model_output(reference_titles=[TOO_LONG]), REFERENCE),  # 201자
        (model_output(exclude_titles=[TOO_LONG]), EXCLUDE),
        # 한 종류만 보낼 수 없어도 두 조건을 모두 넘기지 않는다. 안내는 지금의 우선순위(①)다
        (model_output(reference_titles=["인셉션"], exclude_titles=[TOO_LONG]), REFERENCE),
        (
            model_output(reference_titles=["가", "나", "다", "라"], filters={"media": "tv", "runtime_max": 60}),
            REFERENCE,
        ),
    ],
)
def test_titles_that_cannot_be_sent_whole_end_with_the_current_notice(world, output, code):
    assert notice_only(world, output)["messageCode"] == code


@pytest.mark.parametrize(
    "options",
    [{"enabled": False}, {"capabilities": frozenset()}, {"capabilities": frozenset({"reference_titles"})}],
    ids=["스위치 꺼짐", "함수가 지원하지 않음", "함수가 한쪽만 지원"],
)
def test_titles_end_with_the_current_notice_when_not_supported_here(world, options):
    assert notice_only(world, model_output(reference_titles=["인셉션"]), **options)["messageCode"] == REFERENCE
    output = model_output(reference_titles=["인셉션"], filters={"media": "tv", "runtime_max": 60})
    assert notice_only(world, output, **options)["messageCode"] == REFERENCE  # ①: 기준 작품이 앞선다


def test_database_that_rejects_the_new_input_is_not_called_at_all(world):
    # 반영 전의 함수는 모르는 입력을 거절한다. 지원한다고 알려 오지 않은 환경에는 보내지 않는다(정의서 8.1절)
    fake, client = world([model_output(exclude_titles=["기생충"])], capabilities=frozenset({"media"}))
    assert valid(post(client, body()))["messageCode"] == EXCLUDE and fake.db_calls == []


@pytest.mark.parametrize(
    "probe",
    [
        {"fatal": True},
        {"last_success": -1000.0},
        {"transient_failures": readiness.TRANSIENT_FAILURES_ALLOWED + 1},
    ],
    ids=["점검이 위반을 확인함", "마지막 성공이 오래됨", "일시 실패가 이어짐"],
)
def test_supported_names_of_an_invalid_probe_send_nothing(world, probe):
    # /readyz가 503인 상태에서는 예전에 확인한 지원 이름으로 새 입력을 보내지 않는다(임베딩·DB 호출 0회)
    if "last_success" in probe:
        probe = {"last_success": time.monotonic() + probe["last_success"]}
    assert notice_only(world, model_output(reference_titles=["인셉션"]), probe=probe)["messageCode"] == REFERENCE


def test_restarting_the_app_forgets_the_supported_names(world, monkeypatch):
    fake, _ = world([model_output(reference_titles=["인셉션"])])
    monkeypatch.setattr(readiness, "monitor", never_probes)
    with TestClient(app) as client:  # lifespan을 다시 시작한다. 새 점검이 성공하기 전이다
        assert readiness.search_capabilities(app) == frozenset()
        assert valid(post(client, body()))["messageCode"] == REFERENCE
    assert fake.db_calls == [] and fake.embed_texts == []


async def never_probes(_app, _settings):
    import asyncio

    await asyncio.Event().wait()


# 켬↔끔 전환: 저장된 안내의 다음 요청 --------------------------------------------------------------

REFERENCE_AND_TV = {"referenceTitles": ["인셉션"], "media": "tv", "runtimeMax": 60}


def kept_everything():
    return model_output(intent="refine", reference_titles=["인셉션"], filters={"media": "tv", "runtime_max": 60})


def next_request(code, query="응", filters=None):
    return body(
        query=query, previousInterpretation=interpretation(filters=filters or REFERENCE_AND_TV),
        previousConditionNoticeCode=code,
    )  # fmt: skip


def test_notice_made_while_on_is_handled_after_switching_off(world):
    # 켠 상태의 안내(② TV 시간)가 저장된 뒤 스위치를 껐다. 다음 요청은 거절되지 않고 지금의 안내(① 기준 작품)가 나간다
    data = notice_only(world, kept_everything(), next_request(TV_RUNTIME), enabled=False)
    assert data["messageCode"] == REFERENCE and data["interpretation"]["filters"] == REFERENCE_AND_TV


def test_releasing_the_time_after_switching_off_leaves_the_reference_notice(world):
    output = model_output(intent="refine", reference_titles=["인셉션"], filters={"media": "tv"})
    data = notice_only(world, output, next_request(TV_RUNTIME, "시간 제한은 빼줘"), enabled=False)
    assert data["messageCode"] == REFERENCE and "runtimeMax" not in data["interpretation"]["filters"]


def test_notice_made_while_off_is_handled_after_switching_on(world):
    # 끈 상태의 안내(① 기준 작품)가 저장된 뒤 스위치를 켰다. 조건을 그대로 이어가면 남은 미지원 조건(TV 시간)을 안내한다
    data = notice_only(world, kept_everything(), next_request(REFERENCE))
    assert data["messageCode"] == TV_RUNTIME


def test_reference_notice_made_while_off_is_searched_after_switching_on(world):
    # 다른 미지원 조건이 없으면 기준 작품으로 검색한다(공통 스키마 5.1절의 예)
    only_reference = {"referenceTitles": ["인셉션"], "media": "movie"}
    output = model_output(intent="refine", reference_titles=["인셉션"], filters={"media": "movie"})
    fake, client = world([output, search_picks()], db_result=found)
    data = valid(post(client, next_request(REFERENCE, filters=only_reference)))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    assert fake.db_calls[0]["reference_titles"] == ["인셉션"]


def test_that_condition_releases_the_announced_reference_and_searches(world):
    # "그 조건"은 저장된 코드의 종류(기준 작품)를 푼다. 풀고 나면 검색 함수에 제목을 보내지 않는다
    only_reference = {"referenceTitles": ["인셉션"], "media": "movie"}
    output = model_output(intent="refine", filters={"media": "movie"})
    fake, client = world([output, search_picks()], db_result=found)
    data = valid(post(client, next_request(REFERENCE, "그 조건은 빼줘", only_reference)))
    assert data["responseType"] == "RECOMMEND" and "referenceTitles" not in data["interpretation"]["filters"]
    assert "reference_titles" not in fake.db_calls[0]


# 아래 다섯은 위 다섯과 같은 상황을 변경 표시 경로(app/followup.py, FOLLOWUP_MARKS_ENABLED)로 확인한다


def marks(**changes):
    return {
        "intent": "refine", "detail_intent": "same_again", "set": [], "release": [],
        "semantic_query": "잔잔한 영화", "clarify_question": "", **changes,
    }  # fmt: skip


def released(field, quote):
    return marks(detail_intent="release", release=[{"field": field, "value": [], "quote": quote}])


@pytest.mark.usefixtures("followup_marks")
def test_followup_marks_notice_made_while_on_is_handled_after_switching_off(world):
    data = notice_only(world, marks(detail_intent="agree_unclear"), next_request(TV_RUNTIME), enabled=False)
    assert data["messageCode"] == REFERENCE and data["interpretation"]["filters"] == REFERENCE_AND_TV


@pytest.mark.usefixtures("followup_marks")
def test_followup_marks_releasing_the_time_after_switching_off_leaves_the_reference_notice(world):
    output = released("runtime_max", "시간 제한은 빼줘")
    data = notice_only(world, output, next_request(TV_RUNTIME, "시간 제한은 빼줘"), enabled=False)
    assert data["messageCode"] == REFERENCE and "runtimeMax" not in data["interpretation"]["filters"]
    assert data["interpretation"]["filters"]["referenceTitles"] == ["인셉션"]


@pytest.mark.usefixtures("followup_marks")
def test_followup_marks_notice_made_while_off_is_handled_after_switching_on(world):
    data = notice_only(world, marks(detail_intent="agree_unclear"), next_request(REFERENCE))
    assert data["messageCode"] == TV_RUNTIME


@pytest.mark.usefixtures("followup_marks")
def test_followup_marks_reference_notice_made_while_off_is_searched_after_switching_on(world):
    only_reference = {"referenceTitles": ["인셉션"], "media": "movie"}
    fake, client = world([marks(detail_intent="agree_unclear"), search_picks()], db_result=found)
    data = valid(post(client, next_request(REFERENCE, filters=only_reference)))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    assert fake.db_calls[0]["reference_titles"] == ["인셉션"]


@pytest.mark.usefixtures("followup_marks")
def test_followup_marks_that_condition_releases_the_announced_reference_and_searches(world):
    only_reference = {"referenceTitles": ["인셉션"], "media": "movie"}
    fake, client = world([released("@unspecified", "그 조건은 빼줘"), search_picks()], db_result=found)
    data = valid(post(client, next_request(REFERENCE, "그 조건은 빼줘", only_reference)))
    assert data["responseType"] == "RECOMMEND" and "referenceTitles" not in data["interpretation"]["filters"]
    assert "reference_titles" not in fake.db_calls[0]


@pytest.mark.parametrize("enabled", [True, False])
def test_a_code_that_is_neither_is_rejected_whatever_the_switch(world, enabled):
    _, client = world([kept_everything()], enabled=enabled)
    response = post(client, next_request(EXCLUDE))
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_requests_without_titles_are_the_same_whether_the_switch_is_on_or_off(world):
    seen = []
    for enabled in (False, True):
        fake, client = world([model_output(), search_picks()], enabled=enabled)
        data = valid(post(client, body()))
        seen.append((fake.db_calls, data["recommendations"], data["interpretation"]))
    assert seen[0] == seen[1] and set(seen[0][0][0]) == BASE_KEYS
