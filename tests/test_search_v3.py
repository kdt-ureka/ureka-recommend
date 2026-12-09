"""검색 함수 v2·v3 선택(이슈 #96) 시험. 합성 데이터와 가짜 DB 함수만 쓴다(실제 DB·Gemini 호출 없음).

정본: ureka-docs `db/erd-v1.1/18_검색함수_v3_인터페이스_정의서.md`, 요청·결과 schema `검색함수_계약/v3/`.
"""

import asyncio
import copy
import json
import logging
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import database, search_v2, search_v3
from app.candidates import SearchSpec
from app.config import Settings, get_settings
from app.errors import SearchError
from app.main import app
from app.schemas import ClickPreference, Preferences
from app.search_v2 import V2, Contract, build_search_spec, contract_for, parse_result, validate_body
from tests.test_followup import wire
from tests.test_interpret import model_output
from tests.test_observability import leaked, spans, traced  # noqa: F401  (traced는 pytest fixture)
from tests.test_rag_api import TOKEN, body, interpretation
from tests.test_readiness import FATAL, OK, make_settings, mapping, run_probe  # noqa: F401  (mapping은 fixture)
from tests.test_retrieval import RULES3, SCREEN_GENRES, World, genre_body, post, search_picks, valid
from tests.test_retrieval import world as world_v2  # noqa: F401  (fixture 이름을 바꿔 가져온다)
from tests.test_search_v2 import (
    DEFAULT_FILTERS,
    EXCLUDED,
    GENRE_DRAMA,
    OTT1,
    RULES,
    make_result,
    make_spec,
    rejected,
    uid,
)

V3 = Contract(3, "rag-search-v3", "rag-rerank-v3")
TRIAL = Contract(3, "rag-search-v3", "rag-rerank-v3.1")  # #154 시험처럼 기본이 아닌 정책
CLICK_A, CLICK_B, IGNORED = uid(501, 4), uid(502, 4), uid(503, 4)
SECRET_CLICK = "00000000-0000-4000-8000-00000000a5c7"  # 새어 나가면 안 되는 합성 클릭 작품 ID
BASIS = {"clicked_count": 2, "genre_trust": 0.4, "country_trust": 1.0, "base_rates_counted_at": "2026-12-09T02:33:23Z"}
DOCS = Path(__file__).resolve().parents[2] / "ureka-docs/db/erd-v1.1/검색함수_계약/v3"


def clicks(*items, ignored=()):
    return ClickPreference(
        version="click-pref-v1",
        clicks=[{"contentId": cid, "weight": weight} for cid, weight in items],
        ignoredContentIds=list(ignored),
        computedAt="2026-12-09T00:00:00Z",
    )


def v3_spec(click=None, countries=(), **extra) -> SearchSpec:
    spec = make_spec(
        filters=DEFAULT_FILTERS, conditions={"maxRuntimeMinutes": 120}, excluded=[EXCLUDED], genres=[GENRE_DRAMA],
        ott=[OTT1], **extra,
    )  # fmt: skip
    preferences = Preferences(
        genreIds=[GENRE_DRAMA], ottProviderIds=[OTT1], eraIds=[], countryCodes=list(countries)
    )  # 시대는 v3에 가지 않는다
    return spec.model_copy(update={"preferences": preferences, "click_preference": click})


def v3_body(click=None, contract=V3, **extra) -> dict:
    return build_search_spec(v3_spec(click, **extra), copy.deepcopy(RULES), contract)


def v3_result(body: dict, relevance=2, famous=2, preference=0.3, basis=None, **row_changes) -> dict:
    """v2 합성 결과를 v3 모양으로 바꾼다. 점수 식은 v2와 같다(관련도 0.85·0.15·0.20, 유명작 1·0.20)."""
    raw = make_result(body, relevance, famous, preference, **row_changes)
    raw["contract_version"] = body["contract_version"]
    raw["metadata"]["policy_version"] = body["policy_version"]
    raw["metadata"]["capabilities"]["filters"] += ["countries_none", "languages_none"]
    sent = len(body["preference"]["clicks"])
    trust = BASIS["genre_trust"] if sent else 0.0  # 누른 작품이 없으면 신뢰도는 0이다(4.3절)
    default = {**BASIS, "clicked_count": sent, "genre_trust": trust, "country_trust": trust}
    raw["metadata"]["preference_basis"] = dict(default if basis is None else basis)
    return raw


# ------------------------------------------------------------------ 설정


def test_the_default_is_v2_and_v3_uses_the_configured_policy():
    assert contract_for(Settings(_env_file=None)) == V2
    assert contract_for(Settings(_env_file=None, search_function="v3")) == V3
    trial = Settings(_env_file=None, search_function="v3", search_policy_v3="rag-rerank-v3.1")
    assert contract_for(trial) == TRIAL


@pytest.mark.parametrize(
    "changes",
    [
        {"search_function": "v4"},
        {"search_function": "V3"},
        {"search_policy_v3": ""},
        {"search_policy_v3": "   "},
        {"search_policy_v3": " rag-rerank-v3"},  # 응답 기록에서 양끝 공백이 지워져 기본 정책처럼 보인다(F-96-001)
        {"search_policy_v3": "rag-rerank-v3\n"},
        {"search_policy_v3": "x" * 101},
    ],
)
def test_bad_function_or_policy_name_stops_at_startup(changes):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{"search_function": "v3", **changes})
    if "search_policy_v3" in changes:
        # v2는 쓰지 않는 v3 정책 값 때문에 시작이 막히지 않는다(같은 설정으로 v3 → v2 되돌리기)
        assert contract_for(Settings(_env_file=None, search_function="v2", **changes)) == V2


@pytest.mark.parametrize("name", ["rag-rerank-v3:trial", "시험 정책 1", "x" * 100])
def test_any_policy_name_the_function_accepts_is_kept_as_is(name):
    # V28은 공백만인 값과 100자 초과만 거절한다. 이름을 바꾸지 않고 그대로 보내고 응답과 대조한다(F-96-001)
    contract = contract_for(Settings(_env_file=None, search_function="v3", search_policy_v3=name))
    assert contract.policy_version == name
    body = v3_body(contract=contract)
    assert body["policy_version"] == name
    parse_result(v3_result(body), body)
    assert contract_for(Settings(_env_file=None, search_policy_v3=name)) == V2  # v2 설정은 이 값을 쓰지 않는다


# ------------------------------------------------------------------ v3 입력


def test_v3_body_has_six_preference_keys_and_no_era():
    body = v3_body(clicks((CLICK_A, 3), (CLICK_B, 1), ignored=[IGNORED]), countries=["KR", "JP"])
    assert (body["contract_version"], body["policy_version"]) == ("rag-search-v3", "rag-rerank-v3")
    assert body["preference"] == {
        "genre_ids": [18],
        "country_codes": ["KR", "JP"],
        "clicks": [{"content_id": CLICK_A, "weight": 3}, {"content_id": CLICK_B, "weight": 1}],
        "ignored_content_ids": [IGNORED],
        "genre_enabled": True,
        "country_enabled": True,
    }
    assert "release_date_ranges" not in json.dumps(body) and "computedAt" not in json.dumps(body)


def test_missing_or_empty_click_summary_sends_empty_lists_and_ignored_only_is_kept():
    for click in (None, clicks()):
        pref = v3_body(click)["preference"]
        assert (pref["clicks"], pref["ignored_content_ids"]) == ([], [])
    pref = v3_body(clicks(ignored=[IGNORED]))["preference"]
    assert (pref["clicks"], pref["ignored_content_ids"]) == ([], [IGNORED])


def test_the_switches_mean_only_what_this_question_decided():
    empty = make_spec().model_copy(update={"click_preference": clicks((CLICK_A, 1))})
    pref = build_search_spec(empty, copy.deepcopy(RULES), V3)["preference"]
    assert pref["genre_ids"] == [] and pref["genre_enabled"] is True  # 온보딩이 비어도 클릭 취향은 켜진다
    assert pref["country_codes"] == [] and pref["country_enabled"] is True
    assert v3_body(genre_explicit=True)["preference"]["genre_enabled"] is False
    # 이어진 조건까지 포함한 최종 포함 나라가 있으면 국가를 끈다. 뺄 나라만 있으면 켠다(L-254)
    spec = v3_spec(countries=["KR"]).model_copy(update={"filters": {**DEFAULT_FILTERS, "countries": ["KR"]}})
    assert build_search_spec(spec, copy.deepcopy(RULES), V3)["preference"]["country_enabled"] is False
    only_out = v3_spec().model_copy(update={"filters": {"countriesNone": ["JP"]}})
    assert search_v3.build_preference(only_out, copy.deepcopy(RULES))["country_enabled"] is True


def test_v2_ignores_the_click_summary_and_keeps_the_era_preference():
    body = build_search_spec(v3_spec(clicks((CLICK_A, 3))), copy.deepcopy(RULES))
    assert body["contract_version"] == "rag-search-v2" and set(body["preference"]) == {
        "genre_ids",
        "release_date_ranges",
        "genre_enabled",
        "era_enabled",
    }
    assert CLICK_A not in json.dumps(body)


BAD_PREFERENCES = {
    "키 하나 더": lambda p: p.update(era_enabled=False),
    "키 하나 빠짐": lambda p: p.pop("country_codes"),
    "클릭 31개": lambda p: p.update(clicks=[{"content_id": uid(600 + n, 4), "weight": 1} for n in range(31)]),
    "무게 0": lambda p: p["clicks"][0].update(weight=0),
    "무게 101": lambda p: p["clicks"][0].update(weight=101),
    "무게 실수": lambda p: p["clicks"][0].update(weight=1.0),
    "무게 참거짓": lambda p: p["clicks"][0].update(weight=True),
    "클릭 키 더": lambda p: p["clicks"][0].update(clicked_at="x"),
    "클릭 ID 형식": lambda p: p["clicks"][0].update(content_id="not-a-uuid"),
    "클릭 ID 중복(대소문자)": lambda p: p["clicks"].append({"content_id": CLICK_A.upper(), "weight": 1}),
    "클릭과 관심 없음 겹침": lambda p: p["ignored_content_ids"].append(CLICK_A),
    "관심 없음 201개": lambda p: p.update(ignored_content_ids=[uid(700 + n, 4) for n in range(201)]),
    "관심 없음 중복": lambda p: p["ignored_content_ids"].append(IGNORED.upper()),
    "국가 소문자": lambda p: p.update(country_codes=["kr"]),
    "국가 중복": lambda p: p.update(country_codes=["KR", "KR"]),
    "국가 101개": lambda p: p.update(country_codes=[f"{chr(65 + n // 26)}{chr(65 + n % 26)}" for n in range(101)]),
    "끄는 표시가 문자열": lambda p: p.update(country_enabled="true"),
    "장르 0": lambda p: p.update(genre_ids=[0]),
}


@pytest.mark.parametrize("name", BAD_PREFERENCES)
def test_v3_preference_outside_the_contract_is_not_sent(name):
    body = v3_body(clicks((CLICK_A, 3), ignored=[IGNORED]))
    BAD_PREFERENCES[name](body["preference"])
    rejected(lambda: validate_body(body, V3))


def test_upper_bounds_are_accepted():
    body = v3_body()
    body["preference"].update(
        clicks=[{"content_id": uid(600 + n, 4), "weight": 100} for n in range(30)],
        ignored_content_ids=[uid(700 + n, 4) for n in range(200)],
        country_codes=[f"{chr(65 + n // 26)}{chr(65 + n % 26)}" for n in range(100)],
    )
    validate_body(body, V3)


def test_body_for_one_contract_is_not_sent_under_the_other():
    rejected(lambda: validate_body(v3_body(), V2))
    rejected(lambda: validate_body(v3_body(), TRIAL))  # 정책 이름이 설정과 다르다
    rejected(lambda: validate_body(build_search_spec(make_spec(), copy.deepcopy(RULES)), V3))


# ------------------------------------------------------------------ v3 요청 schema (docs 저장소가 옆에 있을 때만)


def schema_errors(value, schema, path="$") -> list[str]:
    """요청 schema가 쓰는 낱말만 보는 작은 검사기(jsonschema는 의존성에 없다)."""
    errors = []
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float), "integer": int}
    if kind and not (isinstance(value, types[kind]) and not (kind in ("integer", "number") and type(value) is bool)):
        return [f"{path}: type"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: const")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: enum")
    if "pattern" in schema and not re.search(schema["pattern"], value):
        errors.append(f"{path}: pattern")
    if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{path}: range")
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", math.inf) or len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: items count")
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            errors.append(f"{path}: unique")
        for n, item in enumerate(value):
            errors += schema_errors(item, schema.get("items", {}), f"{path}[{n}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        errors += [f"{path}.{key}: required" for key in schema.get("required", []) if key not in value]
        if schema.get("additionalProperties") is False:
            errors += [f"{path}.{key}: extra" for key in value if key not in props]
        for key, item in value.items():
            if key in props:
                errors += schema_errors(item, props[key], f"{path}.{key}")
    return errors


@pytest.mark.skipif(not DOCS.exists(), reason="ureka-docs 공용 schema가 없다")
@pytest.mark.parametrize("click", [None, clicks((CLICK_A, 3), (CLICK_B, 100), ignored=[IGNORED])])
def test_built_v3_body_passes_the_shared_request_schema(click):
    schema = json.loads((DOCS / "request.schema.json").read_text())["properties"]["p_spec"]
    assert schema_errors(v3_body(click, countries=["KR"]), schema) == []


# ------------------------------------------------------------------ v3 응답


def test_valid_v3_response_becomes_candidates_and_keeps_the_basis():
    body = v3_body(clicks((CLICK_A, 3), (CLICK_B, 1)))
    result = parse_result(v3_result(body, preference=0.6372), body)  # 취향은 연속 값이다
    assert len(result.relevance) == 2 and len(result.famous) == 2 and result.policy_version == "rag-rerank-v3"
    assert result.search_record["preference_basis"] == {**BASIS, "clicked_count": 2, "country_trust": 0.4}
    assert all(c.content_id.startswith("00000000-0000-4000") for c in result.relevance)


def test_famous_candidates_with_a_positive_semantic_score_are_valid():
    body = v3_body()
    raw = v3_result(body)
    assert all(row["score_parts"]["semantic"] > 0 for row in raw["famous"])  # 공용 예시의 유명작은 의미가 0이다
    parse_result(raw, body)


BAD_RESULTS = {
    "v2 응답": lambda r: r.update(contract_version="rag-search-v2"),
    "정책 다름": lambda r: r["metadata"].update(policy_version="rag-rerank-v3.1"),
    "근거 없음": lambda r: r["metadata"].pop("preference_basis"),
    "근거 키 더": lambda r: r["metadata"]["preference_basis"].update(extra=1),
    "누른 수가 보낸 수보다 큼": lambda r: r["metadata"]["preference_basis"].update(clicked_count=3),
    "누른 수 음수": lambda r: r["metadata"]["preference_basis"].update(clicked_count=-1),
    "누른 수 실수": lambda r: r["metadata"]["preference_basis"].update(clicked_count=1.0),
    "신뢰도 1 초과": lambda r: r["metadata"]["preference_basis"].update(genre_trust=1.2),
    "신뢰도 문자열": lambda r: r["metadata"]["preference_basis"].update(country_trust="1"),
    "신뢰도 NaN": lambda r: r["metadata"]["preference_basis"].update(country_trust=math.nan),
    "시각 형식": lambda r: r["metadata"]["preference_basis"].update(base_rates_counted_at="2026-12-09 02:33:23"),
    "시각 null": lambda r: r["metadata"]["preference_basis"].update(base_rates_counted_at=None),
    "없는 시각": lambda r: r["metadata"]["preference_basis"].update(base_rates_counted_at="2026-02-30T99:99:99Z"),
    "취향 1 초과": lambda r: r["relevance"][0]["score_parts"].update(preference=1.5),
    "취향 음수": lambda r: r["relevance"][0]["score_parts"].update(preference=-0.1),
    "점수 합 틀림": lambda r: r["relevance"][0].update(score=r["relevance"][0]["score"] + 0.01),
    "유명작 점수 합 틀림": lambda r: r["famous"][0].update(score=r["famous"][0]["score"] + 0.01),
}


@pytest.mark.parametrize("name", BAD_RESULTS)
def test_v3_response_outside_the_contract_is_rejected_as_a_whole(name):
    body = v3_body(clicks((CLICK_A, 3), (CLICK_B, 1)))
    raw = v3_result(body)
    BAD_RESULTS[name](raw)
    rejected(lambda: parse_result(raw, body))


def test_trust_is_zero_when_nothing_was_clicked():
    # 누른 작품이 0편이면 두 신뢰도는 정책과 상관없이 0이다(정의서 4.3절, F-96-004)
    for contract in (V3, TRIAL):
        body = v3_body(contract=contract)
        parse_result(v3_result(body, basis={**BASIS, "clicked_count": 0, "genre_trust": 0, "country_trust": 0.0}), body)
        for key in ("genre_trust", "country_trust"):
            broken = v3_result(
                body, basis={**BASIS, "clicked_count": 0, "genre_trust": 0, "country_trust": 0, key: 0.9}
            )
            rejected(lambda broken=broken, body=body: parse_result(broken, body))
    # 누른 작품이 있으면 꺼진 항목도 신뢰도를 보낼 수 있다
    body = v3_body(clicks((CLICK_A, 1)), genre_explicit=True)
    parse_result(v3_result(body, basis={**BASIS, "clicked_count": 1, "genre_trust": 0.1, "country_trust": 0.1}), body)


def test_preference_must_be_zero_when_both_switches_are_off():
    spec = v3_spec(genre_explicit=True).model_copy(update={"filters": {**DEFAULT_FILTERS, "countries": ["KR"]}})
    body = build_search_spec(spec, copy.deepcopy(RULES), V3)
    assert (body["preference"]["genre_enabled"], body["preference"]["country_enabled"]) == (False, False)
    parse_result(v3_result(body, preference=0.0), body)
    rejected(lambda: parse_result(v3_result(body, preference=0.2), body))


def switch_body(genre_on: bool, country_on: bool, contract=V3) -> dict:
    spec = v3_spec(genre_explicit=not genre_on)
    if not country_on:
        spec = spec.model_copy(update={"filters": {**DEFAULT_FILTERS, "countries": ["KR"]}})
    body = build_search_spec(spec, copy.deepcopy(RULES), contract)
    assert (body["preference"]["genre_enabled"], body["preference"]["country_enabled"]) == (genre_on, country_on)
    return body


@pytest.mark.parametrize("genre_on, country_on, limit", [(True, True, 1.0), (True, False, 0.7), (False, True, 0.3)])
def test_default_policy_preference_stays_under_the_share_of_the_switched_on_terms(genre_on, country_on, limit):
    # 기본 정책의 취향 = 0.7 × 장르 항 + 0.3 × 국가 항. 꺼진 항은 0이다(F-96-002)
    body = switch_body(genre_on, country_on)
    parse_result(v3_result(body, preference=limit), body)
    if limit < 1:
        rejected(lambda: parse_result(v3_result(body, preference=limit + 0.01), body))
    # 다른 정책은 항의 비율을 알 수 없어 0~1만 본다
    trial = switch_body(genre_on, country_on, TRIAL)
    parse_result(v3_result(trial, preference=0.9), trial)


def test_other_policies_skip_only_the_score_sum():
    body = v3_body(contract=TRIAL)
    raw = v3_result(body)
    raw["relevance"][0]["score"] += 0.01  # 다른 정책은 가중치를 알 수 없어 합을 보지 않는다(L-253)
    raw["famous"][0]["score"] += 0.01
    parse_result(raw, body)
    for name in ("취향 1 초과", "근거 없음", "v2 응답"):  # 값 범위·형식·버전 검사는 그대로다
        broken = v3_result(body)
        BAD_RESULTS[name](broken)
        rejected(lambda broken=broken: parse_result(broken, body))
    wrong = v3_result(body)
    wrong["metadata"]["policy_version"] = "rag-rerank-v3"
    rejected(lambda: parse_result(wrong, body))  # 요청과 응답의 정책은 같아야 한다


@pytest.mark.parametrize("slot", ["relevance", "famous"])
def test_other_policies_still_keep_the_total_score_between_zero_and_two(slot):
    # 의미 + 인지도 = 1(V6), 취향 비중·값 0~1이라 어떤 정책이든 총점은 0~2다(F-96-003)
    body = v3_body(contract=TRIAL)
    for score, ok in ((2.0, True), (0.0, True), (2.01, False), (-0.01, False), (1e20, False)):
        raw = v3_result(body)
        index = 0 if score >= 1 else -1  # 순서 검사에 걸리지 않게 큰 값은 첫 후보, 작은 값은 마지막 후보에 둔다
        raw[slot][index]["score"] = score
        if ok:
            parse_result(raw, body)
        else:
            rejected(lambda raw=raw: parse_result(raw, body))


def test_v2_response_checks_are_unchanged_by_v3_fields():
    body = build_search_spec(make_spec(), copy.deepcopy(RULES))
    raw = make_result(body)
    raw["metadata"]["preference_basis"] = BASIS
    rejected(lambda: parse_result(raw, body))  # v2 응답에는 이 키가 없다(additionalProperties false)


@pytest.mark.skipif(not DOCS.exists(), reason="ureka-docs 공용 예시가 없다")
def test_shared_v3_examples_pass_with_their_matching_requests():
    request = json.loads((DOCS / "request.example.json").read_text())["p_spec"]
    raw = json.loads((DOCS / "result.example.json").read_text())
    result = parse_result(raw, request)
    assert len(result.relevance) == 1 and len(result.famous) == 1
    parse_result(json.loads((DOCS / "result_zero.example.json").read_text()), {**request, "relevance_limit": 10})
    titled = {**request, "reference_titles": ["없는 작품 제목"], "reference_weight": 0.5}
    titled["exclude_titles"] = ["예시 작품 B"]
    result = parse_result(json.loads((DOCS / "result_reference_none.example.json").read_text()), titled)
    assert result.reference_missing is True and result.relevance == []


# ------------------------------------------------------------------ 공급자와 준비 점검


def v3_settings(tmp_path, **changes):
    path = tmp_path / "map.json"
    path.write_text(json.dumps(RULES))
    return Settings(
        _env_file=None, gemini_api_key="synthetic", mapping_file=str(path), pg_dsn="postgresql://x",
        search_function="v3", **changes,
    )  # fmt: skip


def test_source_calls_the_configured_function(tmp_path, monkeypatch):
    calls = {"v2": [], "v3": []}

    def fake(name):
        async def search(settings, vector, body, deadline):
            calls[name].append(body)
            return v3_result(body) if name == "v3" else make_result(body, preference=0.0)

        return search

    monkeypatch.setattr(search_v2, "search_v2", fake("v2"))
    monkeypatch.setattr(search_v2, "search_v3", fake("v3"))
    from tests.test_search_v2 import source_fixture

    source, _ = source_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(search_v2, "search_v2", fake("v2"))  # source_fixture가 바꿔 끼운 것을 다시 바꾼다
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    asyncio.run(source.fetch(v3_spec(clicks((CLICK_A, 3))), deadline))  # 기본 설정은 v2
    assert len(calls["v2"]) == 1 and calls["v3"] == []
    source.settings = v3_settings(tmp_path)
    result = asyncio.run(source.fetch(v3_spec(clicks((CLICK_A, 3))), deadline))
    (body,) = calls["v3"]
    assert body["contract_version"] == "rag-search-v3" and body["preference"]["clicks"][0]["content_id"] == CLICK_A
    assert result.policy_version == "rag-rerank-v3"


class FakeFunctions:
    """준비 점검이 부르는 두 함수. v3이 불렸는지와 받은 입력을 기록한다."""

    def __init__(self, monkeypatch, v3=None, error=None):
        self.v2, self.v3 = [], []
        self.result = v3 or (lambda body: v3_result(body, 0, 0, 0.0))
        self.error = error

        async def search_v2_fake(settings, vector, body, deadline):
            self.v2.append(body)
            return make_result(body, 0, 0, 0.0)

        async def search_v3_fake(settings, vector, body, deadline):
            self.v3.append(body)
            if self.error:
                raise self.error
            return self.result(body)

        monkeypatch.setattr("app.readiness.search_v2", search_v2_fake)
        monkeypatch.setattr("app.readiness.search_v3", search_v3_fake)


def test_probe_uses_the_same_v3_contract(mapping, monkeypatch):  # noqa: F811
    functions = FakeFunctions(monkeypatch)
    assert run_probe(make_settings(mapping, search_function="v3")) == OK
    ((body,),) = [functions.v3]
    assert functions.v2 == [] and body["contract_version"] == "rag-search-v3"
    assert body["policy_version"] == "rag-rerank-v3" and body["preference"]["clicks"] == []
    # 응답의 버전이나 정책이 요청과 다르면 실패다(가짜 결과는 요청을 따르므로 직접 바꾼다)
    FakeFunctions(monkeypatch, v3=lambda body: {**v3_result(body, 0, 0, 0.0), "contract_version": "rag-search-v2"})
    assert run_probe(make_settings(mapping, search_function="v3")) == FATAL

    def other_policy(body):
        raw = v3_result(body, 0, 0, 0.0)
        raw["metadata"]["policy_version"] = "rag-rerank-v3.1"
        return raw

    FakeFunctions(monkeypatch, v3=other_policy)
    assert run_probe(make_settings(mapping, search_function="v3")) == FATAL


@pytest.mark.parametrize(
    "error",
    [
        SearchError(503, "POLICY_VERSION_UNAVAILABLE"),  # 꺼진 정책·다른 식의 정책·빈 기준 비율 표
        SearchError(503, "COMMON_SERVICE_UNAVAILABLE"),  # 함수 없음·권한 없음(일시적이 아님)
    ],
)
def test_probe_failures_of_v3_are_fatal_and_do_not_fall_back_to_v2(mapping, monkeypatch, error):  # noqa: F811
    functions = FakeFunctions(monkeypatch, error=error)
    assert run_probe(make_settings(mapping, search_function="v3")) == FATAL
    assert functions.v2 == []  # v2로 자동 전환하지 않는다


def test_probe_needs_the_same_capabilities_from_v3(mapping, monkeypatch):  # noqa: F811
    def result(body):
        raw = v3_result(body, 0, 0, 0.0)
        raw["metadata"]["capabilities"]["filters"].remove("people")
        return raw

    FakeFunctions(monkeypatch, v3=result)
    assert run_probe(make_settings(mapping, search_function="v3")) == FATAL


class FakeError(Exception):
    def __init__(self, code):
        self.sqlstate = "22023"
        self.diag = SimpleNamespace(message_detail=json.dumps({"domain_code": code}))


@pytest.mark.parametrize("code", ["INVALID_SEARCH_INPUT", "UNSUPPORTED_FILTER"])
def test_v3_contract_violations_from_the_database_are_503_not_400(code, caplog):
    with caplog.at_level(logging.ERROR):
        error = database.database_error(FakeError(code), 3)
    assert (error.status, error.code) == (503, "COMMON_SERVICE_UNAVAILABLE")
    assert f"Search v3 contract violation: {code}" in caplog.text
    assert database.database_error(FakeError("POLICY_VERSION_UNAVAILABLE"), 3).code == "POLICY_VERSION_UNAVAILABLE"
    if code == "INVALID_SEARCH_INPUT":
        assert database.database_error(FakeError(code), 1).status == 400  # v1은 그대로다


# ------------------------------------------------------------------ 끝까지 연결 (요청 → 해석 → 검색)


@pytest.fixture
def world(tmp_path, monkeypatch, world_v2):  # noqa: F811
    """test_retrieval의 가짜 세계에서 검색 함수 설정만 v3로 바꾼다."""

    def start(replies, search_function="v3", **kwargs):
        fake, client = world_v2(replies, **kwargs)
        settings = app.dependency_overrides[get_settings]().model_copy(update={"search_function": search_function})
        app.dependency_overrides[get_settings] = lambda: settings
        monkeypatch.setattr("app.search_v2.search_v3", fake.search)
        fake.db_result = (lambda spec: v3_result(spec, 2, 1, 0.0)) if search_function == "v3" else fake.db_result
        return fake, client

    return start


def click_payload(*ids, ignored=()):
    return {
        "version": "click-pref-v1",
        "clicks": [{"contentId": cid, "weight": 3} for cid in ids],
        "ignoredContentIds": list(ignored),
        "computedAt": "2026-12-09T00:00:00Z",
    }


def test_chat_request_sends_clicks_and_country_to_v3(world):
    fake, client = world([model_output(), search_picks()])
    payload = body(clickPreference=click_payload(CLICK_A, ignored=[IGNORED]))
    payload["preferences"]["countryCodes"] = ["KR"]
    data = valid(post(client, payload))
    assert data["metadata"]["policyVersion"] == "rag-rerank-v3"
    pref = fake.db_calls[0]["preference"]
    assert pref["clicks"] == [{"content_id": CLICK_A, "weight": 3}] and pref["ignored_content_ids"] == [IGNORED]
    assert pref["country_codes"] == ["KR"] and pref["genre_enabled"] and pref["country_enabled"]


@pytest.mark.parametrize("name", ["rag-rerank-v3:trial 한글", "x" * 100])
def test_policy_name_is_the_same_from_settings_to_the_http_response(world, name):
    # 설정 → DB 인자 → 응답 대조 → 후보 묶음 → HTTP metadata까지 같은 이름이다(F-96-001)
    fake, client = world([model_output(), search_picks()])
    settings = app.dependency_overrides[get_settings]().model_copy(update={"search_policy_v3": name})
    app.dependency_overrides[get_settings] = lambda: settings
    data = valid(post(client, body()))
    assert fake.db_calls[0]["policy_version"] == name and data["metadata"]["policyVersion"] == name


def test_v2_setting_receives_clicks_but_ignores_them(world):
    fake, client = world([model_output(), search_picks()], search_function="v2")
    valid(post(client, body(clickPreference=click_payload(CLICK_A))))
    assert fake.db_calls[0]["contract_version"] == "rag-search-v2" and CLICK_A not in json.dumps(fake.db_calls)


def test_genre_request_turns_the_genre_term_off_and_keeps_the_country_term(world):
    # 장르 추천에는 클릭 요약이 오지 않는다(공통 스키마 2절, 요청 검사가 거절한다)
    from tests.test_recommend import gen, pick

    fake, client = world([gen(pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))])
    payload = genre_body()
    payload["preferences"]["countryCodes"] = ["KR"]
    valid(post(client, payload))
    pref = fake.db_calls[0]["preference"]
    assert pref["genre_enabled"] is False and pref["country_enabled"] is True
    assert pref["country_codes"] == ["KR"] and pref["clicks"] == []
    assert len(fake.db_calls[0]["filter_groups"]) == len(SCREEN_GENRES) and RULES3  # 화면 장르는 필수 그룹(기존)


def previous_with_country():
    return interpretation(intent="refine", filters={"countries": ["KR"]}, semanticQuery="잔잔한 영화")


def test_carried_include_country_turns_the_country_term_off_in_the_rewrite_path(world):
    reply = model_output(intent="refine", filters={**model_output()["filters"], "country": ["KR"]})
    fake, client = world([reply, search_picks()])
    valid(post(client, body(query="더 보여 줘", previousInterpretation=previous_with_country())))
    assert fake.db_calls[0]["filters"]["countries"] == ["KR"]
    assert fake.db_calls[0]["preference"]["country_enabled"] is False


def test_carried_include_country_turns_the_country_term_off_in_the_marked_path(world, followup_marks):
    fake, client = world([wire(detail_intent="same_again"), search_picks()])
    valid(post(client, body(query="같은 조건으로 더", previousInterpretation=previous_with_country())))
    assert fake.db_calls[0]["filters"]["countries"] == ["KR"]
    assert fake.db_calls[0]["preference"]["country_enabled"] is False


def test_carried_exclusion_only_keeps_the_country_term_on_and_is_not_sent_without_the_name(world):
    # 이전 해석에 뺀 나라만 있으면(#90) 국가 항은 켜 둔다(L-254). 준비 점검이 이름을 확인하지 않았으면 넘기지 않는다
    # (넘기는 경우는 test_exclusion_filters.py)
    previous = interpretation(intent="refine", filters={"countriesNone": ["JP"]}, semanticQuery="잔잔한 영화")
    previous["conditionSources"] = {"filters.countriesNone": "CURRENT_TEXT"}
    reply = model_output(intent="refine")
    fake, client = world([reply, search_picks()])
    valid(post(client, body(query="더 보여 줘", previousInterpretation=previous)))
    sent = fake.db_calls[0]
    assert "countries" not in sent["filters"] and "countries_none" not in sent["filters"]
    assert sent["preference"]["country_enabled"] is True


# ------------------------------------------------------------------ 클릭 작품 ID가 밖으로 나가지 않는다


def test_click_ids_never_leave_through_response_logs_traces_or_model_input(world, traced, caplog):  # noqa: F811
    from app.config import Settings as RealSettings

    for failing in (False, True):
        fake, client = world([model_output(), search_picks()])
        settings = app.dependency_overrides[get_settings]()
        keys = {"langfuse_enabled": True, "langfuse_public_key": f"pk-click-{failing}", "langfuse_secret_key": "sk"}
        traced_settings = RealSettings.model_validate(
            {**settings.model_dump(), **keys, "langfuse_capture_text": True, "langfuse_base_url": "http://127.0.0.1:9"}
        )
        app.dependency_overrides[get_settings] = lambda s=traced_settings: s
        # 다른 시험 파일과 키 번호가 겹치면 SDK가 그 키의 전송 통로를 다시 쓴다. 이 시험만의 키를 쓴다
        _, exporter = traced(app, langfuse_capture_text=True, langfuse_public_key=f"pk-search-v3-click-{failing}")
        if failing:
            fake.db_error = SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        with caplog.at_level(logging.DEBUG):
            response = post(client, body(clickPreference=click_payload(SECRET_CLICK)))
        assert response.status_code == (503 if failing else 200)
        assert SECRET_CLICK in json.dumps(fake.db_calls)  # 검색 입력에는 들어간다
        assert fake.db_calls[0]["contract_version"] == "rag-search-v3"
        by_name, finished = spans(app, exporter)
        assert "recommend" in by_name and "interpret" in by_name  # 추적이 실제로 켜져 있었다
        assert not leaked(finished, SECRET_CLICK)
        assert SECRET_CLICK not in response.text and SECRET_CLICK not in caplog.text
        assert SECRET_CLICK not in json.dumps(fake.gemini_calls)
        assert SECRET_CLICK not in repr(v3_spec(clicks((SECRET_CLICK, 1))))
        caplog.clear()
    assert TOKEN and World
