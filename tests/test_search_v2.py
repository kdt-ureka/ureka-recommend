"""content 확장 검색 v2 어댑터 시험 (이슈 #50, 1단계). 합성 데이터만 쓴다. 실제 DB·Gemini는 부르지 않는다."""

import asyncio
import copy
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from fastapi import FastAPI

from app import database, search_v2
from app.candidates import CandidateSet, SearchSpec
from app.config import Settings
from app.errors import SearchError
from app.mapping import PROFILE, load_rules
from app.recommend import assemble
from app.schemas import Preferences
from app.search_v2 import SearchV2Source, build_search_spec, parse_result


def uid(n: int, version: int = 7) -> str:
    return f"00000000-0000-{version}000-8000-{n:012d}"


GENRE_DRAMA, GENRE_SF = uid(111), uid(112)
OTT1, OTT2, OTT_OFF = uid(11), uid(12), uid(19)
ERA_A, ERA_B, ERA_ANY, ERA_UNKNOWN = uid(31), uid(32), uid(35), uid(39)
EXCLUDED = uid(6)
RULES = {
    "mappingVersion": "synthetic-map",
    # 로컬 매핑 파일은 아직 v1이다. 어댑터는 이 값을 쓰지 않고 v2 정책 이름을 명시한다
    "policyVersion": "rag-rerank-v1",
    "embeddingProfile": PROFILE,
    "genres": {
        GENRE_DRAMA: {
            "groupOptionId": uid(101),
            "selectedOptionId": GENRE_DRAMA,
            "mediaTypes": ["movie", "tv"],
            "mustGenreIds": [],
            "anyGenreIds": [18],
        },
        GENRE_SF: {
            "groupOptionId": uid(102),
            "selectedOptionId": GENRE_SF,
            "mediaTypes": ["movie"],
            "mustGenreIds": [878],
            "anyGenreIds": [28, 12],
        },
    },
    "eras": {
        ERA_A: {"from": "2010-01-01", "to": "2019-12-31"},
        ERA_B: {"from": "2010-01-01", "to": "2019-12-31"},  # 다른 선택지가 같은 구간으로 매핑된다
        ERA_ANY: {"noPreference": True},  # 상관없어요: 구간 없음
    },
    "activeOttProviderIds": [OTT1, OTT2],
}


def make_spec(filters=None, conditions=None, excluded=None, genres=(), ott=(), eras=(), **extra) -> SearchSpec:
    return SearchSpec(
        query="비 오는 날 볼 영화",
        filters=filters or {},
        conditions=conditions or {},
        excluded_ids=excluded or [],
        preferences=Preferences(genreIds=list(genres), ottProviderIds=list(ott), eraIds=list(eras)),
        **extra,
    )


def build(spec: SearchSpec, rules: dict | None = None) -> dict:
    return build_search_spec(spec, rules or copy.deepcopy(RULES))


def rejected(call, status: int = 503, code: str = "COMMON_SERVICE_UNAVAILABLE") -> SearchError:
    with pytest.raises(SearchError) as error:
        call()
    assert (error.value.status, error.value.code) == (status, code)
    return error.value


# ------------------------------------------------------------------ 입력 조립

ALL_FILTERS = {
    "media": "movie",
    "genresAny": [18, 10749],
    "genresAll": [878],
    "genresNone": [27],
    "runtimeMin": 60,
    "runtimeMax": 120,
    "ratingMax": "15",
    "kidsSafe": True,
    "countries": ["KR"],
    "languages": ["ko"],
    "releaseYearMin": 2000,
    "releaseYearMax": 2020,
    "seasonsMin": 1,
    "seasonsMax": 3,
    "episodesMin": 1,
    "episodesMax": 20,
    "people": ["윤가람"],
}
SNAKE = {
    "media", "genres_any", "genres_all", "genres_none", "runtime_min", "runtime_max", "rating_max", "kids_safe",
    "countries", "languages", "release_year_min", "release_year_max", "seasons_min", "seasons_max", "episodes_min",
    "episodes_max", "people",
}  # fmt: skip


def test_minimal_spec_has_all_required_keys_and_v2_values():
    body = build(make_spec())
    assert set(body) == {
        "contract_version", "mapping_version", "policy_version", "embedding_profile", "filter_groups", "filters",
        "ott_provider_ids", "excluded_content_ids", "preference", "region", "offer_type", "relevance_limit",
        "famous_limit",
    }  # fmt: skip
    assert body["contract_version"] == "rag-search-v2"
    assert body["policy_version"] == "rag-rerank-v2"  # 매핑 파일의 v1 값을 쓰지 않는다
    assert body["mapping_version"] == "synthetic-map"
    assert body["embedding_profile"] == PROFILE
    assert (body["relevance_limit"], body["famous_limit"]) == (10, 5)  # candidate_limit 설정과 무관하다
    assert body["region"] == "KR" and body["offer_type"] == "flatrate"
    assert body["filters"] == {} and body["filter_groups"] == [] and "release_date_ranges" not in body
    assert body["preference"] == {
        "genre_ids": [], "release_date_ranges": [], "genre_enabled": False, "era_enabled": False,
    }  # fmt: skip


def test_all_seventeen_filter_keys_are_sent_in_snake_case():
    conditions = {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 120}
    body = build(make_spec(filters=ALL_FILTERS, conditions=conditions))
    assert set(body["filters"]) == SNAKE
    assert body["filters"]["genres_any"] == [18, 10749]
    assert body["filters"]["kids_safe"] is True and body["filters"]["people"] == ["윤가람"]


def test_empty_arrays_and_false_kids_safe_are_omitted_but_zero_bounds_are_kept():
    filters = {"genresAny": [], "people": [], "kidsSafe": False, "runtimeMin": 0, "seasonsMin": 0}
    body = build(make_spec(filters=filters, conditions={"minRuntimeMinutes": 0}))
    assert body["filters"] == {"runtime_min": 0, "seasons_min": 0}


@pytest.mark.parametrize(
    "field,value", [("referenceTitles", ["기생충"]), ("excludeTitles", ["기생충"]), ("scopeNote", "episode")]
)
def test_unsupported_conditions_are_never_sent_or_dropped(field, value):
    rejected(lambda: build(make_spec(filters={"genresAny": [18], field: value})))
    body = build(make_spec(filters={field: []} if field != "scopeNote" else {}))  # 빈 목록은 조건이 아니다
    assert field not in json.dumps(body)


def test_unknown_filter_key_is_rejected():
    rejected(lambda: build(make_spec(filters={"mood": ["잔잔한"]})))


@pytest.mark.parametrize("media", ["tv", "series", "variety"])
@pytest.mark.parametrize(
    "filters,conditions",
    [
        ({"runtimeMax": 60}, {"maxRuntimeMinutes": 60}),
        ({"runtimeMin": 0}, {"minRuntimeMinutes": 0}),  # 0도 시간 조건이다
    ],
)
def test_tv_runtime_is_blocked_on_both_time_paths(media, filters, conditions):
    rejected(lambda: build(make_spec(filters={"media": media, **filters}, conditions=conditions)))
    # 공개 조건 경로에만 남아도 막는다(해석 단계가 시간을 없앴어야 한다)
    rejected(lambda: build(make_spec(filters={"media": media}, conditions=conditions)))


def test_runtime_is_allowed_for_movie_and_for_unspecified_media():
    for media in ({"media": "movie"}, {}):
        body = build(make_spec(filters={**media, "runtimeMax": 90}, conditions={"maxRuntimeMinutes": 90}))
        assert body["filters"]["runtime_max"] == 90


def test_runtime_paths_that_differ_are_rejected():
    rejected(lambda: build(make_spec(filters={"runtimeMax": 90}, conditions={"maxRuntimeMinutes": 80})))
    rejected(lambda: build(make_spec(filters={}, conditions={"maxRuntimeMinutes": 80})))


@pytest.mark.parametrize(
    "filters",
    [
        {"people": ["가" * 101]},
        {"seasonsMax": 101},
        {"episodesMax": 10001},
        {"genresAny": [1_000_000_000]},
        {"genresAny": list(range(1, 102))},
        {"runtimeMax": 601},
        {"releaseYearMax": 10000},
        {"countries": ["KR"] * 2},
    ],
)
def test_values_above_v2_limits_are_rejected_not_truncated(filters):
    rejected(lambda: build(make_spec(filters=filters)))


def test_values_at_v2_limits_pass():
    filters = {
        "people": ["가" * 100], "seasonsMax": 100, "episodesMax": 10000, "genresAny": [999_999_999],
        "runtimeMax": 600, "releaseYearMax": 9999,
    }  # fmt: skip
    body = build(make_spec(filters=filters, conditions={"maxRuntimeMinutes": 600}))
    assert body["filters"]["people"] == ["가" * 100]


def test_filter_groups_come_only_from_screen_confirmed_genres():
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA, GENRE_SF]}, genres=[]))
    groups = {g["group_option_id"]: g for g in body["filter_groups"]}
    assert set(groups) == {uid(101), uid(102)}
    assert groups[uid(102)]["must_genre_ids"] == [878] and groups[uid(102)]["any_genre_ids"] == [12, 28]
    assert groups[uid(102)]["selected_option_ids"] == [GENRE_SF]


def test_preference_genres_are_not_turned_into_required_groups():
    body = build(make_spec(genres=[GENRE_DRAMA]))
    assert body["filter_groups"] == []  # 선호 장르는 필수 조건이 아니다
    assert body["preference"]["genre_ids"] == [18] and body["preference"]["genre_enabled"] is True


def test_unknown_confirmed_genre_is_a_configuration_failure():
    rejected(lambda: build(make_spec(conditions={"genreIds": [uid(555)]})))


def test_group_limit_is_enforced_on_the_final_spec():
    rules = copy.deepcopy(RULES)
    for n in range(21):
        rules["genres"][uid(200 + n)] = {
            **RULES["genres"][GENRE_DRAMA],
            "groupOptionId": uid(300 + n),
            "selectedOptionId": uid(200 + n),
        }
    rejected(lambda: build(make_spec(conditions={"genreIds": [uid(200 + n) for n in range(21)]}), rules))
    assert (
        len(build(make_spec(conditions={"genreIds": [uid(200 + n) for n in range(20)]}), rules)["filter_groups"]) == 20
    )


def test_ott_keeps_only_active_providers_and_all_inactive_is_a_user_choice_error():
    assert build(make_spec(ott=[OTT1, OTT_OFF, OTT2]))["ott_provider_ids"] == [OTT1, OTT2]
    rejected(lambda: build(make_spec(ott=[OTT_OFF])), 400, "COMMON_INVALID_INPUT")


def test_excluded_ids_are_deduplicated_and_limited():
    assert build(make_spec(excluded=[EXCLUDED, uid(7), EXCLUDED]))["excluded_content_ids"] == [EXCLUDED, uid(7)]
    rejected(lambda: build(make_spec(excluded=[uid(1000 + n) for n in range(1001)])))
    assert len(build(make_spec(excluded=[uid(1000 + n) for n in range(1000)]))["excluded_content_ids"]) == 1000


def test_preference_without_selection_is_empty_and_off():
    assert build(make_spec())["preference"] == {
        "genre_ids": [], "release_date_ranges": [], "genre_enabled": False, "era_enabled": False,
    }  # fmt: skip


def test_registered_era_goes_to_preference_only_and_same_ranges_are_merged():
    body = build(make_spec(eras=[ERA_A, ERA_B]))
    assert body["preference"]["release_date_ranges"] == [{"from": "2010-01-01", "to": "2019-12-31"}]
    assert body["preference"]["era_enabled"] is True
    assert "release_date_ranges" not in body and "release_year_min" not in body["filters"]


def test_no_preference_era_alone_sends_no_ranges_and_turns_the_era_score_off():
    preference = build(make_spec(eras=[ERA_ANY]))["preference"]
    assert preference["release_date_ranges"] == [] and preference["era_enabled"] is False
    assert build(make_spec(genres=[GENRE_DRAMA], eras=[ERA_ANY]))["preference"]["genre_enabled"] is True  # 장르는 유지


def test_a_specific_era_together_with_no_preference_reflects_only_the_specific_era():
    for eras in ([ERA_A, ERA_ANY], [ERA_ANY, ERA_A]):
        preference = build(make_spec(eras=eras))["preference"]
        assert preference["release_date_ranges"] == [{"from": "2010-01-01", "to": "2019-12-31"}]
        assert preference["era_enabled"] is True


def test_no_preference_does_not_hide_a_missing_or_broken_other_era():
    rejected(lambda: build(make_spec(eras=[ERA_ANY, ERA_UNKNOWN])))  # 등록되지 않은 다른 시대는 계속 503
    rules = copy.deepcopy(RULES)
    rules["eras"][ERA_A] = {"from": "2010-01-01"}
    rejected(lambda: build(make_spec(eras=[ERA_ANY, ERA_A]), rules))


@pytest.mark.parametrize(
    "entry",
    [
        {"noPreference": 1},  # 파이썬에서 1 == True라서 동등 비교만 하면 받아 버린다
        {"noPreference": False},
        {"noPreference": "true"},
        {"noPreference": None},
        {"noPreference": True, "from": "2010-01-01", "to": "2019-12-31"},  # 두 형식 혼합
        {"noPreference": True, "extra": 1},
        {"nopreference": True},
        {},
        None,
        "noPreference",
        {"from": "2010-01-01"},
        {"from": "2010-01-01", "to": "2019-12-31", "extra": 1},
        {"from": "2010-1-1", "to": "2019-12-31"},
        {"from": "20100101", "to": "20191231"},
        {"from": "2019-02-30", "to": "2019-12-31"},  # 없는 날짜
        {"from": "2020-01-01", "to": "2019-12-31"},  # from > to
        {"from": 2010, "to": 2019},
    ],
)
def test_invalid_era_entries_are_rejected_at_load_and_at_build(tmp_path, entry):
    rules = copy.deepcopy(RULES)
    rules["eras"][ERA_A] = entry
    path = tmp_path / "map.json"
    path.write_text(json.dumps(rules))
    settings = Settings(_env_file=None, mapping_file=str(path))
    rejected(lambda: load_rules(settings))  # 시작할 때 설정 오류로 드러난다
    rejected(lambda: build(make_spec(eras=[ERA_A]), rules))  # 요청 때도 조용히 넘기지 않는다


def test_valid_era_entries_load_and_an_empty_era_table_is_allowed(tmp_path):
    rules = copy.deepcopy(RULES)
    path = tmp_path / "map.json"
    path.write_text(json.dumps(rules))
    assert load_rules(Settings(_env_file=None, mapping_file=str(path)))["eras"][ERA_ANY] == {"noPreference": True}
    rules["eras"] = {}
    path.write_text(json.dumps(rules))
    assert load_rules(Settings(_env_file=None, mapping_file=str(path)))["eras"] == {}


def test_unregistered_era_is_a_configuration_failure_not_an_empty_preference():
    rejected(lambda: build(make_spec(eras=[ERA_UNKNOWN])))


def test_preference_genres_use_only_the_option_genres_not_the_group_required_genres():
    body = build(make_spec(genres=[GENRE_SF, GENRE_DRAMA]))
    assert body["preference"]["genre_ids"] == [12, 18, 28]  # SF의 필수 분류 장르 878은 취향에 넣지 않는다
    confirmed = build(make_spec(conditions={"genreIds": [GENRE_SF]}))
    assert confirmed["filter_groups"][0]["must_genre_ids"] == [878]  # 필수 조건에서는 그대로 쓴다


def test_explicit_mention_turns_the_preference_off_without_dropping_the_selection():
    base = dict(filters={"genresAny": [27]}, conditions={"genreIds": []}, genres=[GENRE_DRAMA], eras=[ERA_A])
    inherited = build(make_spec(**base))  # 같은 최종 조건이지만 이번 질문이 명시하지 않았다
    explicit = build(make_spec(**base, genre_explicit=True, era_explicit=True))
    assert inherited["filters"] == explicit["filters"]
    assert (inherited["preference"]["genre_enabled"], inherited["preference"]["era_enabled"]) == (True, True)
    assert (explicit["preference"]["genre_enabled"], explicit["preference"]["era_enabled"]) == (False, False)
    assert explicit["preference"]["genre_ids"] == [18]  # 선택 자체는 그대로 보낸다


def test_oversized_spec_is_rejected_before_any_call():
    people = [("가" * 99) + chr(0xAC00 + n) for n in range(100)]
    spec = make_spec(filters={"people": people}, excluded=[uid(1000 + n) for n in range(1000)])
    rejected(lambda: build(spec))  # 정의서 3.3절 예: 제외 1,000개와 한글 100자 이름 100개는 약 70KB


# ------------------------------------------------------------------ 응답 검증

DEFAULT_FILTERS = {"media": "movie", "genresAny": [18, 10749], "genresNone": [27], "runtimeMax": 120, "ratingMax": "15"}


def default_body(**extra) -> dict:
    return build(
        make_spec(
            filters=DEFAULT_FILTERS, conditions={"maxRuntimeMinutes": 120}, excluded=[EXCLUDED], ott=[OTT1],
            eras=[ERA_A], **extra,
        )
    )  # fmt: skip


def evidence_for(body: dict, row: dict) -> dict:
    f, ev = body["filters"], {}
    for key in f:
        if key == "media":
            ev[key] = row["tv_kind"] if f[key] in ("series", "variety") else row["media_type"]
        elif key in ("genres_any", "genres_all"):
            ev[key] = [f[key][0]]
        elif key in ("genres_none", "countries_none", "languages_none"):
            ev[key] = []  # 빼는 조건을 통과한 작품은 일치한 값이 없다
        elif key.startswith("runtime"):
            ev[key] = row["runtime_minutes"]
        elif key.startswith("seasons"):
            ev[key] = row["seasons"]
        elif key.startswith("episodes"):
            ev[key] = row["episodes"]
        elif key.startswith("release_year"):
            ev[key] = row["year"]
        elif key in ("rating_max", "kids_safe"):
            ev[key] = row["rating"]
        else:
            ev[key] = [f[key][0]]
    if body["ott_provider_ids"]:
        ev["ott_provider_ids"] = [body["ott_provider_ids"][0]]
    if body["excluded_content_ids"]:
        ev["excluded_content_ids"] = False
    if body["filter_groups"]:
        ev["filter_groups"] = [body["filter_groups"][0]["group_option_id"]]
    return ev


def make_row(body: dict, n: int, slot: str, preference: float = 0.3, **changes) -> dict:
    """합성 후보 한 건. n이 클수록 점수가 낮다. 점수는 부분 점수의 합으로 만든다."""
    semantic = round(1.0 - 0.1 * (n % 10), 2)
    popularity = None if slot == "famous" else 0.4
    score = semantic + 0.2 * preference if slot == "famous" else 0.85 * semantic + 0.15 * popularity + 0.2 * preference
    row = {
        "content_id": uid(n, 4), "content_key": f"movie:{100 + n}", "slot": slot, "media_type": "movie",
        "tv_kind": None, "title": f"합성 작품 {n}", "year": 2016, "genres": ["Drama", "Romance"],
        "overview": "합성 줄거리", "tags": ["잔잔한"], "situations": ["비 오는 날"], "runtime_minutes": 108,
        "seasons": None, "episodes": None, "rating": "12", "otts": ["합성 OTT"], "cast": ["가", "나", "다", "라"],
        "crew": "합성 감독", "collection_id": None, "original_language": "ko", "vote_count": 1000 - n,
        "score": score, "score_parts": {"semantic": semantic, "popularity": popularity, "preference": preference},
        "filter_evidence": {}, "document_id": str(700 + n), "document_version": 1, "embedding_id": str(900 + n),
        "embedding_version": 1,
    }  # fmt: skip
    row.update(changes)
    if "filter_evidence" not in changes:
        row["filter_evidence"] = evidence_for(body, row)
    return row


def make_result(body: dict, relevance: int = 2, famous: int = 2, preference: float = 0.3, **row_changes) -> dict:
    applied = set(body["filters"]) | {
        k for k in ("filter_groups", "ott_provider_ids", "excluded_content_ids", "release_date_ranges") if body.get(k)
    }
    return {
        "contract_version": "rag-search-v2",
        "status": "OK",
        "relevance": [make_row(body, n, "relevance", preference, **row_changes) for n in range(1, relevance + 1)],
        "famous": [make_row(body, 20 + n, "famous", preference, **row_changes) for n in range(1, famous + 1)],
        "metadata": {
            "result_count": {"relevance": relevance, "famous": famous},
            "semantic_pool_size": max(relevance, 3),
            "mapping_version": body["mapping_version"],
            "policy_version": "rag-rerank-v2",
            "embedding_profile": dict(PROFILE),  # 시험이 고쳐도 전역 PROFILE이 바뀌지 않게 복사한다
            "capabilities": {"filters": sorted(SNAKE | {"filter_groups", "ott_provider_ids", "excluded_content_ids",
                                                         "release_date_ranges"}), "applied_filters": sorted(applied)},
        },
    }  # fmt: skip


def test_valid_response_becomes_candidates_and_preserves_internal_fields():
    body = default_body()
    result = parse_result(make_result(body), body)
    assert [c.content_id for c in result.relevance] == [uid(1, 4), uid(2, 4)]
    assert [c.slot for c in result.famous] == ["famous", "famous"]
    first = result.relevance[0]
    assert first.cast == ["가", "나", "다"] and first.genres == ["Drama", "Romance"]  # 앞 3명만, 영어 장르명 그대로
    assert result.mapping_version == "synthetic-map" and result.policy_version == "rag-rerank-v2"
    record = result.search_record
    assert record["applied_filters"] == sorted(search_v2.expected_applied(body))
    assert {key for key in record["candidates"][0]} == {"content_id", "slot", *search_v2.PRESERVED}
    assert record["candidates"][0]["score_parts"]["semantic"] == 0.9
    assert not hasattr(first, "score_parts") and not hasattr(first, "document_id")  # 후보 모델에는 넣지 않는다
    assert set(result.execution) == set()  # 공급자가 단계 계측을 채운다. 보존용 값은 execution에 넣지 않는다


def test_zero_results_are_an_empty_set_not_an_error_and_are_still_checked():
    body = default_body()
    raw = make_result(body, 0, 0)
    assert parse_result(raw, body).all() == []
    raw["metadata"]["capabilities"]["applied_filters"].remove("media")
    rejected(lambda: parse_result(raw, body))  # 0건이어도 적용 조건 대조는 한다


def test_preserved_fields_do_not_reach_the_http_response():
    body = default_body()
    result = parse_result(make_result(body), body)
    state = {"intent": "recommend", "filters": {}}  # assemble()은 0건 안내를 정할 때 filters를 읽는다
    response = assemble(
        Settings(_env_file=None), state,
        SimpleNamespace(ignored=[], metrics={"attempts": 1}, prompt_version="interp-v3.2.1"), result, [], None,
        {"search": {"attempts": 1}}, {"generate": None, "backfill": None},
    )  # fmt: skip
    text = json.dumps(response, ensure_ascii=False)
    for name in ("document_id", "embedding_id", "score_parts", "search_record"):
        assert name not in text


MUTATIONS = {
    "contract_version": lambda r: r.update(contract_version="rag-search-v1"),
    "status": lambda r: r.update(status="PARTIAL"),
    "missing_top_key": lambda r: r.pop("famous"),
    "mapping_version": lambda r: r["metadata"].update(mapping_version="other"),
    "policy_version": lambda r: r["metadata"].update(policy_version="rag-rerank-v1"),
    "embedding_profile": lambda r: r["metadata"].update(embedding_profile={**PROFILE, "dimension": 768}),
    "result_count": lambda r: r["metadata"]["result_count"].update(relevance=5),
    "pool_smaller_than_results": lambda r: r["metadata"].update(semantic_pool_size=1),
    "pool_above_100": lambda r: r["metadata"].update(semantic_pool_size=101),
    "applied_missing": lambda r: r["metadata"]["capabilities"]["applied_filters"].remove("media"),
    "applied_extra": lambda r: r["metadata"]["capabilities"]["applied_filters"].append("people"),
    "applied_not_supported": lambda r: r["metadata"]["capabilities"].update(filters=["media"]),
    "row_extra_key": lambda r: r["relevance"][0].update(extra=1),
    "row_missing_key": lambda r: r["relevance"][0].pop("crew"),
    "slot_mismatch": lambda r: r["relevance"][0].update(slot="famous"),
    "score_sum": lambda r: r["relevance"][0].update(score=r["relevance"][0]["score"] + 1e-6),
    "score_bool": lambda r: r["relevance"][0].update(score=True),
    "score_nan": lambda r: r["relevance"][0].update(score=float("nan")),
    "semantic_out_of_range": lambda r: r["relevance"][0]["score_parts"].update(semantic=1.5),
    "relevance_popularity_null": lambda r: r["relevance"][0]["score_parts"].update(popularity=None),
    "famous_popularity_set": lambda r: r["famous"][0]["score_parts"].update(popularity=0.4),
    "evidence_key_missing": lambda r: r["relevance"][0]["filter_evidence"].pop("rating_max"),
    "evidence_key_extra": lambda r: r["relevance"][0]["filter_evidence"].update(people=["가"]),
    "evidence_excluded_true": lambda r: r["relevance"][0]["filter_evidence"].update(excluded_content_ids=True),
    "genres_none_not_empty": lambda r: r["relevance"][0]["filter_evidence"].update(genres_none=[27]),
    "genres_any_empty": lambda r: r["relevance"][0]["filter_evidence"].update(genres_any=[]),
    "genres_any_outside_request": lambda r: r["relevance"][0]["filter_evidence"].update(genres_any=[99]),
    "rating_above_max": lambda r: r["relevance"][0].update(
        rating="19", filter_evidence={**r["relevance"][0]["filter_evidence"], "rating_max": "19"}
    ),
    "runtime_above_max": lambda r: r["relevance"][0].update(
        runtime_minutes=130, filter_evidence={**r["relevance"][0]["filter_evidence"], "runtime_max": 130}
    ),
    "runtime_evidence_differs": lambda r: r["relevance"][0]["filter_evidence"].update(runtime_max=100),
    "ott_not_requested": lambda r: r["relevance"][0]["filter_evidence"].update(ott_provider_ids=[OTT2]),
    "ott_empty": lambda r: r["relevance"][0]["filter_evidence"].update(ott_provider_ids=[]),
    "media_evidence_differs": lambda r: r["relevance"][0]["filter_evidence"].update(media="tv"),
    "movie_with_tv_kind": lambda r: r["relevance"][0].update(tv_kind="series"),
    "duplicate_across_slots": lambda r: r["famous"][0].update(content_id=r["relevance"][0]["content_id"]),
    "duplicate_document_id": lambda r: r["famous"][0].update(document_id=r["relevance"][0]["document_id"]),
    "duplicate_embedding_id": lambda r: r["famous"][0].update(embedding_id=r["relevance"][0]["embedding_id"]),
    "document_id_zero_padded": lambda r: r["relevance"][0].update(document_id="0700"),
    "document_version_zero": lambda r: r["relevance"][0].update(document_version=0),
    "same_collection_in_slot": lambda r: [row.update(collection_id=5) for row in r["relevance"]],
    "wrong_order": lambda r: r["relevance"].reverse(),
    "too_many_relevance": lambda r: r["relevance"].extend(copy.deepcopy(r["relevance"]) * 6),
    "content_key_media_mismatch": lambda r: r["relevance"][0].update(content_key="tv:101"),
    "control_character": lambda r: r["relevance"][0].update(title="제목\n줄바꿈"),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_response_that_disagrees_with_contract_or_request_is_rejected_as_a_whole(name, caplog):
    body = default_body()
    raw = make_result(body, 2, 2)
    MUTATIONS[name](raw)
    with caplog.at_level(logging.ERROR):
        rejected(lambda: parse_result(raw, body))
    assert "Search v2 contract violation" in caplog.text
    assert "합성 작품" not in caplog.text  # 후보 값은 로그에 남기지 않는다


def test_excluded_work_returned_with_a_false_claim_is_rejected():
    body = default_body()
    raw = make_result(body, 2, 2)
    raw["famous"][0]["content_id"] = EXCLUDED  # 제외한 UUID를 돌려주면서 근거에는 제외 아님(false)이라고 적었다
    assert raw["famous"][0]["filter_evidence"]["excluded_content_ids"] is False
    rejected(lambda: parse_result(raw, body))


def test_media_requires_request_candidate_and_evidence_to_agree():
    body = build(make_spec(filters={"media": "tv"}, excluded=[EXCLUDED]))
    raw = make_result(body, 1, 1)  # 요청은 tv인데 영화 후보와 영화 근거가 함께 온다
    assert raw["relevance"][0]["media_type"] == "movie" and raw["relevance"][0]["filter_evidence"]["media"] == "movie"
    rejected(lambda: parse_result(raw, body))


@pytest.mark.parametrize("media", ["tv", "series", "variety"])
def test_tv_media_passes_when_candidate_kind_and_evidence_agree(media):
    body = build(make_spec(filters={"media": media}))
    kind = None if media == "tv" else media
    tv = dict(
        media_type="tv", tv_kind=kind or "series", content_key="tv:7", runtime_minutes=None, seasons=2, episodes=16
    )
    raw = make_result(body, 0, 0)
    row = make_row(body, 1, "relevance", 0.0, **tv)
    raw["relevance"], raw["metadata"]["result_count"]["relevance"] = [row], 1
    assert row["filter_evidence"]["media"] == (kind or "tv")
    assert parse_result(raw, body).relevance[0].tv_kind == (kind or "series")
    if media == "series":  # variety 후보를 series 요청에 섞으면 거절한다
        row["tv_kind"] = "variety"
        rejected(lambda: parse_result(raw, body))


def test_tv_candidate_needs_a_kind_and_movie_collection_only():
    body = build(make_spec(filters={"media": "tv"}))
    row = make_row(body, 1, "relevance", 0.0, media_type="tv", tv_kind=None, content_key="tv:7", runtime_minutes=None)
    raw = make_result(body, 0, 0)
    raw["relevance"], raw["metadata"]["result_count"]["relevance"] = [row], 1
    rejected(lambda: parse_result(raw, body))
    row.update(tv_kind="series", collection_id=3)  # TV는 collection을 갖지 않는다
    rejected(lambda: parse_result(raw, body))


@pytest.mark.parametrize(
    "genre,era,allowed,denied",
    [
        (True, False, [0.0, 0.7], [0.3, 1.0]),
        (False, True, [0.0, 0.3], [0.7, 1.0]),
        (True, True, [0.0, 0.3, 0.7, 1.0], [0.15, 0.5]),
        (False, False, [0.0], [0.3, 0.7]),
    ],
)
def test_preference_values_follow_the_enabled_items(genre, era, allowed, denied):
    selection = dict(genres=[GENRE_DRAMA] if genre else [], eras=[ERA_A] if era else [])
    body = build(
        make_spec(
            filters=DEFAULT_FILTERS, conditions={"maxRuntimeMinutes": 120}, excluded=[EXCLUDED], ott=[OTT1], **selection
        )
    )
    for value in allowed:
        assert parse_result(make_result(body, 2, 2, value), body)
    for value in denied:
        raw = make_result(body, 2, 2, value)
        rejected(lambda raw=raw: parse_result(raw, body))


def test_a_sum_that_only_matches_the_formula_is_still_rejected():
    body = default_body()  # 시대만 켬: 취향은 0 또는 0.3이다. 0.15에 맞춘 점수는 식에는 맞지만 허용값이 아니다
    raw = make_result(body, 2, 2, preference=0.15)
    assert math_close(raw["relevance"][0]["score"], 0.85 * 0.9 + 0.15 * 0.4 + 0.2 * 0.15)
    rejected(lambda: parse_result(raw, body))


def math_close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-12


def test_score_tolerance_is_fixed_at_one_nano():
    body = default_body()
    raw = make_result(body, 1, 1)
    raw["relevance"][0]["score"] += 1e-10
    assert parse_result(raw, body)
    raw["relevance"][0]["score"] += 1e-8
    rejected(lambda: parse_result(raw, body))


def test_ties_are_ordered_by_vote_count_then_content_id():
    body = default_body()
    raw = make_result(body, 2, 0)
    a, b = raw["relevance"]
    for key in ("score", "score_parts"):
        b[key] = copy.deepcopy(a[key])
    a["vote_count"], b["vote_count"] = 500, 400
    assert parse_result(raw, body)
    a["vote_count"], b["vote_count"] = 400, 500
    rejected(lambda: parse_result(raw, body))
    a["vote_count"] = b["vote_count"] = 500
    assert a["content_id"] < b["content_id"]
    assert parse_result(raw, body)
    raw["relevance"].reverse()
    rejected(lambda: parse_result(raw, body))


def test_two_slots_are_not_compared_with_each_other():
    body = default_body()
    raw = make_result(body, 1, 1)
    raw["famous"][0]["score"] = 5.0  # 유명작 점수가 관련도보다 커도 정상이다(식이 다르다)
    raw["famous"][0]["score_parts"]["semantic"] = 4.8  # 정규화 값은 0~1이어야 하므로 이 조합은 거절된다
    rejected(lambda: parse_result(raw, body))
    raw = make_result(body, 1, 1)
    raw["famous"][0]["score"] = 1.06
    raw["famous"][0]["score_parts"]["semantic"] = 1.0
    assert parse_result(raw, body).famous[0].score == 1.06


def test_each_filter_evidence_kind_is_checked_against_its_condition():
    conditions = {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 120}
    body = build(make_spec(filters=ALL_FILTERS, conditions=conditions, ott=[OTT1]))
    ok = dict(rating="ALL", year=2010, seasons=2, episodes=10, runtime_minutes=100, original_language="ko")
    raw = make_result(body, 1, 0, 0.0, **ok)
    ev = raw["relevance"][0]["filter_evidence"]
    ev.update(genres_all=[878], countries=["KR"], languages=["ko"], people=["윤가람"], kids_safe="ALL")
    ev.update(seasons_min=2, seasons_max=2, episodes_min=10, episodes_max=10, runtime_min=100, runtime_max=100)
    raw["relevance"][0]["media_type"] = "movie"
    assert parse_result(raw, body)
    bad = {
        "genres_all": [18], "countries": ["JP"], "languages": ["en"], "people": ["다른 사람"], "kids_safe": "12",
        "release_year_min": 1999, "release_year_max": 2021, "seasons_min": 0, "episodes_max": 21,
    }  # fmt: skip
    for key, value in bad.items():
        broken = copy.deepcopy(raw)
        broken["relevance"][0]["filter_evidence"][key] = value
        rejected(lambda broken=broken: parse_result(broken, body))


def test_filter_groups_evidence_must_name_a_requested_group():
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}))
    raw = make_result(body, 1, 1, 0.0)
    assert raw["relevance"][0]["filter_evidence"]["filter_groups"] == [uid(101)]
    assert parse_result(raw, body)
    raw["relevance"][0]["filter_evidence"]["filter_groups"] = [uid(102)]
    rejected(lambda: parse_result(raw, body))


# ------------------------------------------------------------------ 공용 예시 대조 (docs 저장소가 옆에 있을 때만)

EXAMPLES = Path(__file__).resolve().parents[2] / "ureka-docs/db/erd-v1.1/검색함수_계약/v2"


@pytest.mark.skipif(not EXAMPLES.exists(), reason="ureka-docs 공용 예시가 없다")
def test_shared_examples_pass_the_adapter_checks():
    request = json.loads((EXAMPLES / "request.example.json").read_text())["p_spec"]
    for name in ("result.example.json", "result_zero.example.json"):
        raw = json.loads((EXAMPLES / name).read_text())
        # 공용 예시의 요청은 relevance_limit=1이다. 어댑터는 10과 5를 보내므로 한도 검사는 예시의 값으로 본다
        result = parse_result(raw, {**request, "relevance_limit": 10})
        assert len(result.relevance) == raw["metadata"]["result_count"]["relevance"]
        assert len(result.famous) == raw["metadata"]["result_count"]["famous"]
    result = parse_result(json.loads((EXAMPLES / "result.example.json").read_text()), request)
    assert result.relevance[0].content_key == "movie:101" and result.famous[0].content_key == "movie:102"


# ------------------------------------------------------------------ 공급자와 호출


def source_fixture(tmp_path, monkeypatch, db_result=None, db_error=None, embed_status=200, rules=None):
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(rules or RULES))
    settings = Settings(_env_file=None, gemini_api_key="synthetic", mapping_file=str(mapping), pg_dsn="postgresql://x")
    app = FastAPI()
    calls = {"embed": 0, "db": []}

    def respond(request: httpx.Request) -> httpx.Response:
        calls["embed"] += 1
        return httpx.Response(embed_status, json={"embedding": {"values": [1] + [0] * 1023}})

    app.state.embedding_transport = httpx.MockTransport(respond)

    async def fake_search(settings, vector, body, deadline):
        calls["db"].append((vector, body))
        if db_error:
            raise db_error
        return db_result(body) if callable(db_result) else db_result

    monkeypatch.setattr(search_v2, "search_v2", fake_search)
    return SearchV2Source(app, settings), calls


def fetch(source: SearchV2Source, spec: SearchSpec) -> CandidateSet:
    return asyncio.run(source.fetch(spec, datetime.now(UTC) + timedelta(seconds=10)))


def spec_for_fetch(**extra) -> SearchSpec:
    return make_spec(
        filters=DEFAULT_FILTERS, conditions={"maxRuntimeMinutes": 120}, excluded=[EXCLUDED], ott=[OTT1], eras=[ERA_A],
        trace="req-1", **extra,
    )  # fmt: skip


def test_source_embeds_then_searches_with_the_same_exclusion_list(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body, 2, 1))
    result = fetch(source, spec_for_fetch())
    assert calls["embed"] == 1 and len(calls["db"]) == 1
    vector, body = calls["db"][0]
    assert len(vector) == 1024 and body["excluded_content_ids"] == [EXCLUDED]  # 같은 최종 제외 목록이 검색까지 간다
    assert body["policy_version"] == "rag-rerank-v2" and (body["relevance_limit"], body["famous_limit"]) == (10, 5)
    assert [len(result.relevance), len(result.famous)] == [2, 1]
    assert set(result.execution) == {"embedding", "search"}
    assert result.execution["embedding"]["attempts"] == 1 and result.execution["search"]["attempts"] == 1
    assert set(result.execution["search"]) == {
        "attempts",
        "latencyMs",
        "inputTokens",
        "outputTokens",
        "estimatedCostUsd",
    }


def must_rules(order):
    rules = copy.deepcopy(RULES)
    rules["genres"][GENRE_SF]["mustGenreIds"] = order
    return rules


def snapshot_db(snapshot):
    """DB 함수처럼 필수 장르를 매핑 스냅샷과 순서까지 비교하는 가짜. 다르면 MAPPING_VERSION_MISMATCH."""

    def result(body):
        if body["filter_groups"][0]["must_genre_ids"] != snapshot:
            raise SearchError(503, "MAPPING_VERSION_MISMATCH")
        return make_result(body, 2, 1, 0.0)

    return result


def test_required_genres_in_the_snapshot_order_search_and_the_group_evidence_is_accepted(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, snapshot_db([878, 12]), rules=must_rules([878, 12]))
    result = fetch(source, make_spec(conditions={"genreIds": [GENRE_SF]}))
    group = calls["db"][0][1]["filter_groups"][0]
    assert group["must_genre_ids"] == [878, 12]  # 파일 순서 그대로(정렬하지 않는다)
    assert [len(result.relevance), len(result.famous)] == [2, 1]  # 응답의 그룹 근거까지 확인을 통과한다


def test_required_genres_in_a_different_order_end_as_a_mapping_mismatch_not_a_silent_search(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, snapshot_db([878, 12]), rules=must_rules([12, 878]))
    error = rejected(
        lambda: fetch(source, make_spec(conditions={"genreIds": [GENRE_SF]})), code="MAPPING_VERSION_MISMATCH"
    )
    assert error.transient is False and len(calls["db"]) == 1  # 순서를 고쳐 다시 보내지 않는다


def test_a_candidate_without_the_required_group_evidence_rejects_the_whole_response(tmp_path, monkeypatch):
    def result(body):
        raw = make_result(body, 2, 1, 0.0)
        raw["relevance"][0]["filter_evidence"]["filter_groups"] = []  # 필수 장르를 다 갖췄다는 근거가 없는 후보
        return raw

    source, _ = source_fixture(tmp_path, monkeypatch, result, rules=must_rules([878, 12]))
    rejected(lambda: fetch(source, make_spec(conditions={"genreIds": [GENRE_SF]})))


def test_source_returns_zero_results_as_an_empty_set(tmp_path, monkeypatch):
    source, _ = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body, 0, 0))
    assert fetch(source, spec_for_fetch()).all() == []


@pytest.mark.parametrize(
    "spec",
    [
        make_spec(filters={"referenceTitles": ["기생충"]}),
        make_spec(filters={"excludeTitles": ["기생충"]}),
        make_spec(filters={"scopeNote": "episode"}),
        make_spec(filters={"media": "tv", "runtimeMax": 0}, conditions={"maxRuntimeMinutes": 0}),
        make_spec(filters={"media": "series"}, conditions={"minRuntimeMinutes": 30}),
        make_spec(eras=[ERA_UNKNOWN]),
        make_spec(conditions={"genreIds": [uid(555)]}),
        make_spec(filters={"people": ["가" * 101]}),
    ],
)
def test_input_the_function_cannot_take_never_reaches_embedding_or_database(tmp_path, monkeypatch, spec):
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body))
    rejected(lambda: fetch(source, spec))
    assert calls["embed"] == 0 and calls["db"] == []


def test_all_inactive_ott_is_a_400_before_any_call(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body))
    rejected(lambda: fetch(source, make_spec(ott=[OTT_OFF])), 400, "COMMON_INVALID_INPUT")
    assert calls["embed"] == 0 and calls["db"] == []


@pytest.mark.parametrize(
    "error",
    [
        SearchError(504, "AI_TIMEOUT"),
        SearchError(503, "MAPPING_VERSION_MISMATCH"),
        SearchError(400, "UNKNOWN_OR_INACTIVE_OPTION"),
    ],
)
def test_database_errors_pass_through_without_becoming_zero_results(tmp_path, monkeypatch, error):
    source, _ = source_fixture(tmp_path, monkeypatch, db_error=error)
    rejected(lambda: fetch(source, spec_for_fetch()), error.status, error.code)


def test_invalid_response_from_the_database_is_a_503(tmp_path, monkeypatch):
    source, _ = source_fixture(tmp_path, monkeypatch, db_result={"contract_version": "rag-search-v2"})
    rejected(lambda: fetch(source, spec_for_fetch()))


def test_embedding_failure_stops_before_the_database(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body), embed_status=400)
    rejected(lambda: fetch(source, spec_for_fetch()), 502, "AI_UPSTREAM_ERROR")
    assert calls["db"] == []


def test_expired_deadline_is_a_504_before_embedding(tmp_path, monkeypatch):
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body))
    with pytest.raises(SearchError) as error:
        asyncio.run(source.fetch(spec_for_fetch(), datetime.now(UTC) - timedelta(seconds=1)))
    assert error.value.status == 504 and calls["db"] == []


# ------------------------------------------------------------------ DB 호출과 오류 분류 (연결은 가짜)


class FakeCursor:
    def __init__(self, row):
        self.row = row

    async def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, row):
        self.row, self.calls = row, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, query, params=None):
        self.calls.append((query if isinstance(query, str) else query.as_string(), params))
        return FakeCursor(self.row)


def patch_connection(monkeypatch, row):
    conn = FakeConnection(row)

    async def connect(*args, **kwargs):
        return conn

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", connect)
    return conn


@pytest.mark.parametrize(
    "call,function", [(database.search_v2, "search_contents_v2"), (database.search, "search_contents_v1")]
)
def test_each_version_calls_its_own_function_with_a_statement_timeout(monkeypatch, call, function):
    conn = patch_connection(monkeypatch, ({"status": "OK"},))
    settings = Settings(_env_file=None, pg_dsn="postgresql://x")
    value = asyncio.run(call(settings, [1.0] + [0.0] * 1023, {"a": 1}, datetime.now(UTC) + timedelta(seconds=5)))
    assert value == {"status": "OK"}
    assert conn.calls[0][0].startswith("SELECT set_config('statement_timeout'")
    assert 0 < int(conn.calls[0][1][0]) <= 5000  # 남은 시간으로 정한다(CN 요청: 기존 제한 유지)
    assert f'rag."{function}"(' in conn.calls[1][0]
    assert json.loads(conn.calls[1][1][1]) == {"a": 1}


def fake_error(code: str, state: str = "22023"):
    return SimpleNamespace(sqlstate=state, diag=SimpleNamespace(message_detail=json.dumps({"domain_code": code})))


@pytest.mark.parametrize("code", ["INVALID_SEARCH_INPUT", "UNSUPPORTED_FILTER"])
def test_v2_contract_violation_codes_are_503_and_v1_keeps_its_400(code, caplog):
    with caplog.at_level(logging.ERROR):
        error = database.database_error(fake_error(code), 2)
    assert (error.status, error.code) == (503, "COMMON_SERVICE_UNAVAILABLE")
    assert code in caplog.text and "postgres://" not in caplog.text
    v1 = database.database_error(fake_error(code))
    assert (v1.status, v1.code) == (
        (400, code) if code == "INVALID_SEARCH_INPUT" else (503, "COMMON_SERVICE_UNAVAILABLE")
    )


@pytest.mark.parametrize(
    "code,status",
    [
        ("UNKNOWN_OR_INACTIVE_OPTION", 400),
        ("NO_ACTIVE_SELECTED_PROVIDER", 400),
        ("MAPPING_VERSION_MISMATCH", 503),
        ("POLICY_VERSION_UNAVAILABLE", 503),
        ("EMBEDDING_PROFILE_MISMATCH", 503),
        ("CONTENT_MAPPING_INCONSISTENT", 503),
        ("SOMETHING_NEW", 503),
    ],
)
def test_v2_keeps_user_choice_400_and_configuration_503(code, status):
    error = database.database_error(fake_error(code), 2)
    assert error.status == status
    assert error.code == (code if code != "SOMETHING_NEW" else "COMMON_SERVICE_UNAVAILABLE")


def test_other_sqlstates_stay_503_in_v2():
    error = database.database_error(fake_error("INVALID_SEARCH_INPUT", "42501"), 2)
    assert (error.status, error.code) == (503, "COMMON_SERVICE_UNAVAILABLE")


# ------------------------------------------------------------------ Codex 구현 리뷰 1회차 반영 (F-RSV013~017)

INVALID_INPUTS = {
    "media 값": {"media": "television"},
    "media null": {"media": None},
    "국가 소문자": {"countries": ["kr"]},
    "언어 대문자": {"languages": ["KO"]},
    "등급 값": {"ratingMax": "PG"},
    "연도 0": {"releaseYearMin": 0},
    "연도 빈 목록": {"releaseYearMin": []},
    "런타임 역전": {"runtimeMin": 90, "runtimeMax": 30},
    "연도 역전": {"releaseYearMin": 2020, "releaseYearMax": 2010},
    "시즌 음수": {"seasonsMin": -1},
    "회차 역전": {"episodesMin": 5, "episodesMax": 2},
    "장르에 객체": {"genresAny": [{"a": 1}]},
    "장르에 문자열": {"genresAll": ["18"]},
    "장르에 불리언": {"genresNone": [True]},
    "이름에 숫자": {"people": [1]},
    "이름 공백 한 칸 아님 빈 문자열": {"people": [""]},
    "kids_safe 문자열": {"kidsSafe": "yes"},
    "정수 필드에 불리언": {"seasonsMax": True},
    "정수 필드에 실수": {"episodesMax": 3.5},
}
CONDITIONS_FOR = {"runtimeMin": 90, "runtimeMax": 30}


def conditions_for(filters: dict) -> dict:
    return {
        key: filters[name]
        for name, key in (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes"))
        if name in filters
    }


@pytest.mark.parametrize("name", INVALID_INPUTS)
def test_values_the_function_would_reject_never_reach_embedding_or_database(tmp_path, monkeypatch, name):
    filters = INVALID_INPUTS[name]
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body))
    rejected(lambda: fetch(source, make_spec(filters=filters, conditions=conditions_for(filters))))
    assert calls["embed"] == 0 and calls["db"] == []


def rules_with(entry_changes: dict | None = None, era: dict | None = None) -> dict:
    rules = copy.deepcopy(RULES)
    rules["genres"][GENRE_DRAMA].update(entry_changes or {})
    if era is not None:
        rules["eras"][ERA_A] = era
    return rules


BAD_MAPPINGS = {
    "날짜 구분자 없음": dict(era={"from": "20100101", "to": "20191231"}),
    "날짜 역전": dict(era={"from": "2019-12-31", "to": "2010-01-01"}),
    "없는 날짜": dict(era={"from": "2010-02-30", "to": "2019-12-31"}),
    "날짜 키 추가": dict(era={"from": "2010-01-01", "to": "2019-12-31", "x": 1}),
    "매체 중복": dict(entry_changes={"mediaTypes": ["movie", "movie", "tv"]}),
    "없는 매체": dict(entry_changes={"mediaTypes": ["anime"]}),
    "빈 매체": dict(entry_changes={"mediaTypes": []}),
    "그룹 UUID 형식": dict(entry_changes={"groupOptionId": "not-a-uuid"}),
    "선택지 UUID 형식": dict(entry_changes={"selectedOptionId": "not-a-uuid"}),
    "개별 장르 비어 있음": dict(entry_changes={"anyGenreIds": []}),
    "장르 ID 0": dict(entry_changes={"anyGenreIds": [0]}),
    "장르 ID 범위 밖": dict(entry_changes={"anyGenreIds": [1_000_000_000]}),
    "필수 장르 객체": dict(entry_changes={"mustGenreIds": [{}]}),
}


@pytest.mark.parametrize("name", BAD_MAPPINGS)
def test_mapping_values_the_function_would_reject_are_stopped_before_any_call(tmp_path, monkeypatch, name):
    rules = rules_with(**BAD_MAPPINGS[name])
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body), rules=rules)
    spec = make_spec(conditions={"genreIds": [GENRE_DRAMA]}, genres=[GENRE_DRAMA], eras=[ERA_A])
    rejected(lambda: fetch(source, spec))
    assert calls["embed"] == 0 and calls["db"] == []


def test_validate_body_checks_the_whole_final_spec_independently_of_how_it_was_built():
    body = default_body()
    search_v2.validate_body(body)  # 정상
    for change in (
        lambda b: b["filters"].update(media="television"),
        lambda b: b["filter_groups"].append({"group_option_id": uid(1)}),
        lambda b: b["preference"].update(genre_enabled=1),
        lambda b: b["preference"]["release_date_ranges"].append({"from": "2010-01-01"}),
        lambda b: b.update(ott_provider_ids=[OTT1, OTT1]),
        lambda b: b.update(excluded_content_ids=["not-a-uuid"]),
        lambda b: b.update(mapping_version="가" * 101),
    ):
        broken = copy.deepcopy(body)
        change(broken)
        rejected(lambda broken=broken: search_v2.validate_body(broken))


def top(raw):
    return raw


STRICT_RESPONSES = {
    "최상위 추가 키": lambda r: r.update(extra=1),
    "metadata 추가 키": lambda r: r["metadata"].update(extra=1),
    "capabilities 추가 키": lambda r: r["metadata"]["capabilities"].update(extra=[]),
    "result_count 추가 키": lambda r: r["metadata"]["result_count"].update(extra=0),
    "capabilities.filters에 숫자": lambda r: r["metadata"]["capabilities"]["filters"].append(1),
    "capabilities.filters에 객체": lambda r: r["metadata"]["capabilities"]["filters"].append({}),
    "applied_filters에 객체": lambda r: r["metadata"]["capabilities"]["applied_filters"].append({}),
    "근거 countries에 객체": lambda r: r["relevance"][0]["filter_evidence"].update(countries=[{}]),
    "근거 genres_any에 객체": lambda r: r["relevance"][0]["filter_evidence"].update(genres_any=[{}]),
    "근거 ott에 객체": lambda r: r["relevance"][0]["filter_evidence"].update(ott_provider_ids=[{}]),
    "cast 네 번째가 객체": lambda r: r["relevance"][0].update(cast=["가", "나", "다", {}]),
    "cast가 목록 아님": lambda r: r["relevance"][0].update(cast="가나다"),
    "cast 네 번째가 빈 문자열": lambda r: r["relevance"][0].update(cast=["가", "나", "다", ""]),
    "genres에 객체": lambda r: r["relevance"][0].update(genres=[{}]),
    "행이 객체 아님": lambda r: r["relevance"].__setitem__(0, "행"),
    "metadata가 객체 아님": lambda r: r.update(metadata=[]),
}


@pytest.mark.parametrize("name", STRICT_RESPONSES)
def test_malformed_response_is_a_503_not_an_unhandled_exception(name):
    body = build(
        make_spec(filters={**DEFAULT_FILTERS, "countries": ["KR"]}, conditions={"maxRuntimeMinutes": 120}, ott=[OTT1])
    )
    raw = make_result(body, 2, 2, 0.0)
    STRICT_RESPONSES[name](raw)
    rejected(lambda: parse_result(raw, body))


def test_four_cast_members_are_kept_validated_and_trimmed_to_three():
    body = default_body()
    result = parse_result(make_result(body, 1, 0), body)
    assert result.relevance[0].cast == ["가", "나", "다"]


def year_body(**filters):
    return build(make_spec(filters={"media": "movie", **filters}))


def test_year_evidence_must_equal_the_candidate_year_and_each_boundary():
    body = year_body(releaseYearMin=2010, releaseYearMax=2020)
    raw = make_result(body, 1, 0, 0.0, year=2016)
    assert raw["relevance"][0]["filter_evidence"]["release_year_min"] == 2016 and parse_result(raw, body)
    for key, value in (("release_year_min", 2025), ("release_year_max", 2000)):  # 한 후보에 서로 다른 연도를 댄다
        broken = copy.deepcopy(raw)
        broken["relevance"][0]["filter_evidence"][key] = value
        rejected(lambda broken=broken: parse_result(broken, body))
    stale = make_result(
        body,
        1,
        0,
        0.0,
        year=1980,
        filter_evidence={"media": "movie", "release_year_min": 2016, "release_year_max": 2016},
    )
    rejected(lambda: parse_result(stale, body))  # 후보 연도 1980, 근거 2016


def test_language_evidence_must_be_the_candidates_own_language():
    body = year_body(languages=["ko"])
    raw = make_result(body, 1, 0, 0.0, original_language="ko")
    assert raw["relevance"][0]["filter_evidence"]["languages"] == ["ko"] and parse_result(raw, body)
    other = make_result(
        body, 1, 0, 0.0, original_language="en", filter_evidence={"media": "movie", "languages": ["ko"]}
    )
    rejected(lambda: parse_result(other, body))
    unknown = make_result(
        body, 1, 0, 0.0, original_language=None, filter_evidence={"media": "movie", "languages": ["ko"]}
    )
    rejected(lambda: parse_result(unknown, body))


def test_order_is_checked_on_the_returned_scores_without_the_sum_tolerance():
    body = year_body()
    raw = make_result(body, 2, 0, 0.0)
    low, high = raw["relevance"]
    semantic = 0.5
    low["score_parts"].update(semantic=semantic, popularity=0.4, preference=0.0)
    low["score"] = 0.85 * semantic + 0.15 * 0.4
    high["score_parts"].update(semantic=semantic + 5e-10, popularity=0.4, preference=0.0)
    high["score"] = 0.85 * (semantic + 5e-10) + 0.15 * 0.4
    assert 0 < high["score"] - low["score"] < 1e-9  # 합산 허용 오차 안이지만 점수는 올라가는 순서다
    rejected(lambda: parse_result(raw, body))
    raw["relevance"].reverse()
    assert parse_result(raw, body)


def test_deadline_that_passes_during_validation_is_a_504_not_an_empty_success(tmp_path, monkeypatch):
    source, _ = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body, 0, 0))
    original = search_v2.parse_result

    def slow(raw, body):
        time.sleep(0.4)  # 동기 검증이 오래 걸려 마감이 지난다
        return original(raw, body)

    monkeypatch.setattr(search_v2, "parse_result", slow)
    with pytest.raises(SearchError) as error:
        asyncio.run(source.fetch(spec_for_fetch(), datetime.now(UTC) + timedelta(seconds=0.3)))
    assert (error.value.status, error.value.code) == (504, "AI_TIMEOUT")


@pytest.mark.parametrize(
    "error", [TypeError("x"), KeyError("x"), AttributeError("x"), IndexError("x"), ValueError("x"), OverflowError("x")]
)
def test_any_unexpected_exception_while_validating_becomes_a_503(monkeypatch, error):
    body = default_body()
    raw = make_result(body, 1, 1)

    def explode(*args, **kwargs):
        raise error

    monkeypatch.setattr(search_v2, "check_row", explode)
    rejected(lambda: parse_result(raw, body))


# ------------------------------------------------------------------ Codex 구현 재검토 2회차 반영 (F-RSV013·014·018)

SOURCE_VALUES = {
    "등급이 객체": ({"ratingMax": {}}, {}),
    "등급이 목록": ({"ratingMax": ["15"]}, {}),
    "scopeNote 빈 목록": ({"scopeNote": []}, {}),
    "국가 코드 뒤 줄바꿈": ({"countries": ["KR\n"]}, {}),
    "언어 코드 뒤 줄바꿈": ({"languages": ["ko\n"]}, {}),
    "공개 조건 장르가 null": ({}, {"genreIds": None}),
    "공개 조건 장르가 0": ({}, {"genreIds": 0}),
    "공개 조건 장르가 UUID 아님": ({}, {"genreIds": ["abc"]}),
    "공개 조건 최대 시간이 null": ({}, {"maxRuntimeMinutes": None}),
    "공개 조건 최소 시간이 문자열": ({}, {"minRuntimeMinutes": "60"}),
    "공개 조건에 모르는 키": ({}, {"mood": ["x"]}),
}


@pytest.mark.parametrize("name", SOURCE_VALUES)
def test_source_values_the_original_models_reject_are_stopped_not_dropped(tmp_path, monkeypatch, name):
    filters, conditions = SOURCE_VALUES[name]
    source, calls = source_fixture(tmp_path, monkeypatch, db_result=lambda body: make_result(body))
    rejected(lambda: fetch(source, make_spec(filters=filters, conditions=conditions)))
    assert calls["embed"] == 0 and calls["db"] == []


def test_selected_option_uuid_with_trailing_newline_is_not_accepted(tmp_path, monkeypatch):
    for change in ({"selectedOptionId": GENRE_DRAMA + "\n"}, {"groupOptionId": uid(101) + "\n"}):
        source, calls = source_fixture(
            tmp_path, monkeypatch, db_result=lambda b: make_result(b), rules=rules_with(change)
        )
        rejected(lambda source=source: fetch(source, make_spec(conditions={"genreIds": [GENRE_DRAMA]})))
        assert calls["embed"] == 0


def test_dates_with_non_ascii_digits_or_trailing_newline_are_rejected():
    for era in ({"from": "２０１０-01-01", "to": "2019-12-31"}, {"from": "2010-01-01\n", "to": "2019-12-31"}):
        rejected(lambda era=era: build(make_spec(eras=[ERA_A]), rules_with(era=era)))


@pytest.mark.parametrize("version", ["", " ", "가" * 101, None, 3])
def test_mapping_version_must_be_a_non_blank_string_up_to_100_chars(version):
    rules = copy.deepcopy(RULES)
    rules["mappingVersion"] = version
    rejected(lambda: build(make_spec(), rules))
    rules["mappingVersion"] = "가" * 100
    assert build(make_spec(), rules)["mapping_version"] == "가" * 100


@pytest.mark.parametrize("field", ["mustGenreIds", "anyGenreIds"])
@pytest.mark.parametrize("value", ["", "ab", {}, None, 7])
def test_mapping_genre_lists_must_be_lists_not_silently_empty(field, value):
    rules = rules_with({field: value})
    rejected(lambda: build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}), rules))
    if field == "anyGenreIds":  # 선호 장르에서도 같은 값이 조용히 빈 취향이 되지 않는다
        rejected(lambda: build(make_spec(genres=[GENRE_DRAMA]), rules))


def test_required_genres_keep_the_mapping_file_order_for_the_snapshot_comparison():
    rules = copy.deepcopy(RULES)
    rules["genres"][GENRE_SF]["mustGenreIds"] = [878, 12]
    group = build(make_spec(conditions={"genreIds": [GENRE_SF]}), rules)["filter_groups"][0]
    assert group["must_genre_ids"] == [878, 12]  # 정렬하지 않는다(v1 조립기도 순서를 보존했다)
    assert group["any_genre_ids"] == [12, 28]  # 개별 장르는 v1처럼 정렬한다
    rules["genres"][GENRE_SF]["mustGenreIds"] = [878, 878]
    rejected(lambda: build(make_spec(conditions={"genreIds": [GENRE_SF]}), rules))  # 중복은 거절


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b.update(region="US"),
        lambda b: b.update(offer_type="rent"),
        lambda b: b.update(contract_version="rag-search-v1"),
        lambda b: b.update(policy_version="rag-rerank-v1"),
        lambda b: b.update(embedding_profile={**PROFILE, "dimension": 768}),
        lambda b: b.update(relevance_limit=0),
        lambda b: b.update(relevance_limit=101),
        lambda b: b.update(famous_limit=-1),
        lambda b: b.update(famous_limit=101),
        lambda b: b.update(extra=1),
        lambda b: b.pop("preference"),
        lambda b: b.update(release_date_ranges=[{"from": "2010-01-01"}]),
        lambda b: b.update(release_date_ranges="2010"),
        lambda b: b["filters"].update(rating_max={}),
        lambda b: b["filters"].update(countries=["KR\n"]),
        lambda b: b["filters"].update(languages=["ko\n"]),
        lambda b: b["preference"]["release_date_ranges"].append({"from": "２０１０-01-01", "to": "2019-12-31"}),
        lambda b: b.update(ott_provider_ids=[OTT1 + "\n"]),
    ],
)
def test_validate_body_checks_constants_top_level_keys_and_limits_when_called_directly(change):
    body = default_body()
    change(body)
    rejected(lambda: search_v2.validate_body(body))


def test_validate_body_accepts_zero_famous_limit_but_not_a_top_level_era_filter():
    body = default_body()
    body.update(famous_limit=0)
    search_v2.validate_body(body)
    # 최상위 release_date_ranges는 지원하지 않는다: 결과의 날짜 근거 검사가 없어 정상 후보가 503이 된다
    body.update(release_date_ranges=[{"from": "2010-01-01", "to": "2019-12-31"}])
    rejected(lambda: search_v2.validate_body(body))


def test_blank_capability_names_and_out_of_range_numbers_are_a_503():
    body = default_body()
    raw = make_result(body, 1, 1)
    raw["metadata"]["capabilities"]["filters"].append("")  # schema: minLength 1
    rejected(lambda: parse_result(raw, body))
    for key in ("score", "semantic", "preference"):
        raw = make_result(body, 1, 1)
        row = raw["relevance"][0]
        (row if key == "score" else row["score_parts"])[key] = 10**400  # float로 바꾸면 넘치는 정수
        rejected(lambda raw=raw: parse_result(raw, body))
    raw = make_result(body, 1, 1)
    raw["relevance"][0]["filter_evidence"]["rating_max"] = {}  # 해시 조회에서 TypeError가 나지 않는다
    rejected(lambda: parse_result(raw, body))


# 이상한 값을 모든 필드에 하나씩 넣어도 미처리 예외가 나오지 않고, 받아들인 입력은 항상 최종 검증을 통과한다
JUNK = [
    None,
    True,
    0,
    -1,
    1.5,
    10**400,
    float("nan"),
    "",
    " ",
    "KR\n",
    "x",
    [],
    [None],
    [{}],
    [[1]],
    [""],
    {},
    {"a": 1},
]


def paths(obj, path=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield path + (key,)
            yield from paths(value, path + (key,))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield path + (index,)
            yield from paths(value, path + (index,))


def put(obj, path, value):
    for step in path[:-1]:
        obj = obj[step]
    obj[path[-1]] = value


def fuzz_build(filters, conditions, rules):
    spec = SearchSpec(
        query="q", filters=filters, conditions=conditions, excluded_ids=[EXCLUDED],
        preferences=Preferences(genreIds=[GENRE_DRAMA], ottProviderIds=[OTT1], eraIds=[ERA_A]),
    )  # fmt: skip
    try:
        body = build_search_spec(spec, rules)
    except SearchError:
        return
    search_v2.validate_body(body)  # 조립기가 받아들인 입력은 최종 검증도 통과한다


def test_no_input_value_causes_an_unhandled_exception():
    conditions = {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 120, "genreIds": [GENRE_DRAMA]}
    for key in [*ALL_FILTERS, "referenceTitles", "excludeTitles", "scopeNote", "unknown"]:
        for junk in JUNK:
            fuzz_build({**ALL_FILTERS, key: junk}, dict(conditions), copy.deepcopy(RULES))
    for key in [*conditions, "excludeWatched", "situationIds", "unknown"]:
        for junk in JUNK:
            fuzz_build(dict(ALL_FILTERS), {**conditions, key: junk}, copy.deepcopy(RULES))
    for path in paths(RULES):
        for junk in JUNK:
            rules = copy.deepcopy(RULES)
            put(rules, path, junk)
            fuzz_build(dict(ALL_FILTERS), dict(conditions), rules)


def test_no_response_value_causes_an_unhandled_exception():
    conditions = {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 120, "genreIds": [GENRE_DRAMA]}
    body = build(make_spec(filters=ALL_FILTERS, conditions=conditions, ott=[OTT1], eras=[ERA_A], excluded=[EXCLUDED]))
    raw = make_result(body, 2, 1, 0.3, rating="ALL", year=2010, seasons=2, episodes=10, runtime_minutes=100)
    for row in raw["relevance"] + raw["famous"]:
        row["filter_evidence"].update(
            genres_all=[878], countries=["KR"], languages=["ko"], people=["윤가람"], kids_safe="ALL",
            seasons_min=2, seasons_max=2, episodes_min=10, episodes_max=10, runtime_min=100, runtime_max=100,
        )  # fmt: skip
    assert parse_result(copy.deepcopy(raw), body)  # 출발점은 정상 응답이다
    for path in paths(raw):
        for junk in JUNK:
            broken = copy.deepcopy(raw)
            put(broken, path, junk)
            try:
                parse_result(broken, body)
            except SearchError:
                pass
    for path in paths(body):  # 요청서가 이상해도 응답 대조가 미처리 예외를 내지 않는다
        for junk in JUNK:
            odd = copy.deepcopy(body)
            put(odd, path, junk)
            try:
                parse_result(copy.deepcopy(raw), odd)
            except SearchError:
                pass


def test_number_check_never_overflows_on_huge_integers():
    assert search_v2.is_number(10**400) is False and search_v2.is_number(-(10**400)) is False
    assert search_v2.is_number(0.85) and search_v2.is_number(1) and not search_v2.is_number(True)
    assert not search_v2.is_number(float("nan")) and not search_v2.is_number(float("inf"))


@pytest.mark.parametrize("genres", [[1, True], [True], [18, 18.0], [None], [], "18"])
def test_option_genre_lists_with_look_alike_or_missing_values_are_a_mapping_defect(genres):
    rules = rules_with({"anyGenreIds": genres})
    rejected(lambda: build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}), rules))  # 필수 그룹
    rejected(lambda: build(make_spec(genres=[GENRE_DRAMA]), rules))  # 선호 장르: 조용히 끄지 않는다
    rules = rules_with({"mustGenreIds": genres if genres != [] else [True]})
    rejected(lambda: build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}), rules))


def test_an_option_with_genres_still_builds_after_the_stricter_checks():
    body = build(make_spec(conditions={"genreIds": [GENRE_SF]}, genres=[GENRE_SF]))
    assert body["filter_groups"][0]["any_genre_ids"] == [12, 28]
    assert body["preference"]["genre_ids"] == [12, 28]


def test_a_top_level_era_filter_is_never_produced_by_the_assembler():
    body = build(make_spec(eras=[ERA_A], filters={"releaseYearMin": 2000}))
    assert "release_date_ranges" not in body and body["filters"]["release_year_min"] == 2000
    assert body["preference"]["release_date_ranges"]  # 취향 가산점의 시대는 그대로 지원한다


def test_country_preference_is_not_sent_to_v2():
    """선호 국가(이슈 #94)는 받기만 한다. v2 검색 입력은 국가가 있든 없든 같다."""
    with_countries = make_spec()
    with_countries.preferences = Preferences(genreIds=[], ottProviderIds=[], eraIds=[], countryCodes=["KR", "JP"])
    assert build(with_countries) == build(make_spec())
