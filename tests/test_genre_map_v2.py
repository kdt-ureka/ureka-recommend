"""이미지에 함께 넣는 `genre-map-v2` 매핑 파일과 유형 조건(`content_types`) 시험 (이슈 #83).

값의 근거는 ureka-docs `db/erd-v1.1/04_매핑버전_V16_계약.md`의 `genre-map-v2` 절(선택지 38개)과 검색 함수 v2
정의서 3.4절이다. v2부터 검색 요청의 그룹마다 유형 조건이 붙고, v1 요청에는 붙지 않는다.
"""

import copy
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.errors import SearchError
from app.mapping import load_rules
from app.search_v2 import build_groups, group_valid, validate_body
from tests.test_bundled_mapping import BUNDLED as BUNDLED_V1
from tests.test_search_v2 import GENRE_DRAMA, GENRE_SF, RULES, build, make_spec, uid

BUNDLED_V2 = Path(__file__).resolve().parents[1] / "app" / "mappings" / "genre-map-v2.json"
V1 = json.loads(BUNDLED_V1.read_text())
V2 = json.loads(BUNDLED_V2.read_text())

# 계약 표: 그룹(유형) → 선택지 ID 끝 세 자리 → TMDB 장르 번호
CONTRACT = {
    (101, "MOVIE"): {
        111: [18], 401: [35], 402: [28, 10759], 112: [53], 403: [14, 878, 10765], 115: [80], 404: [10749],
        405: [9648], 406: [27], 407: [12], 408: [10751], 409: [10752, 10768], 410: [36], 411: [10402],
        412: [10762], 413: [37],
    },
    (102, "ANIMATION"): {
        415: [14, 878, 10765], 416: [35], 417: [28, 10759], 116: [10751], 418: [18], 419: [12], 420: [10762],
        421: [9648], 422: [10749], 423: [10402], 424: [80],
    },
    (103, "VARIETY"): {425: [10764], 426: [10767], 427: [99], 428: [35], 429: [10402]},
    (104, "FACTUAL"): {430: [99, 10763, 10767], 431: [80], 432: [10402], 433: [18], 434: [36], 435: [35]},
}  # fmt: skip


def load(rules: dict, tmp_path) -> dict:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(rules))
    return load_rules(Settings(_env_file=None, mapping_file=str(path)))


def rejected(call) -> None:
    with pytest.raises(SearchError) as caught:
        call()
    assert (caught.value.status, caught.value.code) == (503, "COMMON_SERVICE_UNAVAILABLE")


def typed_rules() -> dict:
    """유형 조건을 쓰는 합성 매핑(버전 이름은 계약에 없는 값이라 파일을 따른다)."""
    rules = copy.deepcopy(RULES)
    rules["genres"][GENRE_DRAMA]["contentTypes"] = ["MOVIE"]
    rules["genres"][GENRE_SF]["contentTypes"] = ["ANIMATION", "MOVIE"]
    return rules


# ------------------------------------------------------------------ 묶음 파일


def test_the_bundled_v2_mapping_passes_the_startup_check():
    assert load_rules(Settings(_env_file=None, mapping_file=str(BUNDLED_V2)))["mappingVersion"] == "genre-map-v2"


def test_the_bundled_v2_genres_match_the_contract_table():
    expected = {
        uid(option): {
            "groupOptionId": uid(group),
            "selectedOptionId": uid(option),
            "mediaTypes": ["movie", "tv"],
            "contentTypes": [content_type],
            "mustGenreIds": [],
            "anyGenreIds": genres,
        }
        for (group, content_type), options in CONTRACT.items()
        for option, genres in options.items()
    }
    assert len(expected) == 38 and V2["genres"] == expected


def test_v2_keeps_the_three_v1_genres_and_only_adds_the_type():
    for identity, entry in V1["genres"].items():
        assert V2["genres"][identity] == {**entry, "contentTypes": ["MOVIE"]}
    assert {key: V2[key] for key in V2 if key not in ("genres", "mappingVersion")} == {
        key: V1[key] for key in V1 if key not in ("genres", "mappingVersion")
    }


@pytest.mark.parametrize("identity", list(V2["genres"]))
def test_every_v2_genre_builds_a_valid_group_with_its_type(identity):
    (group,) = build_groups([identity], V2)
    assert group_valid(group) and group["content_types"] == V2["genres"][identity]["contentTypes"]


def test_all_v2_genres_chosen_together_build_one_group_per_type():
    groups = build_groups(list(V2["genres"]), V2)
    assert {(g["group_option_id"], tuple(g["content_types"])) for g in groups} == {
        (uid(group), (content_type,)) for group, content_type in CONTRACT
    }
    assert all(group_valid(g) for g in groups)
    assert [len(g["selected_option_ids"]) for g in groups] == [16, 11, 5, 6]


# ------------------------------------------------------------------ 검색 요청


def test_a_v1_mapping_sends_no_content_types():
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA, GENRE_SF]}))
    assert all("content_types" not in group for group in body["filter_groups"])
    assert all("content_types" not in group for group in build_groups(list(V1["genres"]), V1))


def test_a_typed_mapping_sends_content_types_on_every_group():
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA, GENRE_SF]}), typed_rules())
    groups = {g["group_option_id"]: g for g in body["filter_groups"]}
    assert groups[uid(101)]["content_types"] == ["MOVIE"]
    assert groups[uid(102)]["content_types"] == ["ANIMATION", "MOVIE"]
    assert set(groups[uid(101)]) == {
        "group_option_id", "selected_option_ids", "media_types", "content_types", "must_genre_ids", "any_genre_ids",
    }  # fmt: skip


def test_choices_of_one_group_merge_when_only_the_type_order_differs():
    rules = typed_rules()
    rules["genres"][uid(113)] = {
        **rules["genres"][GENRE_SF],
        "selectedOptionId": uid(113),
        "contentTypes": ["MOVIE", "ANIMATION"],
    }
    (group,) = build_groups([GENRE_SF, uid(113)], rules)
    assert group["content_types"] == ["ANIMATION", "MOVIE"] and group["selected_option_ids"] == [GENRE_SF, uid(113)]


@pytest.mark.parametrize("version, typed", [("genre-map-v1", True), ("genre-map-v2", False)])
def test_the_final_spec_is_rejected_when_the_type_condition_disagrees_with_the_version(version, typed):
    rules = typed_rules() if typed else copy.deepcopy(RULES)
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}), rules)
    body["mapping_version"] = version
    rejected(lambda: validate_body(body))


@pytest.mark.parametrize("value", [[], ["MOVIE", "MOVIE"], ["movie"], ["SERIES"], "MOVIE", None, [1]])
def test_an_invalid_type_condition_on_a_group_is_rejected(value):
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA]}), typed_rules())
    body["filter_groups"][0]["content_types"] = value
    rejected(lambda: validate_body(body))


def test_groups_with_and_without_the_type_condition_cannot_be_mixed_in_one_request():
    body = build(make_spec(conditions={"genreIds": [GENRE_DRAMA, GENRE_SF]}), typed_rules())
    del body["filter_groups"][1]["content_types"]
    rejected(lambda: validate_body(body))


# ------------------------------------------------------------------ 시작 검사


@pytest.mark.parametrize("value", [[], ["MOVIE", "MOVIE"], ["movie"], ["SERIES"], "MOVIE", None])
def test_an_invalid_type_value_in_the_mapping_fails_at_startup(tmp_path, value):
    rules = copy.deepcopy(V2)
    rules["genres"][uid(435)]["contentTypes"] = value
    rejected(lambda: load(rules, tmp_path))


def test_a_v2_mapping_with_a_genre_that_has_no_type_fails_at_startup(tmp_path):
    rules = copy.deepcopy(V2)
    del rules["genres"][uid(435)]["contentTypes"]
    rejected(lambda: load(rules, tmp_path))


def test_a_v2_mapping_without_any_type_fails_at_startup(tmp_path):
    rejected(lambda: load({**V1, "mappingVersion": "genre-map-v2"}, tmp_path))


def test_a_v1_mapping_with_types_fails_at_startup(tmp_path):
    rejected(lambda: load({**V2, "mappingVersion": "genre-map-v1"}, tmp_path))
    rules = copy.deepcopy(V1)
    next(iter(rules["genres"].values()))["contentTypes"] = ["MOVIE"]
    rejected(lambda: load(rules, tmp_path))


def test_choices_of_one_group_with_different_types_fail_at_startup(tmp_path):
    rules = copy.deepcopy(V2)
    rules["genres"][uid(401)]["contentTypes"] = ["ANIMATION"]  # 영화·드라마 그룹 안에서 유형이 갈린다
    rejected(lambda: load(rules, tmp_path))
