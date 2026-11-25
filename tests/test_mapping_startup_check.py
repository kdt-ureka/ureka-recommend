"""시작할 때 매핑 전체(장르 항목·OTT ID)를 검사하는지 시험한다.

readyz 점검 입력에는 장르가 없어서, 예전에는 틀린 장르 항목이 그 장르를 고른 실제 요청에서야 `GENRE_MAPPING`으로
드러났다. 이제는 고르지 않은 장르에 오류가 있어도 매핑을 읽는 단계(`load_rules`)에서 실패하고 준비 안 됨이 된다.
기준 파일은 이미지에 함께 넣는 `app/mappings/genre-map-v1.json`이다.
"""

import copy
import json

import pytest

from app import readiness
from app.config import Settings
from app.errors import SearchError
from app.mapping import load_rules
from app.search_v2 import build_groups, group_valid
from tests.test_bundled_mapping import BUNDLED
from tests.test_readiness import Loop, make_settings

BASE = json.loads(BUNDLED.read_text())
GENRES = list(BASE["genres"])
UNSELECTED = GENRES[-1]  # 어떤 요청도 고르지 않았다고 보는 장르(범죄)


def load(rules: dict, tmp_path) -> dict:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(rules))
    return load_rules(Settings(_env_file=None, mapping_file=str(path)))


def rejected(rules: dict, tmp_path) -> None:
    with pytest.raises(SearchError) as caught:
        load(rules, tmp_path)
    assert (caught.value.status, caught.value.code) == (503, "COMMON_SERVICE_UNAVAILABLE")


def with_entry(change) -> dict:
    rules = copy.deepcopy(BASE)
    change(rules["genres"][UNSELECTED])
    return rules


def test_the_bundled_mapping_passes_the_full_check(tmp_path):
    assert load(BASE, tmp_path)["genres"] == BASE["genres"]


@pytest.mark.parametrize("identity", GENRES)
def test_every_bundled_genre_builds_a_valid_search_group_on_its_own(identity):
    groups = build_groups([identity], BASE)
    assert len(groups) == 1 and group_valid(groups[0])
    assert groups[0]["selected_option_ids"] == [identity]


def test_all_bundled_genres_chosen_together_build_one_valid_group():
    groups = build_groups(GENRES, BASE)
    assert len(groups) == 1 and group_valid(groups[0])
    assert groups[0]["any_genre_ids"] == [18, 53, 80]


def drop(field):
    return lambda entry: entry.pop(field)


def put(field, value):
    return lambda entry: entry.__setitem__(field, value)


@pytest.mark.parametrize(
    "change",
    [
        drop("selectedOptionId"),
        drop("anyGenreIds"),
        put("extra", 1),  # 정해진 필드 밖의 키
        put("groupOptionId", "not-a-uuid"),
        put("selectedOptionId", "00000000-0000-7000-8000-00000000011"),  # 한 자리 모자람
        put("groupOptionId", None),
        put("mustGenreIds", "18"),
        put("mustGenreIds", [0]),
        put("anyGenreIds", []),
        put("anyGenreIds", [True]),  # True가 1로 섞이지 않는다
        put("anyGenreIds", [80, 80]),
        put("anyGenreIds", ["80"]),
        put("mediaTypes", []),
        put("mediaTypes", ["anime"]),
        put("mediaTypes", "movie"),
        put("mediaTypes", ["movie", "movie"]),
    ],
)
def test_a_broken_entry_of_an_unselected_genre_fails_at_startup(tmp_path, change):
    rejected(with_entry(change), tmp_path)


def test_a_genre_entry_that_is_not_an_object_fails_at_startup(tmp_path):
    rules = copy.deepcopy(BASE)
    rules["genres"][UNSELECTED] = [80]
    rejected(rules, tmp_path)


def test_a_genre_key_that_is_not_a_uuid_fails_at_startup(tmp_path):
    rules = copy.deepcopy(BASE)
    rules["genres"]["crime"] = rules["genres"].pop(UNSELECTED)
    rejected(rules, tmp_path)


@pytest.mark.parametrize("change", [put("mediaTypes", ["movie"]), put("mustGenreIds", [18])])
def test_choices_of_one_group_that_cannot_be_combined_fail_at_startup(tmp_path, change):
    # 같은 그룹의 선택지는 매체·필수 장르가 같아야 함께 고른 요청을 만들 수 있다
    rejected(with_entry(change), tmp_path)


@pytest.mark.parametrize(
    "providers",
    [
        "00000000-0000-7000-8000-000000000011",  # 목록이 아님
        ["ott-1"],
        ["00000000-0000-7000-8000-000000000011", "00000000-0000-7000-8000-000000000011"],
        [None],
    ],
)
def test_invalid_ott_ids_fail_at_startup(tmp_path, providers):
    rules = copy.deepcopy(BASE)
    rules["activeOttProviderIds"] = providers
    rejected(rules, tmp_path)


def test_an_empty_ott_list_and_an_empty_genre_table_still_load(tmp_path):
    rules = copy.deepcopy(BASE)
    rules["activeOttProviderIds"] = []
    assert load(rules, tmp_path)["activeOttProviderIds"] == []
    rules["genres"] = {}
    assert load(rules, tmp_path)["genres"] == {}


def test_readyz_stays_not_ready_and_never_calls_the_database_with_a_broken_unselected_genre(tmp_path, monkeypatch):
    path = tmp_path / "map.json"
    path.write_text(json.dumps(with_entry(put("anyGenreIds", []))))
    settings = make_settings(str(path))
    assert readiness.config_valid(settings) is False

    probes: list[dict] = []

    class Recording(Loop):
        async def probe(self, _settings, rules=None):
            probes.append(rules)
            return readiness.OK

    loop = Recording(monkeypatch, [], stop_after=3)
    loop.run(settings)
    assert probes == []  # 매핑을 못 읽으면 DB 점검을 하지 않는다
    assert readiness.ready(loop.holder, settings) is False
    assert getattr(loop.holder.state, "mapping_rules", None) is None


def uuid_of(number: int) -> str:
    return f"00000000-0000-7000-8000-{number:012x}"


def test_uppercase_genre_keys_and_ott_ids_fail_because_requests_could_never_choose_them(tmp_path):
    # 요청 스키마는 소문자 UUID만 받고 매핑을 그대로 찾는다. 대문자면 시작은 되지만 그 장르·OTT를 고른 요청이 실패한다
    lettered = "0000abcd-0000-7000-8000-000000000115"
    rules = copy.deepcopy(BASE)
    rules["genres"][lettered] = rules["genres"].pop(UNSELECTED)
    load(rules, tmp_path)  # 소문자는 받는다(대조군)
    rules["genres"][lettered.upper()] = rules["genres"].pop(lettered)
    rejected(rules, tmp_path)
    rules = copy.deepcopy(BASE)
    rules["activeOttProviderIds"][0] = "0000abcd-0000-7000-8000-000000000011"
    load(rules, tmp_path)
    rules["activeOttProviderIds"][0] = "0000ABCD-0000-7000-8000-000000000011"
    rejected(rules, tmp_path)


LETTERED_GROUP = "0000abcd-0000-7000-8000-000000000101"


def lettered_groups() -> dict:
    rules = copy.deepcopy(BASE)
    for entry in rules["genres"].values():
        entry["groupOptionId"] = LETTERED_GROUP
    return rules


def test_one_group_id_written_in_two_spellings_fails_at_startup(tmp_path):
    # 같은 그룹이 둘로 조립된다(DB는 둘을 같은 UUID로 본다). 매체가 같아도 표기를 하나로 맞춰야 한다
    rules = lettered_groups()
    load(rules, tmp_path)  # 표기가 하나면 받는다(대조군)
    rules["genres"][UNSELECTED]["groupOptionId"] = LETTERED_GROUP.upper()
    rejected(rules, tmp_path)
    rules["genres"][UNSELECTED]["mediaTypes"] = ["movie"]
    rejected(rules, tmp_path)


def test_uppercase_group_and_option_ids_written_the_same_way_still_load(tmp_path):
    # DB로 보내는 그룹·선택지 ID는 UUID로 비교되므로 표기가 일관되면 기존처럼 받는다
    rules = lettered_groups()
    for entry in rules["genres"].values():
        entry["groupOptionId"] = LETTERED_GROUP.upper()
        entry["selectedOptionId"] = "0000ABCD" + entry["selectedOptionId"][8:]
    load(rules, tmp_path)


def test_per_request_limits_are_not_applied_to_the_whole_catalog(tmp_path):
    # 정의서 3.3절의 개수 상한(선택지·OTT 100개)은 요청 하나의 제한이다
    rules = copy.deepcopy(BASE)
    rules["activeOttProviderIds"] = [uuid_of(1000 + i) for i in range(101)]
    template = BASE["genres"][UNSELECTED]
    for i in range(101):
        rules["genres"][uuid_of(2000 + i)] = {**template, "selectedOptionId": uuid_of(2000 + i), "anyGenreIds": [i + 1]}
    loaded = load(rules, tmp_path)
    assert len(loaded["genres"]) == 104 and len(loaded["activeOttProviderIds"]) == 101


def test_one_option_id_written_in_two_spellings_within_a_group_fails_at_startup(tmp_path):
    # 두 장르를 함께 고르면 같은 선택지가 표기만 달리 두 번 들어가 요청 검증에서 503이 된다
    rules = copy.deepcopy(BASE)
    first, second = GENRES[0], GENRES[1]
    rules["genres"][first]["selectedOptionId"] = "0000abcd-0000-7000-8000-000000000111"
    rules["genres"][second]["selectedOptionId"] = "0000abcd-0000-7000-8000-000000000111"
    rules["genres"][second]["anyGenreIds"] = rules["genres"][first]["anyGenreIds"]
    load(rules, tmp_path)  # 같은 표기는 요청에서 하나로 합쳐지므로 받는다(대조군)
    rules["genres"][second]["selectedOptionId"] = "0000ABCD-0000-7000-8000-000000000111"
    rejected(rules, tmp_path)


def test_the_same_option_id_with_different_genre_numbers_fails_at_startup(tmp_path):
    # 선택지 ID는 합쳐져 한 번만 DB로 가지만 장르 번호는 합집합이 되어, DB 스냅샷(선택지마다 하나)과 어긋난다
    rules = copy.deepcopy(BASE)
    first, second = GENRES[0], GENRES[1]
    rules["genres"][second]["selectedOptionId"] = rules["genres"][first]["selectedOptionId"]
    rejected(rules, tmp_path)
    rules["genres"][second]["anyGenreIds"] = list(rules["genres"][first]["anyGenreIds"])
    load(rules, tmp_path)  # 같은 장르 번호면 받는다(대조군)


OTHER_GROUP = "0000beef-0000-7000-8000-000000000001"


def test_the_same_option_id_in_two_groups_fails_at_startup_even_with_equal_genre_numbers(tmp_path):
    # DB 스냅샷은 선택지 ID마다 한 줄이라 한 그룹에만 속한다.
    # 다른 그룹에 쓰면 검색이 UNKNOWN_OR_INACTIVE_OPTION으로 거절된다
    rules = copy.deepcopy(BASE)
    first, second = GENRES[0], GENRES[1]
    rules["genres"][second]["selectedOptionId"] = rules["genres"][first]["selectedOptionId"]
    rules["genres"][second]["anyGenreIds"] = list(rules["genres"][first]["anyGenreIds"])
    load(rules, tmp_path)  # 같은 그룹이면 받는다(대조군)
    rules["genres"][second]["groupOptionId"] = OTHER_GROUP
    rejected(rules, tmp_path)


def test_the_same_option_id_in_two_groups_fails_even_when_only_the_case_differs(tmp_path):
    # 번들 선택지 ID는 숫자뿐이라 upper()가 값을 바꾸지 않는다. 영문자가 든 ID로 두 표기가 실제로 달라지게 한다
    lower = "0000abcd-0000-7000-8000-000000000111"
    assert lower != lower.upper()
    rules = copy.deepcopy(BASE)
    first, second = GENRES[0], GENRES[1]
    rules["genres"][first]["selectedOptionId"] = lower
    rules["genres"][second]["selectedOptionId"] = lower.upper()
    rules["genres"][second]["anyGenreIds"] = list(rules["genres"][first]["anyGenreIds"])
    rules["genres"][second]["groupOptionId"] = OTHER_GROUP
    rejected(rules, tmp_path)


def test_different_option_ids_in_different_groups_still_load(tmp_path):
    rules = copy.deepcopy(BASE)
    rules["genres"][GENRES[1]]["groupOptionId"] = OTHER_GROUP
    load(rules, tmp_path)
