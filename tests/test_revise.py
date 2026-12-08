"""변경 적용·검사(app/revise.py) 시험. 설계 4절 분기표(문맥 N·C·F × 문장 유형)와 3절 연산 정의에서 만든다."""

import pytest

from app.errors import SearchError
from app.revise import Marks, Release, Set, apply, check_marks, flatten_previous, parse

EXCL = "EXCLUDE_TITLE_UNSUPPORTED"
P_NOTICE = {"media": "tv", "runtime_max": 40, "genres_any": ["로맨스"], "exclude_titles": ["어느 날"]}  # P3 유형


def marks(detail, intent="refine", sets=(), releases=(), semantic="분위기"):
    return Marks(intent, detail, list(sets), list(releases), semantic, "")


# ---- 3절 연산 ----
def test_release_then_set_order_allows_re_add():
    prev = {"genres_any": ["드라마", "코미디"], "media": "movie"}  # K07 유형
    m = marks("release", releases=[Release("genres", None)], sets=[Set("genres_any", "add", ["코미디"])])
    r = apply(prev, m)
    assert r.outcome == "applied" and r.conditions["genres_any"] == ["코미디"]
    assert r.changes == {"released": {"genres_any": ["드라마", "코미디"]}, "added": {"genres_any": ["코미디"]}}


def test_replace_list_is_changed_only():
    r = apply({"genres_any": ["로맨스"]}, marks("change", sets=[Set("genres_any", "replace", ["코미디"])]))
    assert r.changes == {"changed": {"genres_any": ["코미디"]}} and r.conditions["genres_any"] == ["코미디"]


def test_add_list_adds_new_elements_only():
    r = apply({"genres_any": ["로맨스"]}, marks("change", sets=[Set("genres_any", "add", ["로맨스", "스릴러"])]))
    assert r.conditions["genres_any"] == ["로맨스", "스릴러"] and r.changes == {"added": {"genres_any": ["스릴러"]}}


def test_scalar_replace_and_same_value_restate():
    prev = {"media": "movie", "release_year_min": 2010}
    r = apply(prev, marks("change", sets=[Set("media", "replace", "series")]))
    assert r.changes == {"changed": {"media": "series"}}
    r = apply(prev, marks("same_again", sets=[Set("release_year_min", "replace", 2010)]))
    assert r.outcome == "no_change" and r.changes == {} and r.explicit == set()  # 같은 값: 변화도 명시도 아니다


def test_same_again_with_real_change_is_mark_error():
    r = apply({"media": "movie"}, marks("same_again", sets=[Set("media", "replace", "tv")]))
    assert r.outcome == "held" and r.mark_errors == ["DETAIL_STRUCTURE"]


def test_partial_list_release_keeps_order():
    r = apply(
        {"genres_any": ["로맨스", "코미디", "스릴러"]}, marks("release", releases=[Release("genres_any", ["코미디"])])
    )
    assert r.conditions["genres_any"] == ["로맨스", "스릴러"] and r.changes == {"released": {"genres_any": ["코미디"]}}


def test_release_of_absent_target_is_invalid_operation():
    # C2-PA-2: 이전에 없는 대상은 무효 연산(ref로 바꾸지 않음), 원 라벨 release 유지, 이전 조건 유지
    r = apply({"genres_any": ["로맨스"]}, marks("release", releases=[Release("genres_none", ["공포"])]))
    assert (
        r.outcome == "no_change"
        and r.conditions == {"genres_any": ["로맨스"]}
        and r.ignored == ["RELEASE_ABSENT:genres_none"]
    )


def test_scalar_slot_re_specify_is_no_change():
    # 이전 회차 지정을 풀면서 새 회차를 말한 문장 = scope_note를 풀고 같은 값으로 다시 지정 → 변경 슬롯은 비운다
    prev = {"scope_note": "episode", "media": "series"}
    r = apply(prev, marks("change", sets=[Set("scope_note", "replace", "episode")]))
    assert r.outcome == "no_change" and r.changes == {}
    r = apply(
        prev,
        marks("change", releases=[Release("scope_note", "episode")], sets=[Set("scope_note", "replace", "episode")]),
    )
    assert r.outcome == "no_change" and r.changes == {} and r.conditions["scope_note"] == "episode"


def test_release_set_conflict_and_empty_value_are_mark_errors():
    assert "RELEASE_SET_CONFLICT" in check_marks(
        marks("change", releases=[Release("genres_any", ["코미디"])], sets=[Set("genres_any", "add", ["코미디"])])
    )
    assert "EMPTY_SET_VALUE" in check_marks(marks("change", sets=[Set("genres_any", "add", [])]))
    assert "INTENT_MISMATCH" in check_marks(marks("release", intent="recommend", releases=[Release("media", "tv")]))


def test_new_and_restart_ignore_previous():
    r = apply(
        {"media": "tv", "runtime_max": 40},
        marks("restart", intent="recommend", sets=[Set("genres_any", "add", ["액션"])]),
    )
    assert r.conditions == {"genres_any": ["액션"]}  # C2-PH-2: 이전 조건을 버린다
    assert r.changes == {} and r.outcome == "no_change"  # 새 조건이라 변경 표시는 비어 있다


# ---- 4절 분기표 ----
def test_N_ref_is_invalid_operation_and_set_applies():
    # C3-G4-c: 코드·플래그 없음 → ref는 무효, 스릴러만 추가(라벨 change)
    m = marks("change", sets=[Set("genres_any", "add", ["스릴러"])], releases=[Release(None)])
    r = apply({"genres_any": ["로맨스"]}, m)
    assert r.conditions["genres_any"] == ["로맨스", "스릴러"] and r.changes == {"added": {"genres_any": ["스릴러"]}}
    assert "REF_WITHOUT_CONTEXT" in r.ignored


def test_N_agree_is_no_change():
    r = apply({"genres_any": ["로맨스"]}, marks("agree_unclear", intent="clarify"))
    assert r.outcome == "no_change" and r.conditions == {"genres_any": ["로맨스"]}


def test_C_ref_releases_only_notice_target_then_remaining_judged_by_caller():
    # C3-G3-a: 직전 EXCLUDE_TITLE 안내 → 제목 제외만 풀린다(TV 시간은 남아 다음 안내)
    r = apply(P_NOTICE, marks("release", releases=[Release(None)]), notice_code=EXCL)
    assert "exclude_titles" not in r.conditions and r.conditions["runtime_max"] == 40
    assert r.changes == {"released": {"excludeTitles": ["어느 날"]}}


def test_C_agreement_with_a_pointing_release_keeps_the_noticed_condition():
    # 동의라고 표시한 문장에 붙은 대상 없는 해제는 적용하지 않는다(해제가 없는 동의와 같은 결과). 실제 모델이 안내 뒤의
    # 짧은 동의에 이 표시를 붙여 안내받은 조건이 조용히 풀렸다. 가리켜 풀어 달라는 말은 release로 온다(위 시험)
    plain = apply(P_NOTICE, marks("agree_unclear"), notice_code=EXCL)
    r = apply(P_NOTICE, marks("agree_unclear", releases=[Release(None)]), notice_code=EXCL)
    assert r.conditions == P_NOTICE and r.outcome == "no_change" and r.changes == {}
    assert (r.conditions, r.changes, r.outcome, r.mark_errors, r.explicit) == (
        plain.conditions,
        plain.changes,
        plain.outcome,
        plain.mark_errors,
        plain.explicit,
    )
    assert r.ignored == ["AGREE_REF_IGNORED"]


def test_C_ref_with_set_releases_then_adds():
    # C3-G4-a
    r = apply(
        P_NOTICE,
        marks("release", releases=[Release(None)], sets=[Set("genres_any", "add", ["스릴러"])]),
        notice_code=EXCL,
    )
    assert r.conditions["genres_any"] == ["로맨스", "스릴러"] and "exclude_titles" not in r.conditions
    assert r.changes == {"released": {"excludeTitles": ["어느 날"]}, "added": {"genres_any": ["스릴러"]}}


def test_C_episode_ref_releases_scope_note_only():
    prev = {"media": "series", "scope_note": "episode", "episodes_max": 12}
    r = apply(prev, marks("release", releases=[Release(None)]), notice_code="EPISODE_TARGET_UNSUPPORTED")
    assert "scope_note" not in r.conditions and r.conditions["episodes_max"] == 12  # 총 회차 수 제한은 보존


def test_C_tv_runtime_ref_releases_runtime_both_bounds():
    prev = {"media": "tv", "runtime_min": 30, "runtime_max": 90}
    r = apply(prev, marks("release", releases=[Release(None)]), notice_code="TV_RUNTIME_UNSUPPORTED")
    assert "runtime_min" not in r.conditions and "runtime_max" not in r.conditions and r.conditions["media"] == "tv"


def test_C_agree_keeps_conditions():
    r = apply(P_NOTICE, marks("agree_unclear"), notice_code=EXCL)
    assert r.outcome == "no_change" and r.conditions == P_NOTICE


def test_F_agree_and_ref_hold_everything():
    # C3-G5-b / C3-G3-b
    for m in (marks("agree_unclear"), marks("agree_unclear", releases=[Release(None)])):
        r = apply(P_NOTICE, m, change_not_applied=True)
        assert r.outcome == "held" and r.hold_code == "CONDITION_TARGET_UNSPECIFIED" and r.conditions == P_NOTICE
        assert r.changes == {"held": {"all": True}}


def test_F_ref_with_set_keeps_new_conditions_in_held():
    # C3-G4-b
    r = apply(
        P_NOTICE,
        marks("release", releases=[Release(None)], sets=[Set("genres_any", "add", ["스릴러"])]),
        change_not_applied=True,
    )
    assert r.outcome == "held" and r.changes == {"held": {"all": True, "newConditions": {"genres_any": ["스릴러"]}}}


def test_F_recognized_explicit_release_applies():
    # C3-G1-b / G2-b / G6-b: 장르 이름·인물·미지원 종류는 해제 후 재판정
    r = apply(
        {"genres_any": ["코미디"], "exclude_titles": ["어느 날"]},
        marks("release", releases=[Release("genres_any", ["코미디"])]),
        change_not_applied=True,
    )
    assert r.outcome == "applied" and "genres_any" not in r.conditions
    r = apply(
        {"people": ["배우 가"], "exclude_titles": ["어느 날"]},
        marks("release", releases=[Release("people", ["배우 가"])]),
        change_not_applied=True,
    )
    assert r.outcome == "applied" and "people" not in r.conditions
    r = apply(P_NOTICE, marks("release", releases=[Release("exclude_titles", None)]), change_not_applied=True)
    assert r.outcome == "applied" and "exclude_titles" not in r.conditions


@pytest.mark.parametrize(
    "name,value,gone",
    [
        ("runtime_max", 120, ["runtime_max"]),
        ("release_year_min", 2010, ["release_year_min"]),
        ("country", ["KR"], ["country"]),
        ("rating_max", "15", ["rating_max"]),
        ("genres", None, ["genres_any"]),  # 묶음 이름("장르 조건은 빼줘")
        ("release_year", None, ["release_year_min"]),
    ],
)
def test_F_a_supported_condition_released_by_name_is_applied(name, value, gone):
    # 대상이 분명한 해제는 조건의 종류와 관계없이 적용한다(5.1절, docs#144). 말하지 않은 조건은 그대로다
    prev = {
        "media": "movie",
        "runtime_max": 120,
        "release_year_min": 2010,
        "country": ["KR"],
        "rating_max": "15",
        "genres_any": ["SF"],
    }
    r = apply(prev, marks("release", releases=[Release(name, value)]), change_not_applied=True)
    assert r.outcome == "applied" and r.hold_code is None
    assert r.conditions == {key: item for key, item in prev.items() if key not in gone}


def test_F_a_named_release_with_a_new_condition_applies_both():
    # "시간 제한은 빼고 코미디로"
    prev = {"media": "movie", "runtime_max": 120, "genres_any": ["SF"]}
    m = marks("release", releases=[Release("runtime_max", None)], sets=[Set("genres_any", "replace", ["코미디"])])
    r = apply(prev, m, change_not_applied=True)
    assert r.outcome == "applied" and r.conditions == {"media": "movie", "genres_any": ["코미디"]}


def test_F_a_value_the_sentence_changes_is_replaced():
    # "2010년 이후를 2020년 이후로 바꿔줘", "한국 말고 미국으로", 작품 종류·등급도 다른 문맥과 똑같이 바뀐다
    prev = {"media": "movie", "rating_max": "15", "release_year_min": 2010, "country": ["KR"]}
    r = apply(
        prev,
        marks(
            "change",
            sets=[
                Set("release_year_min", "replace", 2020),
                Set("country", "replace", ["US"]),
                Set("media", "replace", "series"),
                Set("rating_max", "replace", "12"),
            ],
        ),
        change_not_applied=True,
    )
    assert r.outcome == "applied"
    assert r.conditions == {"media": "series", "rating_max": "12", "release_year_min": 2020, "country": ["US"]}


def test_F_a_value_added_to_a_list_keeps_the_previous_values():
    r = apply({"country": ["KR"]}, marks("change", sets=[Set("country", "add", ["US"])]), change_not_applied=True)
    assert r.conditions["country"] == ["KR", "US"]


def test_F_one_selected_genre_released_by_name_is_a_present_target():
    prev = {"country": ["KR"], "selected_genres": ["코미디", "드라마"]}
    r = apply(prev, marks("release", releases=[Release("selected_genres", ["코미디"])]), change_not_applied=True)
    assert r.outcome == "applied" and r.conditions == {"country": ["KR"], "selected_genres": ["드라마"]}
    r = apply(prev, marks("release", releases=[Release("selected_genres", ["로맨스"])]), change_not_applied=True)
    assert r.outcome == "held" and r.hold_code == "CONDITION_TARGET_UNSPECIFIED"


@pytest.mark.parametrize("field", ["genres_any", "genres_all", "selected_genres"])
def test_F_an_exclusion_mark_never_releases_a_previous_inclusion(field):
    prev = {field: ["코미디", "로맨스"], "country": ["KR"]}
    m = marks("change", sets=[Set("genres_none", "add", ["코미디"])])
    r = apply(prev, m, change_not_applied=True)
    assert r.outcome == "applied" and r.conditions == {**prev, "genres_none": ["코미디"]}
    assert r.changes == {"added": {"genres_none": ["코미디"]}} and r.freed == set()
    if field != "selected_genres":
        assert apply(prev, m).conditions == {field: ["로맨스"], "country": ["KR"]}  # 일반 후속 요청은 풀기만 한다


BOUNDS = [
    # (이전 조건, 이번 표시의 두 경계)
    ({}, {"runtime_min": 200, "runtime_max": 100}),  # 둘 다 새 값
    ({"runtime_max": 120}, {"runtime_min": 130, "runtime_max": 120}),  # 상한은 이전 값을 다시 적음
    ({"runtime_min": 130}, {"runtime_min": 130, "runtime_max": 120}),  # 하한은 이전 값을 다시 적음
    ({"runtime_min": 130, "runtime_max": 120}, {"runtime_min": 130, "runtime_max": 120}),  # 둘 다 다시 적음
    ({"release_year_min": 2000}, {"release_year_min": 2020, "release_year_max": 2010}),
    ({}, {"episodes_min": 20, "episodes_max": 10}),
    ({}, {"seasons_min": 3, "seasons_max": 1}),
]


@pytest.mark.parametrize(("before", "bounds"), BOUNDS)
@pytest.mark.parametrize("extra", [[], [Set("lang", "add", ["fr"])], [Set("genres_any", "add", ["코미디"])]])
def test_F_two_bounds_marked_upside_down_hold_the_whole_change(before, bounds, extra):
    # 값이 이전과 같은지가 아니라 이번 표시가 양쪽을 정했는지로 본다. 뒤집힌 범위만 버리거나 이전 경계를 지우고
    # 같은 문장의 다른 변경을 적용하지 않는다
    prev = {"media": "movie", "lang": ["ko"], **before}
    sets = [Set(name, "replace", value) for name, value in bounds.items()] + extra
    r = apply(prev, marks("change", sets=sets), change_not_applied=True)
    assert r.outcome == "held" and r.hold_code == "CONDITION_TARGET_UNSPECIFIED" and r.conditions == prev


def test_F_bounds_in_order_and_a_single_new_bound_are_applied():
    prev = {"media": "movie", "runtime_max": 120}
    ok = marks("change", sets=[Set("runtime_min", "replace", 90), Set("runtime_max", "replace", 120)])
    r = apply(prev, ok, change_not_applied=True)
    assert r.outcome == "applied" and r.conditions == {"media": "movie", "runtime_min": 90, "runtime_max": 120}
    # 한쪽만 이번 문장이 정해 이전 경계와 부딪치면 이번 문장이 이긴다. 보류가 아니다
    one = marks("change", sets=[Set("runtime_max", "replace", 80)])
    r = apply({"runtime_min": 100}, one, change_not_applied=True)
    assert r.outcome == "applied" and r.conditions == {"runtime_max": 80}


TARGETS = [
    # (해제 표시, 대상이 있는가)
    (Release("exclude_titles", ["푸른 달"]), True),
    (Release("exclude_titles", ["푸른 달", "검은 숲"]), True),
    (Release("exclude_titles", ["푸른 달", "없는 제목"]), False),  # 고른 값 가운데 하나가 없다
    (Release("exclude_titles", None), True),
    (Release("people", None), False),
    (Release("genres", None), True),  # 문장으로 정한 장르가 있다
    (Release("selected_genres", ["코미디"]), True),
    (Release("selected_genres", ["코미디", "SF"]), False),
    (Release("release_year", None), False),
    (Release("runtime_max", 100), True),
    (Release("runtime_max", 90), False),  # 지금 값이 아니다
]


@pytest.mark.parametrize(("release", "present"), TARGETS)
def test_F_a_release_is_applied_only_when_every_named_target_is_stored(release, present):
    prev = {
        "genres_any": ["SF"],
        "exclude_titles": ["푸른 달", "검은 숲"],
        "runtime_max": 100,
        "selected_genres": ["코미디", "드라마"],
    }
    r = apply(prev, marks("release", releases=[release]), change_not_applied=True)
    if present:
        assert r.outcome == "applied" and r.hold_code is None and r.conditions != prev
    else:
        assert r.outcome == "held" and r.hold_code == "CONDITION_TARGET_UNSPECIFIED" and r.conditions == prev


def test_F_all_genres_released_as_a_whole_is_a_present_target_with_screen_genres_alone():
    prev = {"country": ["KR"], "selected_genres": ["코미디", "드라마"]}
    r = apply(prev, marks("release", releases=[Release("genres", None)]), change_not_applied=True)
    assert r.hold_code is None and r.outcome != "held"  # 화면 장르는 부르는 쪽(followup)이 통째로 푼다


def test_F_a_fresh_start_is_not_held():
    # 새로 시작은 이전 조건을 버리는 말이다. 대상 불명 판정의 대상이 아니다
    m = marks("restart", intent="recommend", sets=[Set("genres_any", "replace", ["코미디"])])
    r = apply(P_NOTICE, m, change_not_applied=True)
    assert r.outcome == "no_change" and r.hold_code is None and r.conditions == {"genres_any": ["코미디"]}


def test_F_same_again_is_not_target_unspecified():
    # C3-G7-b: 다른 3편 → 같은 안내 반복(대상 불명이 아니다)
    r = apply(P_NOTICE, marks("same_again"), change_not_applied=True)
    assert r.outcome == "no_change" and r.hold_code is None


# ---- 파싱: 형식 오류 502 ----
def good(**kw):
    raw = {
        "intent": "refine",
        "detail_intent": "change",
        "set": [],
        "release": [],
        "semantic_query": "x",
        "clarify_question": "",
    }
    raw.update(kw)
    return raw


def test_parse_accepts_valid_marks():
    m = parse(
        good(
            set=[{"field": "genres_any", "op": "add", "value": ["코미디", "코미디"]}],
            release=[{"ref": "unspecified"}, {"field": "genres", "value": None}],
        )
    )
    assert m.sets == [Set("genres_any", "add", ["코미디"])] and m.releases == [Release(None), Release("genres", None)]


@pytest.mark.parametrize(
    "raw",
    [
        good(detail_intent="nope"),
        good(intent="x"),
        good(set=[{"field": "bad", "op": "add", "value": ["a"]}]),
        good(set=[{"field": "genres_any", "op": "merge", "value": ["a"]}]),
        good(set=[{"field": "genres_any", "op": "add", "value": "a"}]),
        good(set=[{"field": "media", "op": "replace", "value": ["a"]}]),
        good(set=[{"field": "media", "op": "replace"}]),
        good(release=[{"ref": "other"}]),
        good(release=[{"field": "bad", "value": None}]),
        good(release=[{"field": "genres_any"}]),
        good(set="x"),
        good(semantic_query=1),
    ],
)
def test_parse_rejects_format_errors(raw):
    with pytest.raises(SearchError) as error:
        parse(raw)
    assert error.value.status == 502


def test_F_explicit_release_of_a_target_that_is_not_stored_is_held():
    # 저장되지 않은 제목을 풀겠다는 말은 대상을 특정할 수 없어 보류한다(C·N에서는 무효 연산으로 무시)
    prev = {"genres_any": ["SF"], "exclude_titles": ["푸른 달", "검은 숲"]}
    m = marks("release", releases=[Release("exclude_titles", ["새벽의 항구"])])
    r = apply(prev, m, change_not_applied=True)
    assert r.outcome == "held" and r.hold_code == "CONDITION_TARGET_UNSPECIFIED" and r.conditions == prev
    r = apply(prev, m, notice_code="EXCLUDE_TITLE_UNSUPPORTED")
    assert r.outcome == "no_change" and r.ignored == ["RELEASE_ABSENT:exclude_titles"]  # C: 이전 조건 유지, 안내 반복


# ---- 값 검사는 적용 전에 ----
def test_invalid_replace_keeps_the_previous_value_and_leaves_no_change_mark():
    prev = {"genres_any": ["로맨스"], "media": "movie"}
    r = apply(prev, marks("change", sets=[Set("genres_any", "replace", ["없는 장르"])]))
    assert r.conditions["genres_any"] == ["로맨스"] and r.changes == {} and r.outcome == "no_change"
    assert r.ignored == ["INVALID_SET:genres_any"]


def test_partially_valid_list_keeps_only_the_allowed_values():
    r = apply({"genres_any": ["로맨스"]}, marks("change", sets=[Set("genres_any", "replace", ["코미디", "없는 장르"])]))
    assert r.conditions["genres_any"] == ["코미디"] and r.changes == {"changed": {"genres_any": ["코미디"]}}


@pytest.mark.parametrize(
    "item",
    [
        Set("media", "replace", "radio"),
        Set("rating_max", "replace", "99"),
        Set("release_year_max", "replace", 9999),  # 올해보다 큰 상한은 상한 없음이라 무효
        Set("runtime_max", "replace", 601),
        Set("country", "replace", ["한국"]),
        Set("scope_note", "replace", "season"),
    ],
)
def test_out_of_range_scalars_and_codes_are_ignored_before_applying(item):
    prev = {"media": "movie", "rating_max": "15", "runtime_max": 90, "country": ["KR"], "release_year_max": 2020}
    r = apply(prev, marks("change", sets=[item]))
    assert r.conditions == prev and r.changes == {} and r.ignored == [f"INVALID_SET:{item.field}"]


def test_invalid_set_with_a_valid_release_still_releases_only():
    prev = {"genres_any": ["로맨스"]}
    m = marks("change", sets=[Set("genres_any", "replace", ["없는 장르"])], releases=[Release("genres_any", None)])
    r = apply(prev, m)
    assert "genres_any" not in r.conditions and r.changes == {"released": {"genres_any": ["로맨스"]}}


# ---- 범위 조합 검사 ----
def test_a_released_bound_written_back_does_not_cancel_the_new_opposite_bound():
    # "최소 시간 제한은 풀고 최대 45분으로". 모델이 이전 하한(60)을 같은 값으로 덧붙여도
    # 새 상한이 무효가 되지 않는다. 하한은 풀리고 상한 45가 적용된다
    prev = {"runtime_min": 60, "runtime_max": 120}
    plain = apply(
        prev, marks("change", sets=[Set("runtime_max", "replace", 45)], releases=[Release("runtime_min", None)])
    )
    sets = [Set("runtime_max", "replace", 45), Set("runtime_min", "replace", 60)]
    copied = apply(prev, marks("change", sets=sets, releases=[Release("runtime_min", None)]))
    assert copied.conditions == plain.conditions == {"runtime_max": 45}
    assert copied.changes == plain.changes == {"released": {"runtime_min": 60}, "changed": {"runtime_max": 45}}
    assert copied.explicit == plain.explicit == {"runtime_max"} and copied.mark_errors == []


def test_marks_that_leave_a_value_as_it_was_leave_no_record():
    # 정산: 마지막 값이 손대기 전과 같으면 변경 기록·명시·보류가 없다(순서만 바꾼 목록, 풀었다가 다시 넣은 값)
    prev = {"genres_any": ["스릴러", "코미디"], "runtime_max": 90}
    cases = [
        marks("same_again", sets=[Set("genres_any", "replace", ["코미디", "스릴러"])]),
        marks("change", sets=[Set("genres_any", "add", ["코미디", "스릴러"])], releases=[Release("genres_any", None)]),
        marks("same_again", sets=[Set("runtime_max", "replace", 60), Set("runtime_max", "replace", 90)]),
    ]
    for case in cases:
        r = apply(prev, case)
        assert r.conditions == prev and r.changes == {} and r.explicit == set()
        assert r.outcome == "no_change" and r.mark_errors == []


def test_only_a_newly_excluded_genre_counts_as_excluded_by_this_sentence():
    # 손대기 전부터 제외였던 이름을 다시 적은 것은 이번 문장의 제외가 아니다. 새로 뺀 이름만
    # 화면 장르를 밀어낸다. 새로 시작은 이전 조건을 버리므로 같은 이름도 새로 정한 제외다
    prev = {"genres_any": ["코미디", "드라마"], "genres_none": ["코미디"]}
    copied = apply(prev, marks("same_again", sets=[Set("genres_none", "replace", ["코미디"])]))
    assert copied.conditions == prev and copied.changes == {} and copied.excluded == set()
    other = apply(prev, marks("change", sets=[Set("genres_none", "replace", ["코미디", "공포"])]))
    assert other.excluded == {"공포"} and other.conditions["genres_any"] == ["코미디", "드라마"]
    fresh = apply(prev, marks("restart", intent="recommend", sets=[Set("genres_none", "add", ["코미디"])]))
    assert fresh.excluded == {"코미디"} and fresh.conditions == {"genres_none": ["코미디"]}


def test_excluding_a_genre_that_was_included_only_releases_it():
    # 이전에 포함이던 장르를 제외에 더한 표시는 그 장르를 풀기만 한다(제외를 만들지 않는다). 실제 모델이 있던 장르를
    # 빼 달라는 말을 해제가 아니라 제외 추가로 적는다. 포함이 아니던 이름의 제외는 그대로다
    out = Set("genres_none", "add", ["서부"])
    for field in ("genres_any", "genres_all"):
        prev = {field: ["서부", "코미디"], "country": ["US"]}
        only = apply(prev, marks("change", sets=[out]))
        assert only.conditions == {field: ["코미디"], "country": ["US"]}
        assert only.changes == {"released": {field: ["서부"]}} and only.outcome == "applied"
        assert only.mark_errors == [] and only.explicit == set() and only.excluded == set()
        both = apply(prev, marks("change", sets=[out], releases=[Release(field, ["서부"])]))
        assert both.conditions == only.conditions and both.changes == only.changes
        assert "RELEASE_ABSENT" not in " ".join(both.ignored)
        whole = apply(prev, marks("change", sets=[out], releases=[Release(field, None)]))
        assert whole.conditions == {"country": ["US"]} and whole.changes == {"released": {field: ["서부", "코미디"]}}
    prev = {"genres_any": ["서부"], "genres_all": ["서부", "코미디"], "genres_none": ["공포"]}
    two = apply(prev, marks("change", sets=[Set("genres_none", "add", ["서부", "로맨스"])]))
    assert two.conditions == {"genres_all": ["코미디"], "genres_none": ["공포", "로맨스"]}
    assert two.changes == {
        "released": {"genres_any": ["서부"], "genres_all": ["서부"]},
        "added": {"genres_none": ["로맨스"]},
    }
    assert two.excluded == {"로맨스"}
    # 제외 목록을 통째로 바꾸는 표시에 포함이던 이름만 있으면 이전 제외를 그대로 둔다
    swapped = apply(prev, marks("change", sets=[Set("genres_none", "replace", ["서부"])]))
    assert swapped.conditions == {"genres_all": ["코미디"], "genres_none": ["공포"]}
    assert swapped.changes == {"released": {"genres_any": ["서부"], "genres_all": ["서부"]}}
    assert swapped.replaced == set() and swapped.explicit == set()
    # 더했다가 통째로 바꿔 사라진 이름은 이번 문장의 제외가 아니다: 포함을 건드리지 않는다
    gone = [Set("genres_none", "add", ["서부"]), Set("genres_none", "replace", ["공포", "로맨스"])]
    kept = apply(prev, marks("change", sets=gone))
    assert kept.conditions == {**prev, "genres_none": ["공포", "로맨스"]}
    # 손대기 전부터 포함과 제외에 함께 있던 이름은 여기서 고치지 않는다
    mixed = {"genres_any": ["서부"], "genres_none": ["서부"]}
    assert apply(mixed, marks("same_again", sets=[out])).conditions == mixed


def test_lifting_an_excluded_genre_leaves_every_other_mark_as_it_is():
    # 장르 표시를 다듬는 일이 0분·false 같은 정상 값을 버리지 않는다
    prev = {"genres_any": ["코미디"], "runtime_max": 95, "kids_safe": True, "country": ["KR"]}
    for extra, key, value in (
        (Set("runtime_max", "replace", 0), "runtime_max", 0),
        (Set("kids_safe", "replace", False), "kids_safe", False),
        (Set("country", "replace", ["JP"]), "country", ["JP"]),
    ):
        plain = apply(prev, marks("change", sets=[extra]))
        assert plain.conditions[key] == value
        with_out = apply(prev, marks("change", sets=[extra, Set("genres_none", "add", ["코미디"])]))
        assert with_out.conditions == {k: v for k, v in plain.conditions.items() if k != "genres_any"}
        assert with_out.explicit == plain.explicit and with_out.mark_errors == []


def test_same_again_that_excludes_an_included_genre_is_held():
    # 같은 조건이라면서 포함이던 장르를 제외로 적은 표시는 조건을 바꾸는 표시다. 풀지 않고 보류한다
    prev = {"genres_any": ["코미디", "스릴러"]}
    held = apply(prev, marks("same_again", sets=[Set("genres_none", "add", ["스릴러"])]))
    assert held.mark_errors == ["DETAIL_STRUCTURE"] and held.conditions == prev and held.outcome == "held"
    for detail in ("change", "release"):
        releases = [Release("genres_any", ["스릴러"])] if detail == "release" else []
        done = apply(prev, marks(detail, sets=[Set("genres_none", "add", ["스릴러"])], releases=releases))
        assert done.mark_errors == [] and done.conditions == {"genres_any": ["코미디"]}


def test_an_included_list_copied_beside_the_exclusion_is_not_a_condition_of_this_sentence():
    # 풀고 남은 이전 포함 목록을 그대로 옮겨 적은 표시는 적지 않은 것과 같다(명시 판정·값 전체 교체 없음).
    # 남은 값과 다른 목록으로 바꾸는 것은 실제 교체다
    prev = {"genres_any": ["코미디", "스릴러", "드라마"]}
    out = Set("genres_none", "add", ["코미디"])
    only = apply(prev, marks("change", sets=[out]))
    assert only.conditions == {"genres_any": ["스릴러", "드라마"]} and only.explicit == set() and only.replaced == set()
    for copied in (
        Set("genres_any", "replace", ["스릴러", "드라마"]),
        Set("genres_any", "replace", ["드라마", "코미디", "스릴러"]),
        Set("genres_any", "add", ["스릴러"]),
    ):
        same = apply(prev, marks("change", sets=[out, copied]))
        assert same.conditions == only.conditions and same.changes == only.changes
        assert same.explicit == set() and same.replaced == set()
    real = apply(prev, marks("change", sets=[out, Set("genres_any", "replace", ["스릴러"])]))
    assert real.conditions == {"genres_any": ["스릴러"]}
    assert real.explicit == {"genres_any"} and real.replaced == {"genres_any"}


def test_the_last_replacement_of_the_exclusion_still_covers_the_marks_before_it():
    # 제외를 통째로 바꾼 마지막 표시가 앞선 표시를 덮는다. 풀 이름을 빼고 새로 빼는 이름이 없으면 이전
    # 제외를 그대로 둔다(앞선 표시가 되살아나지도, 이전 제외가 사라지지도 않는다)
    prev = {"genres_any": ["스릴러"], "genres_none": ["공포"]}
    last = Set("genres_none", "replace", ["스릴러"])
    alone = apply(prev, marks("change", sets=[last]))
    assert alone.conditions == {"genres_none": ["공포"]} and alone.changes == {"released": {"genres_any": ["스릴러"]}}
    for first in (Set("genres_none", "add", ["코미디"]), Set("genres_none", "replace", ["코미디"])):
        both = apply(prev, marks("change", sets=[first, last]))
        assert both.conditions == alone.conditions and both.changes == alone.changes
    mixed = apply(prev, marks("change", sets=[Set("genres_none", "replace", ["스릴러", "로맨스"])]))
    assert mixed.conditions == {"genres_none": ["로맨스"]} and mixed.replaced == {"genres_none"}
    more = apply(
        prev, marks("change", sets=[Set("genres_none", "add", ["코미디"]), Set("genres_none", "add", ["스릴러"])])
    )
    assert more.conditions == {"genres_none": ["공포", "코미디"]}
    assert more.changes == {"released": {"genres_any": ["스릴러"]}, "added": {"genres_none": ["코미디"]}}


def test_later_marks_on_the_included_list_are_applied_in_order_before_the_copy_check():
    # 옮겨 적은 목록인지는 표시를 차례로 적용한 마지막 값으로 본다. 앞선 표시가
    # 바꾼 목록 위에 온 뒤 표시가 사라지지 않는다
    prev = {"genres_any": ["코미디", "스릴러"]}
    out = Set("genres_none", "add", ["코미디"])
    named = [Release("genres_any", ["코미디"])]
    for later, final in (
        (Set("genres_any", "replace", ["스릴러"]), ["스릴러"]),
        (Set("genres_any", "add", ["스릴러"]), ["공포", "스릴러"]),
    ):
        sets = [Set("genres_any", "replace", ["공포"]), later]
        got = apply(prev, marks("change", sets=[out, *sets]))
        want = apply(prev, marks("change", sets=sets, releases=named))  # 모델이 해제로 적었을 때
        assert got.conditions == want.conditions == {"genres_any": final}
        assert got.mark_errors == [] and "genres_none" not in got.conditions


def test_the_exclusion_marks_are_read_after_the_releases_and_keep_a_real_replacement():
    # 제외를 풀고 다시 적은 이름은 이번 문장의 제외다. 풀 이름 말고 다른 이름이 남는 교체는 실제 교체다
    prev = {"genres_any": ["코미디", "스릴러"], "genres_none": ["공포", "애니메이션"]}
    freed = apply(
        prev,
        marks("change", sets=[Set("genres_none", "add", ["공포", "코미디"])], releases=[Release("genres_none", None)]),
    )
    assert freed.conditions == {"genres_any": ["스릴러"], "genres_none": ["공포"]}
    swapped = apply(prev, marks("change", sets=[Set("genres_none", "replace", ["공포", "코미디"])]))
    assert swapped.conditions == {"genres_any": ["스릴러"], "genres_none": ["공포"]}
    assert swapped.changes == {"released": {"genres_any": ["코미디"]}, "changed": {"genres_none": ["공포"]}}
    # 풀 이름만 담은 교체는 이전 제외를 그대로 둔다. 제외를 풀라는 표시가 함께 있으면 풀린 그대로다
    only = apply(prev, marks("change", sets=[Set("genres_none", "replace", ["코미디"])]))
    assert only.conditions == {"genres_any": ["스릴러"], "genres_none": ["공포", "애니메이션"]}
    gone = apply(
        prev, marks("change", sets=[Set("genres_none", "add", ["코미디"])], releases=[Release("genres_none", None)])
    )
    assert gone.conditions == {"genres_any": ["스릴러"]}


def test_an_excluded_genre_held_by_the_sentence_and_the_screen_is_released_from_both():
    # 문장으로 정한 포함과 화면에서 고른 장르에 같은 이름이 있으면 둘 다 푼다. 화면에만 있는 이름의
    # 제외는 그대로 제외다(`excluded`가 화면의 같은 장르를 밀어낸다)
    prev = {"genres_any": ["코미디", "스릴러"], "selected_genres": ["코미디", "드라마"]}
    both = apply(prev, marks("change", sets=[Set("genres_none", "add", ["코미디"])]))
    assert both.conditions == {"genres_any": ["스릴러"], "selected_genres": ["드라마"]}
    assert both.changes == {"released": {"genres_any": ["코미디"], "selected_genres": ["코미디"]}}
    assert both.excluded == set()
    screen = apply(prev, marks("change", sets=[Set("genres_none", "add", ["드라마"])]))
    assert screen.conditions["genres_none"] == ["드라마"] and screen.excluded == {"드라마"}
    assert screen.conditions["genres_any"] == ["코미디", "스릴러"]


def test_a_copied_inclusion_does_not_block_the_release_of_an_excluded_genre():
    # 손대기 전부터 포함이던 이름을 다시 적은 것은 이번 문장의 포함이 아니다. 제외로 적힌 그 이름은
    # 포함에서 풀린다(적지 않은 것과 조건·변경 기록이 같다). 새로 더한 포함과 목록의 나머지는 남는다
    out = Set("genres_none", "add", ["코미디"])
    prev = {"genres_all": ["코미디"]}
    only = apply(prev, marks("change", sets=[out]))
    assert only.conditions == {} and only.changes == {"released": {"genres_all": ["코미디"]}}
    for copy_op in ("add", "replace"):
        copied = apply(prev, marks("change", sets=[out, Set("genres_all", copy_op, ["코미디"])]))
        assert copied.conditions == only.conditions and copied.changes == only.changes
        assert copied.mark_errors == [] and copied.explicit == only.explicit
    again = [out, Set("genres_all", "add", ["코미디"])]
    freed = apply(prev, marks("change", sets=again, releases=[Release("genres_all", None)]))
    assert freed.conditions == only.conditions and freed.changes == only.changes
    prev = {"genres_any": ["코미디", "드라마"]}
    part = apply(prev, marks("change", sets=[out, Set("genres_any", "replace", ["코미디", "스릴러"])]))
    assert part.conditions == {"genres_any": ["스릴러"]}
    assert part.changes["changed"] == {"genres_any": ["스릴러"]} and "genres_any" not in part.changes.get("added", {})
    new_in = apply({"genres_any": ["드라마"]}, marks("change", sets=[out, Set("genres_any", "add", ["코미디"])]))
    # 포함이 아니던 이름을 이번 문장이 포함과 제외에 함께 적은 것은 그대로 둔다
    assert new_in.conditions == {"genres_any": ["드라마", "코미디"], "genres_none": ["코미디"]}


def test_a_bound_changed_and_put_back_does_not_count_as_set_for_the_range_check():
    # 이전 60~120분에 최대 45분을 정하면 하한이 밀린다. 같은 응답이 하한을 70으로 바꿨다가 60으로
    # 되돌려도 하한은 이번 문장이 정한 경계가 아니다(둘 다 무효로 하고 60~120분을 지키지 않는다)
    prev = {"runtime_min": 60, "runtime_max": 120}
    only = apply(prev, marks("change", sets=[Set("runtime_max", "replace", 45)]))
    sets = [Set("runtime_max", "replace", 45), Set("runtime_min", "replace", 70), Set("runtime_min", "replace", 60)]
    back = apply(prev, marks("change", sets=sets))
    assert back.conditions == only.conditions == {"runtime_max": 45}
    assert back.changes == only.changes == {"released": {"runtime_min": 60}, "changed": {"runtime_max": 45}}
    assert back.explicit == only.explicit == {"runtime_max"} and back.mark_errors == []


@pytest.mark.parametrize(
    ("stem", "prev", "item"),
    [
        ("release_year", {"release_year_min": 2010}, Set("release_year_max", "replace", 2000)),
        ("release_year", {"release_year_max": 2000}, Set("release_year_min", "replace", 2010)),
        ("runtime", {"runtime_min": 90}, Set("runtime_max", "replace", 60)),
        ("seasons", {"seasons_min": 3}, Set("seasons_max", "replace", 2)),
        ("episodes", {"episodes_max": 8}, Set("episodes_min", "replace", 12)),
    ],
)
def test_a_bound_said_now_wins_over_the_conflicting_previous_bound(stem, prev, item):
    # 현재 문장이 이전 조건보다 우선한다. 이번에 정한 경계와 부딪치는 반대쪽 이전 경계를 푼다(값을 조용히 버리지 않는다)
    r = apply({"media": "series", **prev}, marks("change", sets=[item]))
    ((other, old),) = prev.items()
    assert r.conditions == {"media": "series", item.field: item.value}
    assert r.changes == {"released": {other: old}, "added": {item.field: item.value}} and r.outcome == "applied"
    assert item.field in r.explicit and f"RANGE_OTHER_BOUND_RELEASED:{stem}" in r.ignored


def test_both_bounds_set_in_one_sentence_inverted_are_both_ignored_and_the_previous_range_stays():
    prev = {"release_year_min": 2010, "release_year_max": 2020}
    m = marks("change", sets=[Set("release_year_min", "replace", 2005), Set("release_year_max", "replace", 2000)])
    r = apply(prev, m)
    assert r.conditions == prev and r.changes == {} and not r.explicit


def test_a_valid_range_change_still_applies_and_equal_bounds_are_allowed():
    r = apply({"release_year_min": 2010}, marks("change", sets=[Set("release_year_max", "replace", 2010)]))
    assert r.conditions == {"release_year_min": 2010, "release_year_max": 2010}
    assert r.changes == {"added": {"release_year_max": 2010}}


def test_a_previously_inverted_range_is_not_blamed_on_an_unrelated_set():
    prev = {"runtime_min": 120, "runtime_max": 60, "media": "series"}
    r = apply(prev, marks("change", sets=[Set("media", "replace", "variety")]))
    assert r.conditions["media"] == "variety" and r.changes == {"changed": {"media": "variety"}}
    assert not [x for x in r.ignored if x.startswith("INVALID_RANGE")]


def test_zero_is_a_value_and_false_is_not():
    flat = flatten_previous({"runtime_min": 0, "runtime_max": 0, "kids_safe": False, "media": "", "rating_max": None})
    assert flat == {"runtime_min": 0, "runtime_max": 0}


def test_replaced_lists_only_the_valid_replace_sets():
    marks = Marks(
        "refine",
        "change",
        sets=[
            Set("genres_any", "replace", ["없는장르"]),
            Set("genres_none", "replace", ["공포"]),
            Set("people", "add", ["배우 가영"]),
            Set("runtime_min", "replace", 120),
            Set("runtime_max", "replace", 60),
        ],
    )
    result = apply({"genres_any": ["코미디"]}, marks)
    assert result.replaced == {"genres_none"} and result.explicit == {"genres_none", "people"}
    assert "INVALID_SET:genres_any" in result.ignored and "INVALID_RANGE:runtime" in result.ignored


def test_a_release_only_field_is_released_like_a_list_and_cannot_be_set():
    previous = {"selected_genres": ["코미디", "드라마"], "genres_any": ["코미디"]}
    result = apply(previous, Marks("refine", "release", releases=[Release("selected_genres", ["코미디"])]))
    assert result.conditions == {"selected_genres": ["드라마"], "genres_any": ["코미디"]}
    assert result.changes == {"released": {"selected_genres": ["코미디"]}}
    whole = apply(previous, Marks("refine", "release", releases=[Release("selected_genres")]))
    assert whole.conditions == {"genres_any": ["코미디"]}
    # 장르 필터 묶음(genres)에는 들지 않는다. 묶음의 해제를 화면 장르에 적용하는 것은 부르는 쪽이 정한다
    group = apply(previous, Marks("refine", "release", releases=[Release("genres")]))
    assert group.conditions == {"selected_genres": ["코미디", "드라마"]}
    with pytest.raises(SearchError):
        parse(
            {
                "intent": "refine",
                "detail_intent": "change",
                "set": [{"field": "selected_genres", "op": "add", "value": ["코미디"]}],
                "release": [],
                "semantic_query": "",
                "clarify_question": "",
            }
        )
