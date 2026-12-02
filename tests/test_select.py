"""생성 결과 검증·안전 대체(M5)·보충 후보 선정 시험 (이슈 #39, PR 3a)."""

import pytest

from app.candidates import CandidateSet
from app.generate import BackfillAnswer, RawPick
from app.messages import FALLBACK_REASON
from app.select import (
    REASON_MAX,
    accept_backfill,
    backfill_candidates,
    fallback_picks,
    ranked,
    tidy_text,
    validate_generation,
)
from tests.fakes import content_id, make_candidate, make_set, make_tv


def raw(key: str, slot: str = "relevance", reason: str = "잔잔해서 좋아요.") -> RawPick:
    return RawPick(key, slot, reason)


def keys(validation) -> list[str]:
    return [p.candidate.content_key for p in validation.picks]


def test_three_valid_picks_pass_unchanged():
    result = validate_generation([raw("movie:1"), raw("movie:2"), raw("movie:11", "famous")], make_set(), set())
    assert keys(result) == ["movie:1", "movie:2", "movie:11"] and result.dropped == {}


def test_three_relevance_picks_are_fine_when_no_famous_fits():
    # 맞는 유명작이 없으면 관련도 후보로 채우는 것이 정상이다("관련도 2 + 유명작 1"이 아니어도 정상)
    result = validate_generation([raw("movie:1"), raw("movie:2"), raw("movie:3")], make_set(), set())
    assert keys(result) == ["movie:1", "movie:2", "movie:3"]


@pytest.mark.parametrize(
    ("pick", "reason"),
    [
        (raw("movie:999"), "NOT_CANDIDATE"),  # 후보 밖(지어낸 키)
        (raw("movie:11", "relevance"), "SLOT_MISMATCH"),  # 유명작 후보를 관련도 칸으로 표시
        (raw("movie:1", "famous"), "SLOT_MISMATCH"),
        (raw("movie:1", reason="   "), "REASON_EMPTY"),
    ],
)
def test_each_rule_violation_drops_only_that_pick(pick, reason):
    result = validate_generation([pick, raw("movie:2")], make_set(), set())
    assert keys(result) == ["movie:2"] and result.dropped == {pick.content_key: reason}


def test_duplicate_pick_keeps_the_first():
    result = validate_generation(
        [raw("movie:1"), raw("movie:1", reason="다른 이유예요."), raw("movie:2")], make_set(), set()
    )
    assert keys(result) == ["movie:1", "movie:2"] and result.picks[0].reason == "잔잔해서 좋아요."
    assert result.dropped == {"movie:1": "DUPLICATE"}


def test_second_famous_is_removed_but_the_first_stays():
    result = validate_generation(
        [raw("movie:11", "famous"), raw("movie:12", "famous"), raw("movie:1")], make_set(), set()
    )
    assert keys(result) == ["movie:11", "movie:1"] and result.dropped == {"movie:12": "SECOND_FAMOUS"}


def test_same_movie_collection_keeps_one():
    candidates = CandidateSet(
        relevance=[make_candidate(1, collection_id=5), make_candidate(2, collection_id=5), make_candidate(3)],
        famous=[],
    )
    result = validate_generation([raw("movie:1"), raw("movie:2"), raw("movie:3")], candidates, set())
    assert keys(result) == ["movie:1", "movie:3"] and result.dropped == {"movie:2": "SAME_COLLECTION"}


def test_excluded_work_is_never_kept():
    result = validate_generation([raw("movie:1"), raw("movie:2")], make_set(), {content_id(1)})
    assert keys(result) == ["movie:2"] and result.dropped == {"movie:1": "EXCLUDED"}


def test_fourth_pick_is_cut():
    result = validate_generation([raw(f"movie:{n}") for n in (1, 2, 3, 4)], make_set(), set())
    assert keys(result) == ["movie:1", "movie:2", "movie:3"] and result.dropped == {"movie:4": "OVER_LIMIT"}


def test_picks_no_longer_carry_evidence():
    """evidence는 계약에서 뺐다(이슈 #76). 근거 이름 때문에 작품을 빼는 규칙(EVIDENCE_UNSUPPORTED)도 없다."""
    result = validate_generation([raw("tv:1")], CandidateSet(relevance=[make_tv(1)], famous=[]), set())
    assert keys(result) == ["tv:1"] and result.dropped == {}
    assert not hasattr(result.picks[0], "evidence")


def test_has_card_info_counts_any_shown_field_and_ignores_tv_runtime():
    bare = dict(overview=None, tags=[], situations=[], genres=[], runtime_minutes=None, cast=[], crew=None)
    assert not make_candidate(1, **bare).has_card_info()
    assert not make_candidate(1, **{**bare, "overview": "   "}).has_card_info()  # 공백뿐인 줄거리는 정보가 아니다
    for field, value in (("overview", "줄거리"), ("tags", ["t"]), ("situations", ["s"]), ("genres", ["g"])):
        assert make_candidate(1, **{**bare, field: value}).has_card_info()
    assert make_candidate(1, **{**bare, "runtime_minutes": 100}).has_card_info()
    assert make_candidate(1, **{**bare, "cast": ["배우"]}).has_card_info()
    assert make_candidate(1, **{**bare, "crew": "감독"}).has_card_info()
    assert not make_tv(2, **{**bare, "runtime_minutes": 45}).has_card_info()  # TV 러닝타임은 정보로 세지 않는다


def test_ranked_is_by_score_and_stable():
    a, b, c = make_candidate(1, score=0.5), make_candidate(2, score=0.9), make_candidate(3, score=0.5)
    assert [x.content_key for x in ranked([a, b, c])] == ["movie:2", "movie:1", "movie:3"]


# --- 보충 후보 선정(D54) ---


def picks_of(candidates: CandidateSet, *picks: RawPick):
    return validate_generation(list(picks), candidates, set()).picks


def chosen(candidates, kept, skipped=(), excluded=(), count=1):
    return [c.content_key for c in backfill_candidates(candidates, kept, set(skipped), set(excluded), count)]


def test_backfill_candidates_are_the_next_relevance_by_rank():
    candidates = make_set()
    kept = picks_of(candidates, raw("movie:1"), raw("movie:11", "famous"))
    assert chosen(candidates, kept) == ["movie:2"]
    assert chosen(candidates, kept, count=2) == ["movie:2", "movie:3"]  # 빈 칸 수만큼 한 번에 정한다


def test_backfill_skips_taken_dropped_excluded_and_same_collection():
    candidates = CandidateSet(
        relevance=[make_candidate(n, collection_id=9 if n in (1, 2) else None) for n in range(1, 8)],
        famous=[],
    )
    kept = picks_of(candidates, raw("movie:1"))
    assert chosen(candidates, kept, {"movie:3"}, {content_id(4)}) == ["movie:5"]
    # movie:2는 movie:1과 같은 collection이라 건너뛴다. movie:3은 빠진 작품, movie:4는 제외 목록
    assert chosen(candidates, kept, {"movie:3", "movie:5", "movie:6"}, {content_id(4)}) == ["movie:7"]


def test_candidates_chosen_together_never_share_a_collection():
    candidates = CandidateSet(
        relevance=[
            make_candidate(1),
            make_candidate(2, collection_id=5),
            make_candidate(3, collection_id=5),
            make_candidate(4),
        ],
        famous=[],
    )
    kept = picks_of(candidates, raw("movie:1"))
    assert chosen(candidates, kept, count=2) == ["movie:2", "movie:4"]


def test_backfill_never_uses_famous_candidates_and_stops_when_exhausted():
    candidates = make_set(relevance=1, famous=3)
    kept = picks_of(candidates, raw("movie:1"))
    assert chosen(candidates, kept, count=2) == []
    two = make_set(relevance=2, famous=0)
    assert chosen(two, picks_of(two, raw("movie:1")), count=2) == ["movie:2"]  # 후보가 모자라면 있는 만큼만


def test_backfill_skips_candidates_without_any_card_info():
    empty = make_candidate(
        2, overview=None, tags=[], situations=[], genres=[], runtime_minutes=None, cast=[], crew=None
    )
    candidates = CandidateSet(relevance=[make_candidate(1), empty, make_candidate(3)], famous=[])
    kept = picks_of(candidates, raw("movie:1"))
    assert chosen(candidates, kept) == ["movie:3"]


def answer(key="movie:2", **changes) -> BackfillAnswer:
    return BackfillAnswer(**{"content_key": key, "suitable": True, "reason": "맞아요.", **changes})


def test_accept_backfill_only_for_suitable_answers_with_a_reason():
    c = make_candidate(2)
    accepted = accept_backfill(answer(), c)
    assert accepted.reason == "맞아요." and accepted.fixed is False
    assert accept_backfill(answer(suitable=False), c) is None  # AI가 요청에 맞지 않는다고 답함 = 거절
    assert accept_backfill(answer(reason=" "), c) is None
    assert accept_backfill(answer(reason="가" * (REASON_MAX + 1)), c) is None
    assert accept_backfill(answer("tv:3"), make_tv(3)).reason == "맞아요."  # TV도 근거 이름 없이 받는다
    assert accept_backfill(None, c) is None  # 항목이 없음
    assert accept_backfill(answer("movie:9"), c) is None  # 다른 작품의 항목


# --- 안전 대체(M5) ---


def test_fallback_is_two_relevance_plus_one_famous_by_score_with_fixed_reason():
    picks = fallback_picks(make_set(), set())
    assert [p.candidate.content_key for p in picks] == ["movie:1", "movie:2", "movie:11"]
    assert all(p.fixed and p.reason == FALLBACK_REASON for p in picks)


def test_fallback_orders_by_score_not_input_order():
    candidates = CandidateSet(
        relevance=[make_candidate(1, score=0.1), make_candidate(2, score=0.9), make_candidate(3, score=0.5)],
        famous=[make_candidate(11, "famous", score=0.2), make_candidate(12, "famous", score=0.8)],
    )
    assert [p.candidate.content_key for p in fallback_picks(candidates, set())] == ["movie:2", "movie:3", "movie:12"]


def test_fallback_uses_next_relevance_when_no_famous_fits():
    picks = fallback_picks(make_set(famous=0), set())
    assert [p.candidate.content_key for p in picks] == ["movie:1", "movie:2", "movie:3"]
    # 유명작이 전부 제외 목록에 있어도 같다
    picks = fallback_picks(make_set(), {content_id(n) for n in range(11, 16)})
    assert [p.candidate.content_key for p in picks] == ["movie:1", "movie:2", "movie:3"]


def test_fallback_candidates_pass_the_same_checks():
    candidates = CandidateSet(
        relevance=[
            make_candidate(1, collection_id=5),
            make_candidate(2, collection_id=5),
            make_candidate(3),
            make_candidate(4),
        ],
        famous=[make_candidate(11, "famous", collection_id=5), make_candidate(12, "famous")],
    )
    picks = fallback_picks(candidates, {content_id(3)})
    # movie:2는 같은 collection, movie:3은 제외 목록, movie:11은 같은 collection
    assert [p.candidate.content_key for p in picks] == ["movie:1", "movie:4", "movie:12"]


def test_fallback_gives_fewer_than_three_when_candidates_run_out():
    assert [p.candidate.content_key for p in fallback_picks(make_set(relevance=1, famous=0), set())] == ["movie:1"]
    assert fallback_picks(make_set(relevance=0, famous=0), set()) == []


def test_fallback_skips_candidates_without_any_card_info():
    """정보가 하나도 없는 작품은 대체 추천에 넣지 않는다. 예전 근거 필드 검사가 하던 일을 그대로 남긴다(이슈 #76)."""
    bare = make_candidate(1, overview=None, tags=[], situations=[], genres=[], runtime_minutes=None, cast=[], crew=None)
    only_overview = make_candidate(2, genres=[], tags=[], situations=[], runtime_minutes=None, cast=[], crew=None)
    bare_tv = make_tv(4, overview=None, tags=[], situations=[], genres=[], runtime_minutes=45, cast=[], crew=None)
    candidates = CandidateSet(relevance=[bare, only_overview, bare_tv, make_candidate(3)], famous=[])
    picks = fallback_picks(candidates, set())
    assert [p.candidate.content_key for p in picks] == ["movie:2", "movie:3"]


def test_reason_is_flattened_and_capped_not_truncated():
    assert tidy_text("a\n\n b\t\x00c ") == "a b c"
    ok = validate_generation([raw("movie:1", reason="가나\n다라")], make_set(), set())
    assert ok.picks[0].reason == "가나 다라"
    over = validate_generation([raw("movie:1", reason="가" * (REASON_MAX + 1))], make_set(), set())
    assert over.picks == [] and over.dropped == {"movie:1": "REASON_TOO_LONG"}  # 자르지 않고 거절
    edge = validate_generation([raw("movie:1", reason="가" * REASON_MAX)], make_set(), set())
    assert len(edge.picks) == 1


def test_backfill_reason_is_flattened_and_capped_too():
    c = make_candidate(2)
    assert accept_backfill(answer(reason="가\n나"), c).reason == "가 나"
    assert accept_backfill(answer(reason="가" * (REASON_MAX + 1)), c) is None


def test_fallback_adds_at_most_one_famous_even_when_relevance_is_short():
    # 관련도가 모자라도 유명작으로 채우지 않는다(정본: 관련도 2 + 유명작 1)
    short = fallback_picks(make_set(relevance=1, famous=3), set())
    assert [p.candidate.content_key for p in short] == ["movie:1", "movie:2"] and [p.candidate.slot for p in short] == [
        "relevance",
        "famous",
    ]
    none = fallback_picks(make_set(relevance=0, famous=3), set())
    assert [p.candidate.slot for p in none] == ["famous"]  # 관련도가 없어도 유명작은 1편뿐


def test_fallback_with_relevance_removed_by_checks_still_caps_famous():
    candidates = CandidateSet(
        relevance=[make_candidate(1, collection_id=5), make_candidate(2, collection_id=5), make_candidate(3)],
        famous=[make_candidate(11, "famous"), make_candidate(12, "famous"), make_candidate(13, "famous")],
    )
    picks = fallback_picks(candidates, {content_id(3)})  # movie:2는 같은 collection, movie:3은 제외 목록
    assert [p.candidate.content_key for p in picks] == ["movie:1", "movie:11"]


def test_fallback_is_two_relevance_one_famous_and_three_relevance_when_no_famous():
    assert [p.candidate.slot for p in fallback_picks(make_set(), set())] == ["relevance", "relevance", "famous"]
    assert [p.candidate.slot for p in fallback_picks(make_set(famous=0), set())] == ["relevance"] * 3
