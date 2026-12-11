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
    fit_reason,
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


def test_reason_cap_is_60_characters_with_spaces():
    """팀 결정: 추천 이유는 공백 포함 최대 60자다. 공백도 한 글자로 센다(줄바꿈·연속 공백은 한 칸으로 정리한 뒤)."""
    assert REASON_MAX == 60
    edge = "가 " * 29 + "나다"  # 공백 29칸 포함 60자
    over = edge + "라"  # 61자
    assert (len(edge), len(over)) == (60, 61)
    assert len(validate_generation([raw("movie:1", reason=edge)], make_set(), set()).picks) == 1
    dropped = validate_generation([raw("movie:1", reason=over)], make_set(), set())
    assert dropped.dropped == {"movie:1": "REASON_TOO_LONG"}
    assert len(validate_generation([raw("movie:1", reason=edge.replace(" ", "\n  "))], make_set(), set()).picks) == 1
    c = make_candidate(2)
    assert accept_backfill(answer(reason=edge), c) is not None
    assert accept_backfill(answer(reason=over), c) is None


def test_reason_over_60_keeps_only_the_leading_sentences_that_fit():
    """60자를 넘으면 글자 수로 자르지 않고, 앞에서부터 완결된 문장을 60자 안에 드는 데까지만 남긴다."""
    first = "가" * 44 + "해요."  # 47자
    second = "나" * 20 + "요."  # 22자
    assert fit_reason(f"{first} {second}") == first  # 70자 → 첫 문장만
    short = "다" * 10 + "요."  # 12자
    assert fit_reason(f"{short} {short} {second} {second}") == f"{short} {short} {second}"  # 48자까지
    assert fit_reason("가" * 59 + "요. 나요.") is None  # 첫 문장(61자)부터 넘으면 규칙 위반
    assert fit_reason("가" * 30 + "요.\n" + "나" * 30 + "요.") == "가" * 30 + "요."  # 줄바꿈도 문장 경계 공백
    assert fit_reason("평점 3.5점이 " + "가" * 60) is None  # 공백 없는 점은 문장 끝이 아니다
    assert fit_reason("  ") == "" and fit_reason("가요. " + "나" * 10) == "가요. " + "나" * 10
    picked = validate_generation([raw("movie:1", reason=f"{first} {second}")], make_set(), set())
    assert picked.picks[0].reason == first and picked.dropped == {}
    assert accept_backfill(answer(reason=f"{first} {second}"), make_candidate(2)).reason == first
    long_first = validate_generation([raw("movie:1", reason="가" * 59 + "요. 나요.")], make_set(), set())
    assert long_first.dropped == {"movie:1": "REASON_TOO_LONG"}


def test_reason_sentence_boundary_is_only_a_safe_korean_sentence_end():
    """Codex F-LEN-004: 영문 약어·숫자 점에서 자르지 않고, 공백 없이 이어진 한국어 문장은 나눈다."""
    mr = "짧은 별명인 Mr. Kim이 " + "가" * 50 + "해요."  # 한 문장(영문 뒤 마침표는 경계 아님)
    assert len(mr) > 60 and fit_reason(mr) is None
    first = "가" * 30 + "좋아요."  # 34자
    assert fit_reason(first + "서로를 " + "나" * 30 + "봐요.") == first  # 공백 없이 이어진 다음 문장
    assert fit_reason("가" * 30 + "요!! " + "나" * 30 + "요.") == "가" * 30 + "요!!"  # 느낌표 여러 개
    assert fit_reason("평점 3.5점이 높고 " + "가" * 50 + "요.") is None  # 숫자 소수점은 경계가 아니다
    assert fit_reason("Great movie. " + "가" * 60 + "요.") is None  # 영문으로 끝난 문장은 나누지 않는다


def test_reason_with_quotes_over_60_is_never_trimmed():
    """Codex F-LEN-004: 인용이 있으면 문장 끝을 안전하게 가릴 수 없어 앞 문장만 남기지 않는다(60자 안이면 그대로)."""
    cases = [
        "주인공은 “이제야 마음이 편해졌어요.”라고 말하며 " + "가" * 30 + "해요.",
        "주인공은 “같이 갈까요?” 하고 물으며 " + "가" * 40 + "해요.",
        "주인공이 “혼자서는 어렵겠어요. 그래도 " + "가" * 30 + "”라고 다짐해요.",
        "“" + "가" * 30 + "좋아요.” " + "나" * 30 + "봐요.",
        "「" + "가" * 30 + "좋아요.」 " + "나" * 30 + "봐요.",
    ]
    for text in cases:
        assert len(text) > 60 and fit_reason(text) is None, text
    assert fit_reason("주인공이 “괜찮아요.”라고 말해요.") == "주인공이 “괜찮아요.”라고 말해요."  # 60자 안
    assert fit_reason("가" * 30 + "좋아요.서로를 " + "나" * 30 + "봐요.") == "가" * 30 + "좋아요."


def test_reason_with_brackets_over_60_is_never_trimmed():
    """PR #106 리뷰: 괄호 안의 마침표에서 잘리면 닫는 괄호가 빠진다. 괄호가 있으면 앞 문장만 남기지 않는다."""
    cases = [
        "이 작품은 주인공(" + "가" * 20 + "요. 그는 " + "가" * 10 + ")가 성장하는 과정이 좋아요. " + "나" * 20 + "요.",
        "이 작품은 [" + "가" * 20 + "요. " + "나" * 10 + "] 덕분에 좋아요. " + "다" * 30 + "요.",
        "이 작품은 《" + "가" * 20 + "요. " + "나" * 10 + "》를 닮았어요. " + "다" * 30 + "요.",
        "이 작품은 （" + "가" * 20 + "요. " + "나" * 10 + "）가 좋아요. " + "다" * 30 + "요.",
    ]
    for text in cases:
        assert len(text) > 60 and fit_reason(text) is None, text
    assert fit_reason("주인공(이씨)이 성장해요.") == "주인공(이씨)이 성장해요."  # 60자 안이면 그대로
    first = "가" * 30 + "좋아요."
    assert fit_reason(f"{first} " + "나" * 30 + "봐요.") == first  # 괄호가 없으면 지금처럼 앞 문장만


def test_length_counts_come_from_what_validation_actually_did():
    """Codex F-LEN-005: 로그 숫자는 검증이 실제로 처리한 결과다. 같은 키의 중복·다른 사유로 버린 항목은 세지 않는다."""
    long_two = "가" * 40 + "해요. " + "나" * 30 + "요."  # 앞 문장만 남길 수 있는 72자
    dup = validate_generation([raw("movie:1"), raw("movie:1", reason=long_two)], make_set(), set())
    assert (dup.trimmed, dup.too_long) == (0, 0)  # 짧은 첫 항목을 쓰고 긴 중복은 무시
    slot = validate_generation([raw("movie:1", "famous", reason=long_two), raw("movie:1")], make_set(), set())
    assert len(slot.picks) == 1 and (slot.trimmed, slot.too_long) == (0, 0)  # 칸 불일치로 버린 긴 항목
    real = validate_generation(
        [raw("movie:1", reason=long_two), raw("movie:2", reason="가" * 70 + "요.")], make_set(), set()
    )
    assert (real.trimmed, real.too_long) == (1, 1)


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
