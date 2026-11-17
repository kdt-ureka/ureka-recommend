"""제외 목록 계산(docs#55)."""

from app.conditions import exclusion_ids

A, B, C = "a", "b", "c"


def test_watched_ids_are_used_only_when_final_value_is_true():
    assert exclusion_ids([A], [B], {"excludeWatched": True}) == [A, B]
    assert exclusion_ids([A], [B], {"excludeWatched": False}) == [A]
    assert exclusion_ids([A], [B], {}) == [A]


def test_overlap_is_kept_once_and_order_is_confirmed_then_watched():
    assert exclusion_ids([A, B], [B, C], {"excludeWatched": True}) == [A, B, C]
    assert exclusion_ids([B], [B], {"excludeWatched": False}) == [B]
