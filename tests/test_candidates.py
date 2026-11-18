"""후보 모델·공급 인터페이스 시험 (이슈 #39, PR 3a)."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.candidates import CandidateSet, SearchSpec
from tests.fakes import FakeCandidateSource, content_id, make_candidate, make_set, make_tv


def test_synthetic_set_has_ten_relevance_and_five_famous():
    candidates = make_set()
    assert [c.slot for c in candidates.relevance] == ["relevance"] * 10
    assert [c.slot for c in candidates.famous] == ["famous"] * 5
    assert len(candidates.all()) == 15


@pytest.mark.parametrize(
    "changes",
    [
        {"content_id": "not-a-uuid"},
        {"content_id": "AAAAAAAA-0000-7000-8000-000000000020"},  # 대문자 UUID
        {"content_key": "movie:abc"},
        {"content_key": "movie:1\n"},  # 뒤 줄바꿈
        {"content_key": "movie:1 "},
        {"content_key": "movie:１"},  # 전각 숫자
        {"content_key": "movie:1\x00"},
        {"content_key": "tv:12"},  # media_type movie와 불일치
        {"slot": "other"},
        {"rating": "21"},
        {"runtime_minutes": 0},
        {"title": "   "},
        {"title": "제목\n줄바꿈"},  # 제어문자는 overview 밖에서는 거절
        {"tags": ["태그\x00"]},
        {"cast": ["배우\r중간"]},  # 앞뒤 공백은 정리되지만 중간의 제어문자는 거절
        {"collection_id": 1, "tv_kind": "series"},  # 영화에 TV 종류
        {"unknown": 1},
    ],
)
def test_candidate_rejects_bad_fields(changes):
    with pytest.raises((ValidationError, ValueError)):
        make_candidate(1, **changes)


def test_collection_applies_to_movies_only():
    assert make_candidate(1, collection_id=7).collection_id == 7
    with pytest.raises(ValidationError):
        make_tv(2, collection_id=7)


def test_set_rejects_slot_mismatch_and_duplicates():
    rel, fam = make_candidate(1, "relevance"), make_candidate(2, "famous")
    with pytest.raises(ValidationError):
        CandidateSet(relevance=[fam], famous=[])
    with pytest.raises(ValidationError):
        CandidateSet(relevance=[rel], famous=[make_candidate(1, "famous")])  # 같은 UUID가 두 칸에
    with pytest.raises(ValidationError):
        CandidateSet(relevance=[rel, make_candidate(3, "relevance", content_key="movie:1")], famous=[])  # 같은 키


def test_evidence_available_uses_only_real_fields():
    full = make_candidate(1)
    assert full.evidence_available() == {"overview", "tags", "situations", "genres", "runtime", "cast"}
    sparse = make_candidate(
        2, overview="  ", tags=[], situations=[], genres=[], runtime_minutes=None, cast=[], crew=None
    )
    assert sparse.evidence_available() == set()
    tv = make_tv(3)
    assert "runtime" not in tv.evidence_available()  # TV는 시즌·회차가 있어도 runtime 근거가 아니다
    assert "runtime" not in make_tv(4, runtime_minutes=45).evidence_available()  # 값이 들어와도 TV는 근거에서 제외


def test_fake_source_records_the_search_spec():
    source = FakeCandidateSource(make_set())
    spec = SearchSpec(query="q", filters={}, conditions={}, excluded_ids=[content_id(99)])
    result = asyncio.run(source.fetch(spec, datetime.now(UTC) + timedelta(seconds=10)))
    assert result is source.candidates and source.specs == [spec]


def test_overview_may_contain_newlines_because_cards_flatten_them():
    assert "\n" in make_candidate(1, overview="첫 줄\n둘째 줄").overview
