"""PR 3a 시험용 가짜 후보와 가짜 공급자. 실제 코드 경로에서는 쓰지 않는다(app/에 두지 않는 이유)."""

from datetime import datetime

from app.candidates import Candidate, CandidateSet, SearchSpec


def content_id(n: int) -> str:
    return f"00000000-0000-7000-8000-{n:012d}"


def make_candidate(n: int, slot: str = "relevance", **changes) -> Candidate:
    """합성 후보. n은 1부터. 영화(movie:n)가 기본이고 점수는 n이 작을수록 높다."""
    base = {
        "content_id": content_id(n),
        "content_key": f"movie:{n}",
        "slot": slot,
        "media_type": "movie",
        "title": f"합성 영화 {n}",
        "year": 2000 + n,
        "genres": ["드라마"],
        "overview": f"합성 줄거리 {n}",
        "tags": ["잔잔한"],
        "situations": ["비 오는 날"],
        "runtime_minutes": 100 + n,
        "rating": "12",
        "otts": ["넷플릭스"],
        "cast": ["배우 가"],
        "crew": "감독 가",
        "vote_count": 100 * n,
        "score": 1.0 - n / 100,
    }
    return Candidate(**{**base, **changes})


def make_tv(n: int, slot: str = "relevance", **changes) -> Candidate:
    base = {
        "content_key": f"tv:{n}",
        "media_type": "tv",
        "tv_kind": "series",
        "runtime_minutes": None,
        "seasons": 2,
        "episodes": 16,
        "collection_id": None,
        "title": f"합성 드라마 {n}",
    }
    return make_candidate(n, slot, **{**base, **changes})


def make_set(relevance: int = 10, famous: int = 5, **meta) -> CandidateSet:
    """관련도 후보 1..relevance, 유명작 후보는 그 뒤 번호."""
    rel = [make_candidate(n, "relevance") for n in range(1, relevance + 1)]
    fam = [make_candidate(relevance + n, "famous") for n in range(1, famous + 1)]
    return CandidateSet(
        relevance=rel, famous=fam, mapping_version="synthetic-map", policy_version="synthetic-policy", **meta
    )


class FakeCandidateSource:
    """정해진 후보를 돌려주고, 받은 검색 요청을 기록한다."""

    def __init__(self, candidates: CandidateSet) -> None:
        self.candidates = candidates
        self.specs: list[SearchSpec] = []

    async def fetch(self, spec: SearchSpec, deadline: datetime) -> CandidateSet:
        self.specs.append(spec)
        return self.candidates
