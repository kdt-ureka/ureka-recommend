"""생성 결과 검증, 안전 대체(M5), 보충(D54) 후보 선정 (이슈 #39, PR 3a). 외부 호출 없는 순수 함수만 둔다.

정본: ureka-docs architecture/02 4절. 설계 근거: ureka-ai-docs GenAI-CN 인터페이스 3-5, 임베딩·검색 제안안 D54.
- 일부만 규칙 위반이면 맞는 작품만 남긴다. 빈자리는 코드가 보충 후보로 채운다(D54가 "채우지 않음"을 대체).
- 첫 생성이 실패하거나 맞는 작품이 하나도 안 남으면 고정 이유(M5)로 대체한다.
- "순위"는 후보 점수 내림차순(같으면 입력 순서)이다. 점수 정규화는 이 모듈이 하지 않는다(3b).
"""

from dataclasses import dataclass, field

from app.candidates import CONTROL, EVIDENCE_ORDER, Candidate, CandidateSet
from app.generate import BackfillAnswer, RawPick
from app.messages import FALLBACK_REASON

MAX_PICKS = 3
# 근거 항목 수의 상한. 생성·보충 프롬프트가 "실제로 쓴 정보만 1~3개"라고 지시하지만 모델이 후보 카드의 "근거 가능"
# 목록을 통째로 옮겨 적는 일이 있어 코드에서도 지킨다(이슈 #73). 계약은 최대 개수를 정하지 않는다(최소 1개·중복 금지).
EVIDENCE_MAX = 3
# 생성 AI가 쓴 텍스트의 방어적 길이 상한(자동 보안 검토 지적, 2026-11-17). 계약에는 길이 제한이 없으므로 자르지 않고
# 상한을 넘으면 규칙 위반으로 본다(이유) 또는 기본 안내로 대신한다(notice).
# 프롬프트는 이유를 1~2문장(80자 안팎)으로 요구한다.
REASON_MAX = 500
NOTICE_MAX = 300
# 고정 이유("요청 조건에 가까운 작품")의 근거로 쓸 필드 우선순위. 후보에 실제 있는 필드만 쓴다.
FIXED_EVIDENCE_ORDER = ("genres", "overview", "tags", "situations", "cast", "runtime")


@dataclass(frozen=True)
class Pick:
    candidate: Candidate
    reason: str
    evidence: list[str]
    fixed: bool = False  # True면 고정 대체 이유(M5), 생성 AI가 쓴 이유가 아니다


@dataclass
class Validation:
    picks: list[Pick] = field(default_factory=list)  # 통과한 선택(입력 순서)
    dropped: dict[str, str] = field(default_factory=dict)  # 빠진 content_key -> 사유(내부 기록·시험용)


def tidy_text(text: str) -> str:
    """AI가 쓴 텍스트를 한 줄로 정리한다: 줄바꿈·제어문자는 공백으로, 앞뒤·중복 공백은 줄인다."""
    return " ".join(CONTROL.sub(" ", text).split())


def ranked(candidates: list[Candidate]) -> list[Candidate]:
    """점수 내림차순. 같으면 입력 순서를 지킨다(안정 정렬)."""
    return sorted(candidates, key=lambda c: -c.score)


def clean_evidence(evidence: list[str], candidate: Candidate) -> list[str]:
    """후보에 실제 있는 근거 필드만, 순서를 지키고 중복 없이 앞에서부터 `EVIDENCE_MAX`개까지 남긴다.

    없는 필드(예: TV의 runtime)와 중복은 먼저 빼므로 자리를 차지하지 않는다. 넘치는 항목은 모델이 적은 순서의
    뒤쪽부터 버린다(실제로 쓴 근거를 골라내지는 않는다).
    """
    available = candidate.evidence_available()
    kept: list[str] = []
    for name in evidence:
        if len(kept) >= EVIDENCE_MAX:
            break
        if name in EVIDENCE_ORDER and name in available and name not in kept:
            kept.append(name)
    return kept


def _collections(picks: list[Pick]) -> set[int]:
    return {p.candidate.collection_id for p in picks if p.candidate.collection_id is not None}


def validate_generation(raw_picks: list[RawPick], candidates: CandidateSet, excluded_ids: set[str]) -> Validation:
    """생성 AI가 고른 작품을 확인한다. 규칙을 어긴 작품만 빼고 나머지는 그대로 둔다."""
    by_key = {c.content_key: c for c in candidates.all()}
    result = Validation()
    for raw in raw_picks:
        candidate = by_key.get(raw.content_key)
        if candidate is None:
            result.dropped[raw.content_key] = "NOT_CANDIDATE"  # 후보 밖(지어낸 키 포함)
            continue
        key = candidate.content_key
        if any(p.candidate.content_key == key for p in result.picks):
            result.dropped.setdefault(key, "DUPLICATE")
            continue
        reason = None
        if candidate.content_id in excluded_ids:
            reason = "EXCLUDED"
        elif raw.slot != candidate.slot:
            reason = "SLOT_MISMATCH"  # 칸 표시가 후보의 실제 칸과 다름
        elif candidate.slot == "famous" and any(p.candidate.slot == "famous" for p in result.picks):
            reason = "SECOND_FAMOUS"
        elif candidate.collection_id is not None and candidate.collection_id in _collections(result.picks):
            reason = "SAME_COLLECTION"
        elif not tidy_text(raw.reason):
            reason = "REASON_EMPTY"
        elif len(tidy_text(raw.reason)) > REASON_MAX:
            reason = "REASON_TOO_LONG"
        evidence = clean_evidence(raw.evidence, candidate)
        if reason is None and not evidence:
            reason = "EVIDENCE_UNSUPPORTED"  # 이유에 쓴 근거가 후보에 실제 없는 필드뿐
        if reason is None and len(result.picks) >= MAX_PICKS:
            reason = "OVER_LIMIT"
        if reason is not None:
            result.dropped[key] = reason
            continue
        result.picks.append(Pick(candidate, tidy_text(raw.reason), evidence))
    return result


def backfill_candidates(
    candidates: CandidateSet, picks: list[Pick], skipped_keys: set[str], excluded_ids: set[str], count: int
) -> list[Candidate]:
    """보충할 관련도 후보를 코드가 점수 순으로 `count`편까지 정한다(D54: 고르기는 코드, AI는 이유만).

    이미 고른 작품, 검증에서 빠진 작품, 제외 목록, 같은 collection은 건너뛴다. 근거로 쓸 필드가 하나도 없는 후보도
    건너뛴다(이유와 근거를 만들 수 없다). 이번에 함께 정한 후보끼리도 같은 collection이면 한 편만 정한다.
    """
    taken = {p.candidate.content_key for p in picks}
    collections = _collections(picks)
    chosen: list[Candidate] = []
    for c in ranked(candidates.relevance):
        if len(chosen) >= count:
            break
        if c.content_key in taken or c.content_key in skipped_keys or c.content_id in excluded_ids:
            continue
        if c.collection_id is not None and c.collection_id in collections:
            continue
        if not c.evidence_available():
            continue
        chosen.append(c)
        taken.add(c.content_key)
        if c.collection_id is not None:
            collections.add(c.collection_id)
    return chosen


def accept_backfill(answer: BackfillAnswer | None, candidate: Candidate) -> Pick | None:
    """보충 호출의 항목 하나를 확인한다. 항목이 없거나 부적합·근거 없음이면 None(그 칸은 비운다)."""
    if answer is None or answer.content_key != candidate.content_key or not answer.suitable:
        return None
    reason = tidy_text(answer.reason)
    if not reason or len(reason) > REASON_MAX:
        return None
    evidence = clean_evidence(answer.evidence, candidate)
    if not evidence:
        return None
    return Pick(candidate, reason, evidence)


def fallback_picks(candidates: CandidateSet, excluded_ids: set[str]) -> list[Pick]:
    """안전 대체(M5): 점수순 관련도 2 + 유명작 1에 고정 이유를 붙인다. 무작위가 아니다.

    각 작품도 생성 결과와 같은 검증(제외 목록·같은 collection·근거 필드)을 통과해야 한다. 적합한 유명작이 없으면
    다음 관련도 후보를 쓰고, 수가 모자라면 모자란 대로 돌려준다(3편을 억지로 채우지 않는다).
    """
    picks: list[Pick] = []

    def take(pool: list[Candidate], limit: int) -> None:
        for c in ranked(pool):
            if len(picks) >= limit:
                return
            if any(p.candidate.content_key == c.content_key for p in picks):
                continue
            if c.content_id in excluded_ids or (c.collection_id is not None and c.collection_id in _collections(picks)):
                continue
            name = next((n for n in FIXED_EVIDENCE_ORDER if n in c.evidence_available()), None)
            if name is None:
                continue
            picks.append(Pick(c, FALLBACK_REASON, [name], fixed=True))

    take(candidates.relevance, 2)
    take(candidates.famous, len(picks) + 1)  # 유명작은 최대 1편이다(관련도가 모자라도 유명작으로 채우지 않는다)
    take(candidates.relevance, 3)  # 유명작이 없으면 다음 관련도 후보를 쓴다
    return picks
