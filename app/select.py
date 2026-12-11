"""생성 결과 검증, 안전 대체(M5), 보충(D54) 후보 선정 (이슈 #39, PR 3a). 외부 호출 없는 순수 함수만 둔다.

정본: ureka-docs architecture/02 4절. 설계 근거: ureka-ai-docs GenAI-CN 인터페이스 3-5, 임베딩·검색 제안안 D54.
- 일부만 규칙 위반이면 맞는 작품만 남긴다. 빈자리는 코드가 보충 후보로 채운다(D54가 "채우지 않음"을 대체).
- 첫 생성이 실패하거나 맞는 작품이 하나도 안 남으면 고정 이유(M5)로 대체한다.
- "순위"는 후보 점수 내림차순(같으면 입력 순서)이다. 점수 정규화는 이 모듈이 하지 않는다(3b).
"""

import re
from dataclasses import dataclass, field

from app.candidates import CONTROL, Candidate, CandidateSet
from app.generate import BackfillAnswer, RawPick
from app.messages import FALLBACK_REASON

MAX_PICKS = 3
# 보충 호출에 빈 칸보다 몇 편 더 후보를 보내는가(이슈 #103, 정본 02 4절 D54). 빈 칸 수만큼만 보내면 한 편이 거절될 때
# 관련도 후보가 남아 있어도 부족 결과로 끝났다. 호출은 그대로 한 번이고, 적합한 후보마다 이유를 쓰므로 출력이 길어진다
# (실측: 1편 1.26초, 3편 1.87초, 6편 2.6~2.8초). 그래서 빈 칸마다가 아니라 전체 여분으로 둔다.
BACKFILL_EXTRA_CANDIDATES = 2
# 생성 AI가 쓴 텍스트의 방어적 길이 상한(자동 보안 검토 지적, 2026-11-17). 계약에는 길이 제한이 없으므로 자르지 않고
# 상한을 넘으면 규칙 위반으로 본다(이유) 또는 기본 안내로 대신한다(notice).
# 팀 결정(2026-12-10): 추천 이유는 공백 포함 최대 60자다. 프롬프트는 40자 이내를 요구한다. 60자를 넘으면 글자 수로
# 자르지 않고, 앞에서부터 완결된 문장을 60자 안에 드는 데까지만 남긴다(fit_reason). 첫 문장부터 60자를 넘으면 규칙
# 위반으로 본다(첫 생성은 그 작품을 빼고 보충, 보충은 그 후보를 쓰지 않는다). 첫 생성의 작품이 모두 빠지면 보충이
# 아니라 안전 대체(fallback_picks)로 가고, 대체는 같은 작품을 고정 이유로 다시 고를 수 있다
# (길이만 넘었을 뿐 작품은 맞게 고른 것이므로 빼지 않는다).
REASON_MAX = 60
NOTICE_MAX = 300


@dataclass(frozen=True)
class Pick:
    candidate: Candidate
    reason: str
    fixed: bool = False  # True면 고정 대체 이유(M5), 생성 AI가 쓴 이유가 아니다


@dataclass
class Validation:
    picks: list[Pick] = field(default_factory=list)  # 통과한 선택(입력 순서)
    dropped: dict[str, str] = field(default_factory=dict)  # 빠진 content_key -> 사유(내부 기록·시험용)
    trimmed: int = 0  # 통과한 선택 중 60자를 넘어 앞 문장만 남긴 수(운영 로그용)
    too_long: int = 0  # 첫 문장부터 60자를 넘어 뺀 항목 수(운영 로그용)


def tidy_text(text: str) -> str:
    """AI가 쓴 텍스트를 한 줄로 정리한다: 줄바꿈·제어문자는 공백으로, 앞뒤·중복 공백은 줄인다."""
    return " ".join(CONTROL.sub(" ", text).split())


# 안전하다고 본 문장 끝: 한글 바로 뒤의 마침표·느낌표·물음표(여러 개 가능)이고 그 다음이 공백·글 끝·한글일 때.
# "Mr. Kim"(영문 뒤), "3.5점"(숫자 뒤)은 경계가 아니다. 이유 문장은 '~해요.'처럼 한글로 끝나므로, 애매하면 나누지
# 않는 쪽(작품을 빼는 쪽)으로 둔다.
SENTENCE_END = re.compile(r"[가-힣][.!?]+(?=\s|$|[가-힣])")
# 인용·괄호가 있으면 문장 끝을 안전하게 가릴 수 없다(인용·괄호 안의 마침표, “…?” 하고 물으며처럼 뒤에 이어지는 말).
# 따옴표·낫표·괄호가 하나라도 있으면 앞 문장만 남기지 않는다(Codex F-LEN-004, PR #106 리뷰: 괄호 안 마침표에서 잘려
# 닫는 괄호가 빠짐). 고칠 때마다 새 경우가 나와 경계를 맞추지 않고 유형째 막는다.
ENCLOSERS = set("\"'“”‘’「」『』()[]{}〈〉《》<>（）［］")


def fit_reason(text: str) -> str | None:
    """이유를 한 줄로 정리하고 60자 상한에 맞춘다. 정리한 결과가 빈 문자열이면 빈 문자열을 돌려준다.

    60자 안이면 그대로, 넘으면 앞에서부터 완결된 문장을 60자 안에 드는 데까지만 남긴다(문장 중간에서 자르지 않는다).
    첫 문장부터 60자를 넘거나, 안전한 문장 경계가 없거나, 인용·괄호(따옴표·낫표·괄호)가 있으면 None(규칙 위반)이다.
    """
    tidy = tidy_text(text)
    if len(tidy) <= REASON_MAX:
        return tidy
    if ENCLOSERS.intersection(tidy):
        return None
    kept = ""
    for match in SENTENCE_END.finditer(tidy):
        prefix = tidy[: match.end()].strip()
        if len(prefix) > REASON_MAX:
            break
        kept = prefix
    return kept or None


def length_note(text: str) -> str | None:
    """60자 상한을 적용했는지(운영 로그용 집계).

    넘지 않음 None, 앞 문장만 남김 "trimmed", 첫 문장부터 넘음(또는 안전한 문장 끝 없음) "too_long".
    """
    if len(tidy_text(text)) <= REASON_MAX:
        return None
    return "trimmed" if fit_reason(text) else "too_long"


def ranked(candidates: list[Candidate]) -> list[Candidate]:
    """점수 내림차순. 같으면 입력 순서를 지킨다(안정 정렬)."""
    return sorted(candidates, key=lambda c: -c.score)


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
        fitted = fit_reason(raw.reason)  # 60자 상한에 맞춘 이유(첫 문장부터 넘으면 None)
        if candidate.content_id in excluded_ids:
            reason = "EXCLUDED"
        elif raw.slot != candidate.slot:
            reason = "SLOT_MISMATCH"  # 칸 표시가 후보의 실제 칸과 다름
        elif candidate.slot == "famous" and any(p.candidate.slot == "famous" for p in result.picks):
            reason = "SECOND_FAMOUS"
        elif candidate.collection_id is not None and candidate.collection_id in _collections(result.picks):
            reason = "SAME_COLLECTION"
        elif fitted == "":
            reason = "REASON_EMPTY"
        elif fitted is None:
            reason = "REASON_TOO_LONG"
        if reason is None and len(result.picks) >= MAX_PICKS:
            reason = "OVER_LIMIT"
        if reason is not None:
            result.dropped[key] = reason
            if reason == "REASON_TOO_LONG":
                result.too_long += 1
            continue
        result.picks.append(Pick(candidate, fitted))
        if fitted != tidy_text(raw.reason):
            result.trimmed += 1
    return result


def backfill_candidates(
    candidates: CandidateSet, picks: list[Pick], skipped_keys: set[str], excluded_ids: set[str], count: int
) -> list[Candidate]:
    """보충할 관련도 후보를 코드가 점수 순으로 `count`편까지 정한다(D54: 고르기는 코드, AI는 이유만).

    이미 고른 작품, 검증에서 빠진 작품, 제외 목록, 같은 collection은 건너뛴다. 작품 정보가 하나도 없는 후보도
    건너뛴다(이유를 쓸 재료가 없다). 이번에 함께 정한 후보끼리도 같은 collection이면 한 편만 정한다.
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
        if not c.has_card_info():
            continue
        chosen.append(c)
        taken.add(c.content_key)
        if c.collection_id is not None:
            collections.add(c.collection_id)
    return chosen


def accept_backfill(answer: BackfillAnswer | None, candidate: Candidate) -> Pick | None:
    """보충 호출의 항목 하나를 확인한다. 항목이 없거나 부적합·이유가 비거나 첫 문장부터 60자를 넘으면 None
    (그 후보는 쓰지 않고 다음 후보로 넘어간다). 60자를 넘어도 앞 문장들이 60자 안에 들면 그 문장들만 쓴다."""
    if answer is None or answer.content_key != candidate.content_key or not answer.suitable:
        return None
    reason = fit_reason(answer.reason)
    if not reason:
        return None
    return Pick(candidate, reason)


def fallback_picks(candidates: CandidateSet, excluded_ids: set[str]) -> list[Pick]:
    """안전 대체(M5): 점수순 관련도 2 + 유명작 1에 고정 이유를 붙인다. 무작위가 아니다.

    각 작품도 생성 결과와 같은 검증(제외 목록·같은 collection·작품 정보 있음)을 통과해야 한다. 적합한 유명작이 없으면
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
            if not c.has_card_info():
                continue
            picks.append(Pick(c, FALLBACK_REASON, fixed=True))

    take(candidates.relevance, 2)
    take(candidates.famous, len(picks) + 1)  # 유명작은 최대 1편이다(관련도가 모자라도 유명작으로 채우지 않는다)
    take(candidates.relevance, 3)  # 유명작이 없으면 다음 관련도 후보를 쓴다
    return picks
