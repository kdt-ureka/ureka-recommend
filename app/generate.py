"""추천 이유 생성 입력·출력 (이슈 #39, PR 3a).

- gen-v4.1(채택본): 후보 15편에서 3편을 고르고 이유를 쓴다. 프롬프트 원문은 ureka-ai-docs
  인계_프롬프트/gen-v4.1.txt와 같다.
- backfill-v0(신규 초안): 코드가 정한 보충 작품 1~2편의 이유·근거만 한 번의 호출로 쓴다. gen-v4.1의 추천 이유·
  안전 규칙을 그대로 재사용하고 "요청에 맞는지" 판단 칸(suitable)만 더했다. ai-docs D54가 "구현 때 따로 검증"으로
  남긴 항목이라 채택본이 아니다.

입력 형식은 ai-docs 프롬프트 전략 3-2, 후보 카드는 catalog_v4.py의 card()를 따른다(코드 규칙 이전은 사용자 승인
2026-11-16). 요청 스키마에는 값이 빈 문자열인 enum을 넣지 않는다(실제 Gemini가 거절한 적이 있다, PR #36).
"""

import re
from dataclasses import dataclass
from pathlib import Path

from app.candidates import EVIDENCE_ORDER, Candidate, CandidateSet
from app.interpret import genre_names

GEN_VERSION = "gen-v4.1"
BACKFILL_VERSION = "backfill-v0"
_PROMPTS = Path(__file__).parent / "prompts"
GEN_SYSTEM = (_PROMPTS / f"{GEN_VERSION}.txt").read_text(encoding="utf-8")
BACKFILL_SYSTEM = (_PROMPTS / f"{BACKFILL_VERSION}.txt").read_text(encoding="utf-8")

_STRINGS = {"type": "ARRAY", "items": {"type": "STRING"}}
_EVIDENCE = {"type": "ARRAY", "items": {"type": "STRING", "enum": list(EVIDENCE_ORDER)}}
_PICK = {
    "type": "OBJECT",
    "properties": {
        "content_key": {"type": "STRING"},
        "slot": {"type": "STRING", "enum": ["relevance", "famous"]},
        "reason": {"type": "STRING"},
        "evidence": _EVIDENCE,
        "matched_conditions": _STRINGS,
    },
}
_PICK["required"] = list(_PICK["properties"])
GEN_SCHEMA = {
    "type": "OBJECT",
    "properties": {"picks": {"type": "ARRAY", "items": _PICK}, "notice": {"type": "STRING", "nullable": True}},
}
GEN_SCHEMA["required"] = list(GEN_SCHEMA["properties"])
_BACKFILL_ITEM = {
    "type": "OBJECT",
    "properties": {
        "content_key": {"type": "STRING"},
        "suitable": {"type": "BOOLEAN"},
        "reason": {"type": "STRING"},
        "evidence": _EVIDENCE,
        "matched_conditions": _STRINGS,
    },
}
_BACKFILL_ITEM["required"] = list(_BACKFILL_ITEM["properties"])
BACKFILL_SCHEMA = {"type": "OBJECT", "properties": {"items": {"type": "ARRAY", "items": _BACKFILL_ITEM}}}
BACKFILL_SCHEMA["required"] = ["items"]

MEDIA_LABELS = {"movie": "영화", "series": "드라마", "variety": "예능", "tv": "TV"}
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# 프롬프트의 구분자(<사용자 요청>, [관련도 후보] 등)를 쓰는 문자를 전각으로 바꿔, 사용자 문장이나 작품 설명이
# 가짜 구분자·가짜 후보 줄을 만들지 못하게 한다(자동 보안 검토 지적, 2026-11-17). 의미는 그대로 읽힌다.
FULLWIDTH = str.maketrans({"<": "＜", ">": "＞", "[": "［", "]": "］"})


def clean(text: object, limit: int) -> str:
    """프롬프트에 넣을 한 줄 텍스트: 줄바꿈·제어문자를 공백으로, 구분자 문자는 전각으로, 길이는 limit까지."""
    collapsed = " ".join(CONTROL.sub(" ", str(text or "")).split())
    return collapsed.translate(FULLWIDTH).replace("content_key:", "content_key：")[:limit]


def _kind(c: Candidate) -> str:
    if c.media_type == "movie":
        return "영화"
    return {"variety": "예능", "series": "드라마"}.get(c.tv_kind or "", "TV")


# 입력 조립 쪽에서 근거 이름의 범위를 못 박는다(채택 프롬프트 원문은 바꾸지 않는다).
EVIDENCE_NOTE = "(evidence에는 각 작품의 '근거 가능'에 적힌 이름만 쓴다. 시즌·회차는 근거 이름이 아니라 설명 재료다.)"


def card(c: Candidate) -> str:
    """후보 카드 한 장(catalog_v4.py card()와 같은 형식, 길이 제한 포함). 모든 값은 한 줄로 정리해 넣는다."""
    year = f" ({c.year})" if c.year else ""
    if c.media_type == "movie":
        length = f"{c.runtime_minutes}분" if c.runtime_minutes else "러닝타임 정보 없음"
        crew_label = "감독"
    else:
        length = (f"{c.seasons}시즌 " if c.seasons else "") + (
            f"{c.episodes}화" if c.episodes else ""
        ) or "시즌 정보 없음"
        crew_label = "제작"

    def join(values: list[str], count: int) -> str:
        return ", ".join(clean(v, 100) for v in values[:count])

    people = join(c.cast, 3) + (f" / {crew_label}: {clean(c.crew, 100)}" if c.crew else "")
    return (
        f"- content_key: {c.content_key} | slot: {c.slot}\n"
        f"  {_kind(c)} | 제목: {clean(c.title, 200)}{year} | 장르: {join(c.genres, 10) or '정보 없음'} | {length}"
        f" | 등급: {c.rating or '정보 없음'} | OTT: {join(c.otts, 10) or '정보 없음'}\n"
        f"  줄거리: {clean(c.overview, 250)}\n"
        f"  태그: {join(c.tags, 8)}\n"
        f"  추천 상황: {join(c.situations, 3)}\n"
        f"  출연: {people or '정보 없음'}\n"
        f"  근거 가능: {evidence_names(c)}"
    )


def evidence_names(c: Candidate) -> str:
    """evidence로 쓸 수 있는 이름(후보에 실제 데이터가 있는 필드만). 러닝타임이 없는 TV는 runtime이 빠진다."""
    available = c.evidence_available()
    return ", ".join(name for name in EVIDENCE_ORDER if name in available) or "없음"


def conditions_summary(interpretation: dict, labels: dict[str, dict[str, str]] | None = None) -> str:
    """사람이 읽는 한 줄 조건 요약(프롬프트 전략 3-2 `<해석된 조건>`). 조건이 없으면 빈 문자열."""
    filters = interpretation.get("filters") or {}
    effective = interpretation.get("effectiveConditions") or {}
    parts = []
    if filters.get("media"):
        parts.append(f"작품 종류: {MEDIA_LABELS.get(filters['media'], filters['media'])}")
    for key, title in (("genresAny", "장르(하나라도)"), ("genresAll", "장르(모두)"), ("genresNone", "제외 장르")):
        names = genre_names(filters.get(key) or [])
        if names:
            parts.append(f"{title}: {', '.join(names)}")
    for key, title in (("situationIds", "상황"), ("moodIds", "기분")):
        kind = "situations" if key == "situationIds" else "moods"
        names = [labels[kind][i] for i in effective.get(key, []) if labels and i in labels.get(kind, {})]
        if names:
            parts.append(f"{title}: {', '.join(names)}")
    low, high = filters.get("runtimeMin"), filters.get("runtimeMax")
    if low is not None and high is not None:
        parts.append(f"러닝타임: {low}~{high}분")
    elif low is not None:
        parts.append(f"러닝타임: {low}분 이상")
    elif high is not None:
        parts.append(f"러닝타임: {high}분 이하")
    if filters.get("kidsSafe"):
        parts.append("아이와 함께")
    if filters.get("ratingMax"):
        parts.append(f"등급 상한: {filters['ratingMax']}")
    for key, title in (("people", "인물"), ("referenceTitles", "기준 작품"), ("excludeTitles", "제외 작품")):
        if filters.get(key):
            parts.append(f"{title}: {', '.join(filters[key])}")
    return " | ".join(parts)


def generation_input(query: str, summary: str, candidates: CandidateSet) -> str:
    """gen-v4.1 사용자 입력. 관련도 후보와 유명작 후보를 칸별로 보여 준다."""
    relevance = "\n".join(card(c) for c in candidates.relevance) or "(없음)"
    famous = "\n".join(card(c) for c in candidates.famous) or "(없음)"
    return (
        f"<사용자 요청>{clean(query, 2000)}</사용자 요청>\n"
        f"<해석된 조건>{clean(summary, 500) or '없음'}</해석된 조건>\n"
        f"{EVIDENCE_NOTE}\n\n"
        f"[관련도 후보]\n{relevance}\n\n[유명작 후보]\n{famous}"
    )


def backfill_input(query: str, summary: str, candidates: list[Candidate]) -> str:
    """보충 호출 입력: 코드가 정한 빈 칸 후보 1~2편의 카드."""
    return (
        f"<사용자 요청>{clean(query, 2000)}</사용자 요청>\n"
        f"<해석된 조건>{clean(summary, 500) or '없음'}</해석된 조건>\n"
        f"{EVIDENCE_NOTE}\n\n"
        f"[후보 작품]\n" + "\n".join(card(c) for c in candidates)
    )


@dataclass(frozen=True)
class RawPick:
    content_key: str
    slot: str
    reason: str
    evidence: list[str]


@dataclass(frozen=True)
class Generation:
    picks: list[RawPick]
    notice: str | None


@dataclass(frozen=True)
class BackfillAnswer:
    content_key: str
    suitable: bool
    reason: str
    evidence: list[str]


def _strings_ok(value: object) -> bool:
    return isinstance(value, list) and all(type(item) is str for item in value)


def parse_generation(raw: object) -> Generation | None:
    """생성 결과의 모양을 엄격히 확인한다. 필수 칸이 없거나 자료형이 틀리면 None(형식 오류 = 생성 실패)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("picks"), list):
        return None
    notice = raw.get("notice")
    if "notice" not in raw or not (notice is None or type(notice) is str):
        return None
    picks = []
    for item in raw["picks"]:
        if not isinstance(item, dict):
            return None
        if not all(type(item.get(k)) is str for k in ("content_key", "slot", "reason")):
            return None
        if not _strings_ok(item.get("evidence")) or not _strings_ok(item.get("matched_conditions")):
            return None
        picks.append(RawPick(item["content_key"], item["slot"], item["reason"], item["evidence"]))
    return Generation(picks, notice)


def parse_backfill(raw: object) -> list[BackfillAnswer] | None:
    """보충 결과의 모양을 확인한다. 항목 하나라도 모양이 틀리면 전체를 None(형식 오류)으로 본다."""
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        return None
    answers = []
    for item in raw["items"]:
        if not isinstance(item, dict):
            return None
        if type(item.get("content_key")) is not str or type(item.get("suitable")) is not bool:
            return None
        if type(item.get("reason")) is not str or not _strings_ok(item.get("evidence")):
            return None
        if not _strings_ok(item.get("matched_conditions")):
            return None
        answers.append(BackfillAnswer(item["content_key"], item["suitable"], item["reason"], item["evidence"]))
    return answers
