"""채팅 줄거리 찾기(공통 스키마 5.2절, 이슈 docs #184, 결정 L-290·L-291·L-293).

제목은 모르고 줄거리만 기억해 묻는 말을 의미 검색으로 찾아 기존 추천 카드(`RECOMMEND`, 1~3편)로 답한다. 해석의
`intent`는 `title_search`로 남기고 이 값이 "찾기 결과"의 표시다(해석 객체에 칸을 더하지 않는다).

일반 추천과 다른 점(5.2절 표):
- 검색 점수에 취향 가산점을 쓰지 않는다(검색 함수에 취향·클릭 요약을 비워 보낸다).
- 회원이 고른 OTT로 거르지 않고, 시청 이력도 빼지 않는다(`effectiveConditions.excludeWatched`를 두지 않는다).
- 관련도 1~3위를 그대로 쓴다. 유명작 칸·AI 재선택·보충(D54)이 없다.
- 카드 문구는 "설명과 맞는 점"(`find-v1`). 일부만 실패하면 그 작품은 자리를 지키고 고정 문구를 쓰며
  `aiGenerated=false`·`messageCode` null, 모두 실패하면 M5다.
"""

import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from app import conditions
from app.candidates import Candidate, CandidateSet
from app.config import Settings
from app.embedding import remaining
from app.errors import SearchError
from app.genai import generate_json
from app.generate import card, clean
from app.interpret import Interpreted
from app.messages import FALLBACK_REASON
from app.recommend import assemble, record
from app.schemas import RagRequest, searches
from app.select import MAX_PICKS, Pick, fit_reason, ranked

FIND_VERSION = "find-v1"
FIND_SYSTEM = (Path(__file__).parent / "prompts" / f"{FIND_VERSION}.txt").read_text(encoding="utf-8")
_ITEM = {
    "type": "OBJECT",
    "properties": {"content_key": {"type": "STRING"}, "reason": {"type": "STRING"}},
    "required": ["content_key", "reason"],
}
FIND_SCHEMA = {
    "type": "OBJECT",
    "properties": {"items": {"type": "ARRAY", "items": _ITEM}},
    "required": ["items"],
}
# 이어받는 찾기에서 일반 추천으로 돌아가는 세부 의도(5.2절 후속 요청 표: 새 요청·새로 시작)
FRESH_DETAILS = ("new", "restart")


def is_plot(state: dict) -> bool:
    """줄거리 찾기 해석인가: intent=title_search이고 검색 문장이 비어 있지 않다."""
    return state.get("intent") == "title_search" and bool(str(state.get("semanticQuery") or "").strip())


def continuing(request: RagRequest) -> bool:
    """이전 해석이 줄거리 찾기 해석인가(스위치와 관계없이 판정한다, 5.2절 "안내를 거친 줄거리 찾기")."""
    previous = request.previousInterpretation
    return previous is not None and previous.intent == "title_search" and searches(previous)


def as_refine(request: RagRequest) -> RagRequest:
    """이전 찾기 해석을 수정 해석(refine)으로 보인 요청. 해석 단계는 이전 조건을 이어가는 후속 요청으로 처리한다.

    해석 코드는 이전 해석이 추천·수정일 때만 후속 경로·안내 복원·상한 안내를 쓴다. 찾기 해석도 같은 규칙을
    따르므로(5.2절) 해석 단계에는 이 요청을 넘기고, 응답의 intent는 `settle`이 다시 정한다.
    """
    previous = request.previousInterpretation
    assert previous is not None
    return request.model_copy(update={"previousInterpretation": previous.model_copy(update={"intent": "refine"})})


def _bare(text: str) -> str:
    """제목 비교용: 정규화한 뒤 글자·숫자만 남기고 소문자로."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def title_only(state: dict) -> bool:
    """검색 문장이 사용자가 말한 제목과 같은가(안전장치, L-293).

    제목으로 찾는지는 모델이 `find_by` 칸으로 답한다(`settle`). 모델이 plot이라고 답했는데 검색 문장이 말한 제목
    그대로인 경우만 여기서 한 번 더 막는다.
    """
    semantic = _bare(str(state.get("semanticQuery") or ""))
    titles = state.get("filters", {}).get("referenceTitles") or []
    return bool(semantic) and any(semantic == _bare(title) for title in titles)


def finalize(state: dict) -> None:
    """찾기 해석의 조건 정리(제자리 수정).

    - 기준 작품(`referenceTitles`)은 지운다. 찾기에서 이 칸은 "○○ 같은" 기준이 아니라 사용자가 말한 작품 자신이라,
      기준 작품으로 검색하면 그 작품이 결과에서 빠진다.
    - 시청 이력 제외(`excludeWatched`)는 두지 않는다(5.2절: 본 작품을 찾는 경우가 많다).
    """
    state["filters"].pop("referenceTitles", None)
    state["conditionSources"].pop("filters.referenceTitles", None)
    state["effectiveConditions"].pop("excludeWatched", None)
    state["conditionSources"].pop("effectiveConditions.excludeWatched", None)


def settle(result: Interpreted, follows_plot: bool) -> None:
    """스위치가 켜졌을 때 이번 응답의 intent와 조건을 정한다(제자리 수정).

    - 이번 해석이 title_search면 새 찾기다. 모델이 `find_by`를 plot(줄거리로 찾음)이라고 답했을 때만 검색한다.
      title(제목으로 찾음)이거나 칸이 없으면 검색 문장을 비워 기존 OUT_OF_SCOPE로 보낸다(L-296).
    - 직전이 찾기 결과이고 이번 해석이 이어가는 요청(조건 그대로·좁힘·해제·안내 뒤 변경)이면 찾기를 유지한다.
      새 요청·새로 시작이면 일반 추천이다. 모델이 조건 변경·다시 보여 주기로 표시했어도 `after_find` 칸에 추천을
      받으려는 말이라고 답했으면 해석 단계(`followup.interpreted`)가 새 요청으로 바꿔 두므로 여기서는 새 요청이다
      (L-307).
    """
    state = result.interpretation
    intent = state["intent"]
    if intent == "title_search":
        if result.find_by != "plot" or title_only(state):
            state["semanticQuery"] = ""
    elif follows_plot and intent in ("recommend", "refine"):
        if result.detail_intent is not None:
            fresh = result.detail_intent in FRESH_DETAILS
        else:
            fresh = intent == "recommend"
        if not fresh:
            state["intent"] = "title_search"
    if is_plot(state):
        finalize(state)


def search_spec_update() -> dict:
    """찾기의 검색 입력에서 바꿀 값: 취향·클릭 요약·OTT를 보내지 않고 가산점 명시 판정도 끈다."""
    return {"preferences": None, "click_preference": None, "genre_explicit": True, "era_explicit": True}


def chosen(candidates: CandidateSet, excluded: set[str]) -> list[Candidate]:
    """관련도 순서 1~3위. 제외 목록·같은 collection·작품 정보가 없는 후보는 건너뛴다(일반 추천과 같은 검사)."""
    picked: list[Candidate] = []
    collections: set[int] = set()
    for c in ranked(candidates.relevance):
        if len(picked) >= MAX_PICKS:
            break
        if c.content_id in excluded or (c.collection_id is not None and c.collection_id in collections):
            continue
        if not c.has_card_info():
            continue
        picked.append(c)
        if c.collection_id is not None:
            collections.add(c.collection_id)
    return picked


def find_input(description: str, picked: list[Candidate]) -> str:
    return f"<사용자 설명>{clean(description, 2000)}</사용자 설명>\n\n[후보 작품]\n" + "\n".join(
        card(c) for c in picked
    )


@dataclass(frozen=True)
class Answer:
    content_key: str
    reason: str


def parse_find(raw: object) -> list[Answer] | None:
    """문구 결과에서 읽을 수 있는 항목만 모은다. 응답 전체를 읽을 수 없으면 None(모두 실패)이다.

    항목 하나의 모양이 틀려도(문구가 null이거나 빠짐, 작품 키가 없음) 다른 항목의 문구는 버리지 않는다. 읽지 못한
    항목의 작품은 `picks_for`가 고정 문구로 채운다(5.2절: 일부 실패는 그 작품만 고정 문구, PR #111 리뷰).
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        return None
    answers = []
    for item in raw["items"]:
        if isinstance(item, dict) and type(item.get("content_key")) is str and type(item.get("reason")) is str:
            answers.append(Answer(item["content_key"], item["reason"]))
    return answers


def picks_for(picked: list[Candidate], answers: list[Answer] | None) -> list[Pick]:
    """작품마다 문구를 붙인다. 문구가 없거나 비거나 첫 문장부터 60자를 넘으면 그 작품은 자리를 지키고 고정 문구다."""
    reasons: dict[str, str] = {}
    for answer in answers or []:
        reasons.setdefault(answer.content_key, answer.reason)
    picks = []
    for c in picked:
        fitted = fit_reason(reasons[c.content_key]) if c.content_key in reasons else None
        picks.append(Pick(c, fitted) if fitted else Pick(c, FALLBACK_REASON, fixed=True))
    return picks


async def find(
    app: FastAPI,
    settings: Settings,
    request: RagRequest,
    interpreted: Interpreted,
    candidates: CandidateSet,
    deadline: datetime,
) -> dict:
    """찾기 RECOMMEND 응답(dict). 계약 검증과 마감 확인은 호출한 쪽(pipeline.checked)이 한다."""
    state = interpreted.interpretation
    # 찾기 해석에는 excludeWatched가 없으므로 확정 제외(이 대화에서 이미 보여 준 작품 포함)만 남는다
    excluded = set(
        conditions.exclusion_ids(request.excludedContentIds, request.watchedContentIds, state["effectiveConditions"])
    )
    picked = chosen(candidates, excluded)
    execution: dict[str, dict] = dict(candidates.execution)
    if interpreted.metrics is not None:
        execution["interpret"] = interpreted.metrics
    versions: dict[str, str | None] = {"generate": None, "backfill": None}
    picks: list[Pick] = []
    if picked:
        remaining(deadline)  # 이미 마감이 지났으면 오류(504)
        answers = None
        try:
            raw, metrics = await generate_json(
                app,
                settings,
                FIND_SYSTEM,
                find_input(state["semanticQuery"], picked),
                FIND_SCHEMA,
                deadline,
                label=("generate", FIND_VERSION),
            )
            record(execution, versions, "generate", FIND_VERSION, metrics)
            answers = parse_find(raw)
        except SearchError as exc:
            if exc.metrics:  # 실패한 호출도 시도 횟수를 기록한다
                record(execution, versions, "generate", FIND_VERSION, exc.metrics)
            remaining(deadline)  # 고정 문구로 대신하는 것도 남은 시간이 있을 때만(일반 추천의 대체와 같다)
        picks = picks_for(picked, answers)
    usable = candidates.model_copy(update={"relevance": picked, "famous": []})
    response = assemble(settings, state, interpreted, usable, picks, None, execution, versions)
    if picks and any(p.fixed for p in picks) and not all(p.fixed for p in picks):
        # 일부만 실패: 그 작품만 고정 문구이고 응답은 M5가 아니다(5.2절). aiGenerated는 assemble이 false로 둔다
        response["messageCode"] = None
    return response
