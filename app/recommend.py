"""후보 → 추천 응답 (이슈 #39, PR 3a): 선택·이유 생성, 검증, 안전 대체(M5), 보충(D54), 응답 조립.

실제 모드의 추천은 아직 열지 않는다(pipeline.run은 계속 503). 후보 공급자가 준비되면(PR 3b) 연결한다.

흐름과 근거(정본 ureka-docs architecture/02 4절, 설계 ureka-ai-docs D54·GenAI-CN 3-5):
1. 후보가 없으면 생성 AI를 부르지 않고 M1(정상 0건).
2. 생성 AI가 3편을 고르고 이유를 쓴다. 규칙을 어긴 작품만 빼고 나머지는 둔다.
3. 생성이 실패하거나 맞는 작품이 하나도 안 남으면 고정 이유(M5)로 대체한다. 마감이 지났으면 대체하지 않고 504다.
4. 3편이 안 되면 코드가 다음 관련도 후보를 정하고, AI는 그 작품의 이유만 쓴다(빈 칸마다 1번).
   AI가 부적합이라고 답하거나 호출이 실패하거나 시간이 부족하면 그 칸은 비우고 부족 안내를 한다
   (고정 이유로 채우지 않는다).
"""

from datetime import UTC, datetime

from fastapi import FastAPI

from app import conditions
from app.candidates import Candidate, CandidateSet
from app.config import Settings
from app.embedding import remaining
from app.errors import SearchError
from app.genai import generate_json
from app.generate import (
    BACKFILL_SCHEMA,
    BACKFILL_SYSTEM,
    BACKFILL_VERSION,
    GEN_SCHEMA,
    GEN_SYSTEM,
    GEN_VERSION,
    backfill_input,
    conditions_summary,
    generation_input,
    parse_backfill,
    parse_generation,
)
from app.interpret import PROMPT_VERSION, Interpreted
from app.messages import IGNORED_RUNTIME_NOTICE, ZERO_NOTICE, shortage_notice
from app.schemas import RagRequest
from app.select import (
    MAX_PICKS,
    NOTICE_MAX,
    Pick,
    accept_backfill,
    fallback_picks,
    next_backfill_candidate,
    tidy_text,
    validate_generation,
)

# StageMetrics.attempts의 계약 상한(공통 스키마). 한 단계에 호출이 여러 번(보충 최대 2번)이면 합계가 이를 넘을 수 있다.
STAGE_ATTEMPTS_MAX = 4


def merge_metrics(total: dict | None, one: dict) -> dict:
    """같은 단계의 여러 호출 기록을 합친다. 모르는 값(None)이 하나라도 있으면 합계도 모른다(0으로 보지 않는다).

    시도 횟수 합계가 계약 상한(4)을 넘으면 4로 기록한다. 넘기면 응답 검증이 실패해 503이 되기 때문이다(자동 보안 검토
    지적). 이 단계 모델이 호출 여러 번을 담지 못하는 점은 PR에서 정본 확인을 요청한다.
    """
    if total is None:
        return dict(one)
    merged = {"attempts": min(total["attempts"] + one["attempts"], STAGE_ATTEMPTS_MAX)}
    for key in ("latencyMs", "inputTokens", "outputTokens", "estimatedCostUsd"):
        a, b = total[key], one[key]
        merged[key] = None if a is None or b is None else a + b
    return merged


def seconds_left(deadline: datetime) -> float:
    return (deadline - datetime.now(UTC)).total_seconds()


async def recommend(
    app: FastAPI,
    settings: Settings,
    request: RagRequest,
    interpreted: Interpreted,
    candidates: CandidateSet,
    deadline: datetime,
    labels: dict[str, dict[str, str]] | None = None,
) -> dict:
    """RECOMMEND 응답(dict)을 만든다. 계약 검증과 마감 확인은 호출한 쪽(pipeline.checked)이 한다."""
    state = interpreted.interpretation
    excluded = set(
        conditions.exclusion_ids(request.excludedContentIds, request.watchedContentIds, state["effectiveConditions"])
    )
    # 공급자가 검색 전에 제외 목록을 적용한다. 받은 뒤에도 한 번 더 걸러 새어 든 작품을 막는다.
    usable = candidates.model_copy(
        update={
            "relevance": [c for c in candidates.relevance if c.content_id not in excluded],
            "famous": [c for c in candidates.famous if c.content_id not in excluded],
        }
    )
    execution: dict[str, dict] = {**candidates.execution, "interpret": interpreted.metrics}
    versions: dict[str, str | None] = {"generate": None, "backfill": None}
    query = request.query or state.get("semanticQuery") or "선택한 장르에 맞는 작품"
    summary = conditions_summary(state, labels)
    notice_from_ai: str | None = None
    picks: list[Pick] = []

    if usable.all():
        remaining(deadline)  # 이미 마감이 지났으면 오류(504)
        generation = None
        try:
            raw, metrics = await generate_json(
                app, settings, GEN_SYSTEM, generation_input(query, summary, usable), GEN_SCHEMA, deadline
            )
            record(execution, versions, "generate", GEN_VERSION, metrics)
            generation = parse_generation(raw)  # 형식이 틀리면 None = 생성 실패
        except SearchError as exc:
            remaining(deadline)  # 마감이 지났으면 대체하지 않고 504. 남아 있으면 안전 대체로 간다
            if exc.metrics:
                record(execution, versions, "generate", GEN_VERSION, exc.metrics)
        if generation is not None:
            checked_picks = validate_generation(generation.picks, usable, excluded)
            picks = checked_picks.picks
            notice_from_ai = ai_notice(generation.notice)
            if picks:
                picks = await backfill(
                    app, settings, query, summary, usable, picks, set(checked_picks.dropped), excluded, deadline,
                    execution, versions,
                )  # fmt: skip
        if not picks:
            remaining(deadline)  # 대체는 남은 시간이 있을 때만(생성 실패·전체 위반 모두 같다)
            picks = fallback_picks(usable, excluded)
            notice_from_ai = None
    return assemble(settings, state, interpreted, usable, picks, notice_from_ai, execution, versions)


def ai_notice(text: str | None) -> str | None:
    """생성 AI의 부족 안내. 한 줄로 정리하고, 비었거나 너무 길면 쓰지 않는다(기본 안내로 대신한다)."""
    tidy = tidy_text(text or "")
    return tidy if tidy and len(tidy) <= NOTICE_MAX else None


def record(execution: dict, versions: dict, stage: str, version: str, metrics: dict) -> None:
    """실제로 호출을 시도한 단계만 기록한다(시도 0회는 기록하지 않는다)."""
    if metrics.get("attempts", 0) > 0:
        execution[stage] = merge_metrics(execution.get(stage), metrics)
        versions[stage] = version


async def backfill(
    app: FastAPI,
    settings: Settings,
    query: str,
    summary: str,
    candidates: CandidateSet,
    picks: list[Pick],
    skipped: set[str],
    excluded: set[str],
    deadline: datetime,
    execution: dict,
    versions: dict,
) -> list[Pick]:
    """3편이 안 되면 빈 칸마다 후보 1편에 대해 이유를 한 번 생성한다. 실패·부적합·시간 부족이면 그 칸은 비운다."""
    result = list(picks)
    for _ in range(MAX_PICKS - len(picks)):
        candidate = next_backfill_candidate(candidates, result, skipped, excluded)
        if candidate is None:
            break  # 후보 소진: 부족 결과를 허용한다
        left = seconds_left(deadline)
        if left <= 0:
            raise SearchError(504, "AI_TIMEOUT")  # 기한 초과는 부족 결과가 아니라 오류
        if left <= settings.backfill_min_remaining_seconds:
            break  # 보충 호출을 시작하기에 시간이 부족: 부족 결과를 허용한다
        skipped.add(candidate.content_key)  # 한 번 시도한 작품은 다시 시도하지 않는다(거절 포함)
        answer = None
        try:
            raw, metrics = await generate_json(
                app, settings, BACKFILL_SYSTEM, backfill_input(query, summary, candidate), BACKFILL_SCHEMA, deadline
            )
            record(execution, versions, "backfill", BACKFILL_VERSION, metrics)
            answer = parse_backfill(raw)
        except SearchError as exc:
            remaining(deadline)  # 마감이 지났으면 504
            if exc.metrics:
                record(execution, versions, "backfill", BACKFILL_VERSION, exc.metrics)
        accepted = accept_backfill(answer, candidate)
        if accepted is not None:
            result.append(accepted)
    return result


def item(pick: Pick) -> dict:
    return {"contentId": pick.candidate.content_id, "reason": pick.reason, "evidence": pick.evidence}


def assemble(
    settings: Settings,
    state: dict,
    interpreted: Interpreted,
    candidates: CandidateSet,
    picks: list[Pick],
    ai_notice: str | None,
    execution: dict,
    versions: dict,
) -> dict:
    count = len(picks)
    fixed = any(p.fixed for p in picks)  # 고정 대체 이유가 하나라도 있으면 전체 aiGenerated=false
    if count == 0:
        notice, code = ZERO_NOTICE, "M1"
    elif count < MAX_PICKS:
        notice, code = ai_notice or shortage_notice(count), "M5" if fixed else None
    else:
        notice, code = (IGNORED_RUNTIME_NOTICE if interpreted.ignored else None), "M5" if fixed else None
    return {
        "contractVersion": "recommend-rag-v1",
        "responseType": "RECOMMEND",
        "recommendations": [item(p) for p in picks],
        "notice": notice,
        "messageCode": code,
        "aiGenerated": bool(picks) and not fixed,
        "shortage": count < MAX_PICKS,
        "suggestedGenres": [],  # 화면 칩용 선택지 계산은 후속(없는 선택지를 지어내지 않는다)
        "interpretation": state,
        "metadata": {
            "resultCount": count,
            "promptVersions": {"interpret": PROMPT_VERSION, **versions},
            "modelVersion": settings.generation_model,
            "mappingVersion": candidates.mapping_version,
            "policyVersion": candidates.policy_version,
            "embeddingProfile": candidates.embedding_profile,
            "mock": False,
            "execution": execution,
            "ignoredConditions": interpreted.ignored,
        },
    }


__all__ = ["recommend", "merge_metrics", "Candidate"]
