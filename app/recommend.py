"""후보 → 추천 응답 (이슈 #39, PR 3a): 선택·이유 생성, 검증, 안전 대체(M5), 보충(D54), 응답 조립.

실제 모드의 추천은 아직 열지 않는다(pipeline.run은 계속 503). 후보 공급자가 준비되면(PR 3b) 연결한다.

흐름과 근거(정본 ureka-docs architecture/02 4절, 설계 ureka-ai-docs D54·GenAI-CN 3-5):
1. 후보가 없으면 생성 AI를 부르지 않고 M1(정상 0건).
2. 생성 AI가 3편을 고르고 이유를 쓴다. 규칙을 어긴 작품만 빼고 나머지는 둔다.
3. 생성이 실패하거나(통신·형식 오류) 고른 작품이 모두 규칙 위반이면 고정 이유(M5)로 대체한다. 마감이 지났으면
   대체하지 않고 504다. 형식이 맞는 응답에서 AI가 아무것도 고르지 않은 경우(`picks: []`)는 실패가 아니라
   "맞는 작품이 없다"는 판단이므로 대체·보충 없이 0편 결과로 끝낸다.
4. 3편이 안 되면 코드가 다음 관련도 후보를 정하고, AI는 그 작품들의 이유만 쓴다(한 번의 호출).
   AI가 부적합이라고 답하거나 호출이 실패하거나 시간이 부족하면 그 칸은 비우고 부족 안내를 한다
   (고정 이유로 채우지 않는다).
"""

import logging
from datetime import UTC, datetime, timedelta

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
    BackfillAnswer,
    backfill_input,
    conditions_summary,
    generation_input,
    parse_backfill,
    parse_generation,
)
from app.interpret import Interpreted
from app.messages import (
    IGNORED_RUNTIME_NOTICE,
    PEOPLE_ZERO_NOTICE,
    REFERENCE_ZERO_NOTICE,
    TV_EXCLUDED_NOTICE,
    ZERO_NOTICE,
    shortage_notice,
)
from app.schemas import RagRequest
from app.select import (
    BACKFILL_EXTRA_CANDIDATES,
    MAX_PICKS,
    NOTICE_MAX,
    Pick,
    accept_backfill,
    backfill_candidates,
    fallback_picks,
    length_note,
    tidy_text,
    validate_generation,
)

# 보충 호출은 recommend 마감보다 이만큼 이른 시각을 자기 마감으로 쓴다(이슈 #103). 보충이 늦어지거나 재시도하다 그
# 마감을 넘기면 오류(504)가 아니라 이미 고른 작품으로 끝난다(D54 "시간 부족이면 부족 결과"). recommend 전체 마감을
# 넘긴 경우는 지금처럼 오류다(02 5절).
BACKFILL_DEADLINE_MARGIN = timedelta(seconds=0.5)

logger = logging.getLogger(__name__)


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
    execution: dict[str, dict] = dict(candidates.execution)
    if interpreted.metrics is not None:  # 해석을 하지 않은 요청(장르 추천)은 실행하지 않은 단계를 기록하지 않는다
        execution["interpret"] = interpreted.metrics
    versions: dict[str, str | None] = {"generate": None, "backfill": None}
    query = request.query or state.get("semanticQuery") or "선택한 장르에 맞는 작품"
    summary = conditions_summary(state, labels)
    notice_from_ai: str | None = None
    picks: list[Pick] = []
    chose_nothing = False  # 형식이 맞는 응답에서 AI가 후보를 하나도 고르지 않음(생성 실패와 다르다)
    lengths = {"generate_trimmed": 0, "generate_dropped": 0, "backfill_trimmed": 0, "backfill_dropped": 0}

    if usable.all():
        remaining(deadline)  # 이미 마감이 지났으면 오류(504)
        generation = None
        try:
            raw, metrics = await generate_json(
                app,
                settings,
                GEN_SYSTEM,
                generation_input(query, summary, usable),
                GEN_SCHEMA,
                deadline,
                label=("generate", GEN_VERSION),
            )
            record(execution, versions, "generate", GEN_VERSION, metrics)
            generation = parse_generation(raw)  # 형식이 틀리면 None = 생성 실패
        except SearchError as exc:
            if exc.metrics:  # 실패한 호출도 시도 횟수를 기록한다. 마감 확인은 대체 직전에 한 번 한다
                record(execution, versions, "generate", GEN_VERSION, exc.metrics)
        if generation is not None:
            chose_nothing = not generation.picks
            checked_picks = validate_generation(generation.picks, usable, excluded)
            picks = checked_picks.picks
            notice_from_ai = ai_notice(generation.notice)
            lengths["generate_trimmed"] = checked_picks.trimmed  # 검증이 실제로 처리한 수(키로 다시 세지 않는다)
            lengths["generate_dropped"] = checked_picks.too_long
            if picks:
                picks = await backfill(
                    app, settings, query, summary, usable, picks, set(checked_picks.dropped), excluded, deadline,
                    execution, versions, lengths,
                )  # fmt: skip
        if not picks and not chose_nothing:
            remaining(deadline)  # 대체는 남은 시간이 있을 때만(생성 실패·전체 위반 모두 같다)
            picks = fallback_picks(usable, excluded)
            notice_from_ai = None
    log_lengths(request.requestId, lengths)
    return assemble(settings, state, interpreted, usable, picks, notice_from_ai, execution, versions)


def log_lengths(request_id: str, lengths: dict[str, int]) -> None:
    """60자 상한을 적용한 요청만 한 줄 남긴다(운영에서 빈도를 보기 위함). 이유 원문은 남기지 않는다.

    서비스에 로그 설정이 없어 경고 수준만 출력되므로 경고로 남긴다(검색 오류 로그와 같은 방식).
    """
    if any(lengths.values()):
        logger.warning(
            "Reason length cap applied: request=%s generate_trimmed=%d generate_dropped=%d "
            "backfill_trimmed=%d backfill_dropped=%d",
            request_id, lengths["generate_trimmed"], lengths["generate_dropped"],
            lengths["backfill_trimmed"], lengths["backfill_dropped"],
        )  # fmt: skip


def ai_notice(text: str | None) -> str | None:
    """생성 AI의 부족 안내. 한 줄로 정리하고, 비었거나 너무 길면 쓰지 않는다(기본 안내로 대신한다)."""
    tidy = tidy_text(text or "")
    return tidy if tidy and len(tidy) <= NOTICE_MAX else None


def record(execution: dict, versions: dict, stage: str, version: str, metrics: dict) -> None:
    """실제로 호출을 시도한 단계만 기록한다(시도 0회는 기록하지 않는다). 단계마다 생성 작업은 한 번이다."""
    if metrics.get("attempts", 0) > 0:
        execution[stage] = dict(metrics)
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
    lengths: dict[str, int] | None = None,
) -> list[Pick]:
    """3편이 안 되면 빈 칸보다 2편 많은 후보를 코드가 정하고, 그 작품들의 적합 여부와 이유를 **한 번의 호출**로 받는다.

    후보별로 따로 부르면 재시도 합계가 단계별 시도 횟수 상한(0~4)을 넘어 응답 검증이 실패할 수 있어, 한 번의 생성
    작업으로 묶는다(구현상의 선택이며 정본이 호출 횟수를 정한 것은 아니다). 적합한 작품을 후보 순서(점수순)로
    빈 칸만큼만 쓴다(이슈 #103). 적합한 작품이 모자라거나 호출이 실패하거나, 시작 전 남은 시간이 설정보다 적거나,
    보충 마감(recommend 마감 0.5초 전) 안에 끝나지 않으면 남은 칸은 비운다(고정 이유로 채우지 않는다).
    """
    empty = MAX_PICKS - len(picks)
    if empty <= 0:
        return picks  # 빈 칸이 없으면 보충하지 않는다(여분 2편만으로 호출하지 않는다)
    chosen = backfill_candidates(candidates, picks, skipped, excluded, empty + BACKFILL_EXTRA_CANDIDATES)
    if not chosen:
        return picks  # 후보 소진: 부족 결과를 허용한다
    left = seconds_left(deadline)
    if left <= 0:
        raise SearchError(504, "AI_TIMEOUT")  # 기한 초과는 부족 결과가 아니라 오류
    backfill_deadline = deadline - BACKFILL_DEADLINE_MARGIN
    if left <= settings.backfill_min_remaining_seconds or seconds_left(backfill_deadline) <= 0:
        return picks  # 남은 시간이 시작 기준 이하이거나 보충 마감이 지남: 부족 결과를 허용한다
    try:
        raw, metrics = await generate_json(
            app,
            settings,
            BACKFILL_SYSTEM,
            backfill_input(query, summary, chosen),
            BACKFILL_SCHEMA,
            backfill_deadline,
            label=("backfill", BACKFILL_VERSION),
        )
        record(execution, versions, "backfill", BACKFILL_VERSION, metrics)
        answers = parse_backfill(raw)
    except SearchError as exc:
        remaining(deadline)  # recommend 마감이 지났으면 504. 보충 마감만 지났으면 부족 결과
        if exc.metrics:
            record(execution, versions, "backfill", BACKFILL_VERSION, exc.metrics)
        return picks
    if answers is None:
        return picks  # 형식 오류
    by_key: dict[str, BackfillAnswer] = {}
    for answer in answers:
        by_key.setdefault(answer.content_key, answer)  # 같은 작품의 중복 항목은 첫 항목만
    result = list(picks)
    for candidate in chosen:  # 후보 순서(점수순)로, 항목이 없거나 후보 밖 키는 무시한다
        if len(result) >= MAX_PICKS:
            break  # 빈 칸을 다 채우면 나머지 적합 작품은 쓰지 않는다
        answer = by_key.get(candidate.content_key)
        note = length_note(answer.reason) if answer is not None and answer.suitable else None
        if lengths is not None and note is not None:  # 60자 상한 적용 집계(운영 로그용)
            lengths["backfill_trimmed" if note == "trimmed" else "backfill_dropped"] += 1
        accepted = accept_backfill(answer, candidate)
        if accepted is not None:
            result.append(accepted)
    if len(result) > len(picks) and seconds_left(backfill_deadline) <= 0:
        # 응답 처리·후보 검증까지 마친 확정 시점에 보충 마감을 넘겼다.
        # 새 작품을 붙이지 않고 부족 결과로 끝낸다(시도 기록은 남김).
        remaining(deadline)  # recommend 마감까지 지났으면 504
        return picks
    return result


def item(pick: Pick) -> dict:
    return {"contentId": pick.candidate.content_id, "reason": pick.reason}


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
        # 인물 조건을 풀지 않고 0편이면 인물 이름이나 다른 조건을 바꿔 보라고 안내한다(공통 스키마 5.1절)
        if candidates.reference_missing:
            # 기준 작품을 하나도 찾지 못해 검색하지 않았다. 조건을 넓히라는 안내가 아니라 제목을 확인해 달라고 한다
            base, code = REFERENCE_ZERO_NOTICE, "M1"
        else:
            base, code = PEOPLE_ZERO_NOTICE if state["filters"].get("people") else ZERO_NOTICE, "M1"
    elif count < MAX_PICKS:
        base, code = ai_notice or shortage_notice(count), "M5" if fixed else None
    else:
        base, code = None, "M5" if fixed else None
    # 미적용 조건(예: 드라마·예능의 러닝타임)이 있으면 결과 편수와 상관없이 그 사실을 알린다.
    # AI 안내가 이를 덮지 않는다.
    policy = IGNORED_RUNTIME_NOTICE if interpreted.ignored else None
    # 매체를 지정하지 않고 시간 조건만 있으면 함수가 TV를 제외한다. 편수와 관계없이 그 사실을 한 번 알린다.
    # 드라마·예능의 시간 조건 정책 안내(media가 series·variety일 때)와는 조건이 달라 겹치지 않는다.
    # 기준 작품을 찾지 못해 검색하지 않았으면 제외한 것이 없으므로 알리지 않는다.
    filters = state["filters"]
    tv_excluded = (
        TV_EXCLUDED_NOTICE
        if not candidates.reference_missing
        and not filters.get("media")
        and (filters.get("runtimeMin") is not None or filters.get("runtimeMax") is not None)
        else None
    )
    notice = " ".join(part for part in (base, policy, tv_excluded) if part) or None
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
            "promptVersions": {
                "interpret": interpreted.prompt_version if interpreted.metrics is not None else None,
                **versions,
            },
            "modelVersion": settings.generation_model,
            "mappingVersion": candidates.mapping_version,
            "policyVersion": candidates.policy_version,
            "embeddingProfile": candidates.embedding_profile,
            "mock": False,
            "execution": execution,
            "ignoredConditions": interpreted.ignored,
        },
    }


__all__ = ["recommend", "Candidate"]
