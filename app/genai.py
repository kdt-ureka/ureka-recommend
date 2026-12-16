"""Gemini 생성(generateContent) 호출 어댑터.

설계(프롬프트 전략 2절·GenAI-CN 3-5): temperature 0, JSON 스키마 고정 출력, thinking 최소.
Gemini 3 계열은 thinking을 완전히 끌 수 없어 thinkingLevel minimal을 쓴다(2026-11-16 실제 호출로 수용 확인).
재시도는 일시적인 통신 오류(429·5xx·시간 초과·연결 오류)만. 형식 오류·안전 차단은 다시 부르지 않는다.
시도 횟수·대기·마감 규칙은 임베딩과 같다(docs#48 5절: 실패만 기본 3회·최대 4회, 남은 마감 안에서).
"""

import asyncio
import json
import time
from datetime import datetime

import httpx
from fastapi import FastAPI

from app import llm_metrics, observability
from app.config import Settings
from app.embedding import RETRYABLE_STATUS, remaining, retry_delay
from app.errors import SearchError


async def generate_json(
    app: FastAPI,
    settings: Settings,
    system: str,
    user: str,
    schema: dict,
    deadline: datetime,
    *,
    label: tuple[str, str] | None = None,
    trace_output: bool = False,
    unanswered_outcome: str | None = None,
) -> tuple[dict, dict]:
    """JSON 객체 하나를 생성해 (결과, 실행 기록)을 돌려준다. 실행 기록은 metadata.execution 한 단계 형식이다.

    label은 (단계 이름, 프롬프트 버전)이다. 추적(app/observability.py)에만 쓰고 호출 내용에는 영향을 주지 않는다.
    trace_output이 참이면 추적에 모델 출력 원문(검증 전)을 넘긴다. 실제로 보내는지는 LANGFUSE_CAPTURE_TEXT가
    정한다(기본 안 보냄).
    unanswered_outcome은 이 호출이 답을 받기 전에 끝났을 때(부른 쪽이 거둠, 요청 취소, 요청 마감의 시간 초과) 지표에
    적을 결과 이름이다. 주지 않으면 지금처럼 실패로 센다. 답을 기다리지 않고 거둘 수 있는 보조 호출만 준다(실패율에
    넣지 않으려고). 취소와 마감 시간 초과를 함께 묶는다. 요청 마감 때는 이 호출의 시간 제한과 부른 쪽의 취소가 거의
    같은 때에 닿아, 어느 쪽이 먼저인지가 그때그때 다르기 때문이다.
    """
    if not settings.gemini_api_key.get_secret_value() or not settings.generation_model:
        raise SearchError(503, "AI_UNAVAILABLE")
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": schema,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }
    started = time.monotonic()
    metrics = {"attempts": 0, "latencyMs": None, "inputTokens": None, "outputTokens": None, "estimatedCostUsd": None}
    last = SearchError(503, "AI_UNAVAILABLE")
    sleep = getattr(app.state, "genai_sleep", asyncio.sleep)
    stage, prompt_version = label or ("generate_json", None)
    ok = False
    outcome = None
    try:
        with observability.model_call(app, stage, settings.generation_model, prompt_version) as record:
            try:
                result = await _attempts(app, settings, body, deadline, metrics, started, last, sleep)
            except SearchError as exc:
                # 실패해도 시도 횟수를 알 수 있게 실행 기록을 오류에 붙인다
                exc.metrics = metrics
                record.metrics(metrics)
                record.failed(exc.status, exc.code)
                if exc.code == "AI_TIMEOUT":
                    outcome = unanswered_outcome  # 시간 초과는 모두 요청 마감이다(시도마다 남은 마감을 쓴다)
                raise
            record.metrics(metrics)
            if trace_output:
                record.answer(result[0])
            ok = True
            return result
    except asyncio.CancelledError:
        outcome = unanswered_outcome
        raise
    finally:
        # 지표(이슈 #116). 요청 마감으로 호출이 중간에 끊겨도(취소) 보낸 시도는 실패로 센다. 답을 받기 전에 끝난
        # 보조 호출은 부른 쪽이 정한 이름으로 센다(`unanswered_outcome`)
        llm_metrics.record(app, stage, ok, metrics, outcome)


async def _attempts(app, settings, body, deadline, metrics, started, last, sleep) -> tuple[dict, dict]:
    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com",
        transport=getattr(app.state, "genai_transport", None),
        headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
    ) as client:
        for attempt in range(1, settings.max_attempts + 1):
            left = remaining(deadline)  # 마감이 지났으면 보내지 않고 끝낸다(시도로 세지 않는다)
            metrics["attempts"] = attempt  # 실제로 보내는 요청만 센다
            retry_after = None
            try:
                async with asyncio.timeout(left):  # 확인한 남은 시간을 그대로 쓴다(세고 나서 다시 검사하지 않는다)
                    response = await client.post(
                        f"/v1beta/models/{settings.generation_model}:generateContent",
                        json=body,
                        timeout=left,
                    )
                if response.status_code in RETRYABLE_STATUS:
                    retry_after = response.headers.get("Retry-After")
                elif response.status_code != 200:
                    # 인증·설정·요청 오류는 다시 불러도 같으므로 바로 끝낸다.
                    raise SearchError(502, "AI_UPSTREAM_ERROR")
                else:
                    metrics["latencyMs"] = round((time.monotonic() - started) * 1000, 1)
                    return parse_reply(response, metrics), metrics
            except (httpx.TimeoutException, TimeoutError):
                last = SearchError(504, "AI_TIMEOUT")
            except httpx.TransportError:
                last = SearchError(503, "AI_UNAVAILABLE")
            if attempt == settings.max_attempts:
                break
            delay = retry_delay(attempt, settings.retry_base_delay, retry_after)
            if delay >= remaining(deadline):
                break
            await sleep(delay)
        remaining(deadline)
        raise last


def parse_reply(response: httpx.Response, metrics: dict) -> dict:
    """응답에서 JSON 객체를 꺼낸다. 본문이 JSON이 아님·안전 차단·빈 응답·형식 오류는 재시도하지 않는 502다."""
    try:
        payload = response.json()
        usage = payload.get("usageMetadata") or {}
        for key, field in (("inputTokens", "promptTokenCount"), ("outputTokens", "candidatesTokenCount")):
            value = usage.get(field)
            # 모르는 값은 0이 아니라 null(docs#48 3절)
            metrics[key] = value if type(value) is int and value >= 0 else None
        candidate = payload["candidates"][0]
        if candidate.get("finishReason") not in (None, "STOP"):
            raise ValueError("Generation did not finish normally")
        text = "".join(part.get("text", "") for part in candidate["content"]["parts"])
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Generated JSON is not an object")
        return data
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, RecursionError):
        raise SearchError(502, "AI_UPSTREAM_ERROR") from None
