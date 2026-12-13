import asyncio
import math
from datetime import UTC, datetime

import httpx
from fastapi import FastAPI

from app import llm_metrics, observability
from app.config import Settings
from app.errors import SearchError

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_DELAY = 1.0


def retry_delay(attempt: int, base: float, retry_after: str | None) -> float:
    """재시도 전 대기 시간. 제공자의 Retry-After(초)나 두 배씩 늘린 값을 쓰되 어느 쪽이든 1초를 넘기지 않는다.

    전체 기한 안에 chat의 답변 생성 시간도 남겨야 하므로 외부 응답 값으로 오래 기다리지 않는다.
    """
    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except ValueError:
            seconds = -1.0
        if math.isfinite(seconds) and seconds >= 0:
            return min(seconds, MAX_RETRY_DELAY)
    return min(base * 2 ** (attempt - 1), MAX_RETRY_DELAY)


def remaining(deadline: datetime) -> float:
    seconds = (deadline - datetime.now(UTC)).total_seconds()
    if seconds <= 0:
        raise SearchError(504, "AI_TIMEOUT")
    return seconds


def validate_vector(values: object) -> list[float]:
    if not isinstance(values, list) or len(values) != 1024:
        raise SearchError(502, "AI_UPSTREAM_ERROR")
    if any(type(x) not in {int, float} or not math.isfinite(x) for x in values):
        raise SearchError(502, "AI_UPSTREAM_ERROR")
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 0 or not math.isfinite(norm):
        raise SearchError(502, "AI_UPSTREAM_ERROR")
    return [x / norm for x in values]


def input_tokens(payload: object) -> int | None:
    """임베딩 응답이 알려 준 입력 토큰 수. 응답에 없으면 None이다(추정하지 않는다). 지표에만 쓴다(이슈 #116)."""
    usage = payload.get("usageMetadata") if isinstance(payload, dict) else None
    value = usage.get("promptTokenCount") if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None


async def embed(
    app: FastAPI, settings: Settings, query: str, deadline: datetime, trace: str
) -> tuple[list[float], int]:
    if settings.embedding_model != "gemini-embedding-001" or not settings.gemini_api_key.get_secret_value():
        raise SearchError(503, "AI_UNAVAILABLE")
    sent = {"count": 0}  # 실제로 보낸 횟수. 기한이 지나 보내지 못한 경우(0)와 보냈지만 실패한 경우를 구별한다
    ok = False
    try:
        with observability.model_call(app, "embed", settings.embedding_model) as record:
            try:
                vector, attempts = await _embed_attempts(app, settings, query, deadline, sent)
            except SearchError as exc:
                record.attempts(sent["count"])
                record.failed(exc.status, exc.code)
                raise
            record.attempts(attempts)
            ok = True
            return vector, attempts
    finally:
        # 지표(이슈 #116). 요청 마감으로 호출이 중간에 끊겨도(취소) 보낸 시도는 실패로 센다
        llm_metrics.record(app, "embed", ok, {"attempts": sent["count"], "inputTokens": sent.get("inputTokens")})


async def _embed_attempts(
    app: FastAPI, settings: Settings, query: str, deadline: datetime, sent: dict
) -> tuple[list[float], int]:
    last = SearchError(503, "AI_UNAVAILABLE")
    sleep = getattr(app.state, "embedding_sleep", asyncio.sleep)
    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com",
        transport=getattr(app.state, "embedding_transport", None),
        headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
    ) as client:
        for attempt in range(1, settings.max_attempts + 1):
            retry_after = None
            try:
                async with asyncio.timeout(remaining(deadline)):
                    left = remaining(deadline)  # 남은 시간 확인을 모두 마친 뒤에 보낸 횟수를 올린다
                    sent["count"] = attempt
                    response = await client.post(
                        f"/v1beta/models/{settings.embedding_model}:embedContent",
                        json={
                            "model": "models/" + settings.embedding_model,
                            "content": {"parts": [{"text": query}]},
                            "taskType": "RETRIEVAL_QUERY",
                            "outputDimensionality": 1024,
                        },
                        timeout=left,
                    )
                if response.status_code in RETRYABLE_STATUS:
                    retry_after = response.headers.get("Retry-After")
                elif response.status_code != 200:
                    raise SearchError(502, "AI_UPSTREAM_ERROR")
                else:
                    payload = response.json()
                    # 벡터 검사보다 먼저 더한다. 응답은 왔지만 쓸 수 없어 버리는 경우에도 그 토큰은 쓴 것이다(이슈 #116)
                    tokens = input_tokens(payload)
                    if tokens is not None:
                        sent["inputTokens"] = (sent.get("inputTokens") or 0) + tokens
                    return validate_vector(payload["embedding"]["values"]), attempt
            except (httpx.TimeoutException, TimeoutError):
                last = SearchError(504, "AI_TIMEOUT")
            except httpx.TransportError:
                last = SearchError(503, "AI_UNAVAILABLE")
            except (KeyError, TypeError, ValueError):
                last = SearchError(502, "AI_UPSTREAM_ERROR")
            if attempt == settings.max_attempts:
                break
            # 기다린 뒤 남는 기한이 없으면 시간만 쓰므로 기다리지 않고 끝낸다.
            delay = retry_delay(attempt, settings.retry_base_delay, retry_after)
            if delay >= remaining(deadline):
                break
            await sleep(delay)
        remaining(deadline)
        raise last
