import asyncio
import math
from datetime import UTC, datetime

import httpx
from fastapi import FastAPI

from app.config import Settings
from app.errors import SearchError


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


async def embed(
    app: FastAPI, settings: Settings, query: str, deadline: datetime, trace: str
) -> tuple[list[float], int]:
    if settings.embedding_model != "gemini-embedding-001" or not settings.gemini_api_key.get_secret_value():
        raise SearchError(503, "AI_UNAVAILABLE")
    last = SearchError(503, "AI_UNAVAILABLE")
    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com",
        transport=getattr(app.state, "embedding_transport", None),
        headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value(), "X-Request-Id": trace},
    ) as client:
        for attempt in range(1, settings.max_attempts + 1):
            try:
                async with asyncio.timeout(remaining(deadline)):
                    response = await client.post(
                        f"/v1beta/models/{settings.embedding_model}:embedContent",
                        json={
                            "model": "models/" + settings.embedding_model,
                            "content": {"parts": [{"text": query}]},
                            "taskType": "RETRIEVAL_QUERY",
                            "outputDimensionality": 1024,
                        },
                        timeout=remaining(deadline),
                    )
                if response.status_code in {429, 500, 502, 503, 504}:
                    continue
                if response.status_code != 200:
                    raise SearchError(502, "AI_UPSTREAM_ERROR")
                return validate_vector(response.json()["embedding"]["values"]), attempt
            except (httpx.TimeoutException, TimeoutError):
                last = SearchError(504, "AI_TIMEOUT")
            except httpx.TransportError:
                last = SearchError(503, "AI_UNAVAILABLE")
            except (KeyError, TypeError, ValueError):
                last = SearchError(502, "AI_UPSTREAM_ERROR")
        remaining(deadline)
        raise last
