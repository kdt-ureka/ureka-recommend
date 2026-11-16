"""화면 선택지 이름 조회 (content 공개 API API-CONTENT-001 `GET /api/content/v1/catalogs`).

chat이 보내는 화면 조건은 UUID뿐이라, 해석 프롬프트의 `<선택 조건>`에 넣을 이름을 여기서 얻는다.
선택지는 자주 바뀌지 않으므로 메모리에 잠시 보관한다. 받지 못하면 이름 없이 진행하지 않고 503으로 끝낸다.
"""

import time
from datetime import datetime

import httpx
from fastapi import FastAPI

from app.config import Settings
from app.embedding import remaining
from app.errors import SearchError

KINDS = ("genres", "situations", "moods", "eras")
CACHE_SECONDS = 600
REQUEST_LIMIT_SECONDS = 2.0


async def labels(app: FastAPI, settings: Settings, deadline: datetime) -> dict[str, dict[str, str]]:
    """{"genres": {UUID: 이름}, "situations": …, "moods": …, "eras": …}"""
    cached = getattr(app.state, "catalog_cache", None)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    if not settings.content_base_url:
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    try:
        async with httpx.AsyncClient(
            base_url=settings.content_base_url, transport=getattr(app.state, "catalog_transport", None)
        ) as client:
            response = await client.get(
                "/api/content/v1/catalogs", timeout=min(remaining(deadline), REQUEST_LIMIT_SECONDS)
            )
        response.raise_for_status()
        data = response.json()["data"]
        table = {kind: {str(item["id"]): str(item["label"]) for item in data[kind]} for kind in KINDS}
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None
    app.state.catalog_cache = (time.monotonic(), table)
    return table
