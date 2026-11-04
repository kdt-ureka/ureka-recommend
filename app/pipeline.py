"""추천 파이프라인.

지금은 mock 만 있다. 실제 구현 순서(자리):
  1. interpret  — 질문 해석 (Gemini, prompts/interp-v3.1.txt) → intent · 조건
  2. retrieve   — OTT · 장르 · 시기 필터 + pgvector 검색 (work_embeddings)
  3. generate   — 추천 이유 생성 (Gemini, prompts/gen-v3.txt) → picks · notice
"""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from . import sse
from .config import Settings
from .schemas import RecommendRequest, RecommendResult

FIXTURES = Path(__file__).parent / "fixtures"
PERSONA_LINE = "오늘 같은 날엔 이런 작품 어때요?"
ERROR_MESSAGE = "잠시 문제가 생겼어요. 다시 시도해 주세요."  # M6


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


async def mock_stream(req: RecommendRequest, delay: float = 0.03) -> AsyncIterator[str]:
    scenario = req.scenario or "ok-3"
    yield sse.accepted()
    await asyncio.sleep(delay * 10)
    if scenario == "error":
        e = load_fixture("error")
        yield sse.error(e["code"], e["message"])
        return
    for ch in PERSONA_LINE:
        yield sse.delta(ch)
        await asyncio.sleep(delay)
    yield sse.result(RecommendResult.model_validate(load_fixture(scenario)))
    yield sse.done()


async def real_stream(req: RecommendRequest, settings: Settings) -> AsyncIterator[str]:
    # TODO(파이프라인 담당): interpret → retrieve → generate
    yield sse.accepted()
    yield sse.error("NOT_IMPLEMENTED", ERROR_MESSAGE)


async def recommend_stream(req: RecommendRequest, settings: Settings) -> AsyncIterator[str]:
    stream = mock_stream(req) if settings.mock_mode else real_stream(req, settings)
    try:
        async for chunk in stream:
            yield chunk
    except Exception:
        yield sse.error("INTERNAL", ERROR_MESSAGE)
