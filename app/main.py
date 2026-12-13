import asyncio
import re
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException
from starlette.responses import Response

from app import llm_metrics, mock, observability, readiness
from app.config import Settings, get_settings
from app.errors import MESSAGES, SearchError
from app.pipeline import run
from app.schemas import ErrorEnvelope, RagRequest, RagResponse


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """실제 모드에서 검색 스위치가 켜져 있으면 준비 점검 태스크를 하나만 띄운다(app/readiness.py)."""
    settings = get_settings()
    for name in (
        "search_probe",
        "mapping_rules",
    ):  # 같은 앱 객체를 다시 시작해도 이전 성공·매핑 스냅샷을 이어받지 않는다
        if hasattr(application.state, name):
            delattr(application.state, name)
    application.state.llm_metrics = llm_metrics.LlmMetrics()  # 프로세스가 시작할 때 0부터 센다(이슈 #116)
    task = None
    if not settings.mock_mode and settings.search_enabled:
        task = asyncio.create_task(readiness.monitor(application, settings))
    observability.start(application, settings)  # 꺼져 있으면 아무것도 하지 않는다(이슈 #61)
    try:
        yield
    finally:
        await observability.stop(application)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


app = FastAPI(title="Ureka Recommend", version="0.3.0", lifespan=lifespan)
SettingsDep = Annotated[Settings, Depends(get_settings)]


def error(request: Request, status: int, code: str) -> JSONResponse:
    return JSONResponse(
        {
            "error": {"code": code, "message": MESSAGES[code], "details": []},
            "meta": {"requestId": getattr(request.state, "trace", str(uuid4()))},
        },
        status_code=status,
    )


@app.middleware("http")
async def trace(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    value = request.headers.get("X-Request-Id", "")
    request.state.trace = value if re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) else str(uuid4())
    try:
        response = await call_next(request)
    except SearchError as exc:
        response = error(request, exc.status, exc.code)
    except Exception:
        response = error(request, 500, "INTERNAL_ERROR")
    response.headers["X-Request-Id"] = request.state.trace
    return response


@app.exception_handler(SearchError)
async def domain_error(request: Request, exc: SearchError) -> JSONResponse:
    return error(request, exc.status, exc.code)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error(request, 400, "COMMON_INVALID_INPUT")


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return error(
        request, exc.status_code, "COMMON_METHOD_NOT_ALLOWED" if exc.status_code == 405 else "COMMON_NOT_FOUND"
    )


def internal(settings: SettingsDep, x_internal_token: Annotated[str | None, Header()] = None) -> None:
    expected = settings.internal_service_token.get_secret_value()
    if not expected or not secrets.compare_digest(expected, x_internal_token or ""):
        raise SearchError(401, "AUTH_UNAUTHORIZED")


def metrics_auth(settings: SettingsDep, authorization: Annotated[str | None, Header()] = None) -> None:
    """지표 전용 토큰(`RECOMMEND_METRICS_TOKEN`, Bearer). 추천 요청의 내부 토큰과 따로 둔다. 미설정이면 항상 401이다."""
    expected = settings.recommend_metrics_token.get_secret_value()
    given = (authorization or "").encode()
    if not expected or not secrets.compare_digest(f"Bearer {expected}".encode(), given):
        raise SearchError(401, "AUTH_UNAUTHORIZED")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request, settings: SettingsDep) -> JSONResponse:
    # 모의 모드: 모의 작품 ID 설정이 계약에 맞을 때만 준비됨(추천 응답이 503이 되는 설정을 미리 드러냄).
    # 실제 모드: 검색 스위치가 켜져 있고 설정이 맞고 백그라운드 점검(v2 검색 함수 최소 호출)이
    # 최근에 성공했을 때만 준비됨.
    # 요청마다 DB를 부르지 않고 캐시된 점검 결과만 읽는다(app/readiness.py).
    ready = mock.config_valid(settings) if settings.mock_mode else readiness.ready(request.app, settings)
    return JSONResponse(
        {"status": "ok" if ready else "not_ready", "mode": "mock" if settings.mock_mode else "real"},
        status_code=200 if ready else 503,
    )


@app.get("/internal/v1/metrics", dependencies=[Depends(metrics_auth)], include_in_schema=False)
async def metrics(request: Request) -> PlainTextResponse:
    """AI 호출 수·시도 횟수·토큰 수(Prometheus 글 형식, 이슈 #116). 파드마다 따로 세고 재시작하면 0부터다."""
    return PlainTextResponse(
        llm_metrics.of(request.app).render(), media_type="text/plain; version=0.0.4; charset=utf-8"
    )


@app.post(
    "/internal/v1/recommendations",
    response_model=RagResponse,
    response_model_exclude_unset=True,
    dependencies=[Depends(internal)],
    responses={status: {"model": ErrorEnvelope} for status in (400, 401, 500, 502, 503, 504)},
)
async def recommendations(request: Request, body: RagRequest, settings: SettingsDep) -> dict:
    if request.headers.get("X-Request-Id", body.requestId) != body.requestId:
        raise SearchError(400, "COMMON_INVALID_INPUT")
    request.state.trace = body.requestId
    # deadlineAt은 chat 예약시간을 뺀 recommend 전용 마감이다. 서버 상한 15초도 함께 지킨다.
    deadline = min(body.deadlineAt, datetime.now(UTC) + timedelta(seconds=15))
    with observability.request_span(app, body.requestId, body.requestKind) as record:
        record.question(body.query)  # LANGFUSE_CAPTURE_TEXT가 켜진 로컬·평가에서만 실린다(기본 안 보냄)
        try:
            async with asyncio.timeout(max(0, (deadline - datetime.now(UTC)).total_seconds())):
                result = await run(app, settings, body, deadline)
        except TimeoutError:
            record.failed(504, "AI_TIMEOUT")
            raise SearchError(504, "AI_TIMEOUT") from None
        except SearchError as exc:
            record.failed(exc.status, exc.code)
            raise
        record.status(200)
        return result


def contract_openapi() -> dict:
    if app.openapi_schema is None:
        document = get_openapi(title=app.title, version=app.version, routes=app.routes)
        document["paths"]["/internal/v1/recommendations"]["post"]["responses"].pop("422", None)
        app.openapi_schema = document
    return app.openapi_schema


app.openapi = contract_openapi
