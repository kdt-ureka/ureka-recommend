import asyncio
import re
import secrets
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.responses import Response

from app import database
from app.config import Settings, get_settings
from app.errors import MESSAGES, SearchError
from app.mapping import load_rules
from app.pipeline import run
from app.schemas import ErrorEnvelope, SearchRequest, SearchResponse

app = FastAPI(title="Ureka Recommend search", version="0.2.0")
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


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(settings: SettingsDep) -> JSONResponse:
    ready = settings.mock_mode
    if not ready and settings.gemini_api_key.get_secret_value() and settings.pg_dsn.get_secret_value():
        try:
            load_rules(settings)
            ready = await database.ready(settings)
        except SearchError:
            ready = False
    return JSONResponse(
        {"status": "ok" if ready else "not_ready", "mode": "mock" if settings.mock_mode else "real"},
        status_code=200 if ready else 503,
    )


@app.post(
    "/internal/v1/recommendations",
    response_model=SearchResponse,
    dependencies=[Depends(internal)],
    responses={status: {"model": ErrorEnvelope} for status in (400, 401, 500, 502, 503, 504)},
)
async def recommendations(request: Request, body: SearchRequest, settings: SettingsDep) -> dict:
    if request.headers.get("X-Request-Id", body.requestId) != body.requestId:
        raise SearchError(400, "COMMON_INVALID_INPUT")
    request.state.trace = body.requestId
    deadline = min(body.deadlineAt, datetime.now(UTC) + timedelta(seconds=15))
    try:
        async with asyncio.timeout(max(0, (deadline - datetime.now(UTC)).total_seconds())):
            return await run(app, settings, body, deadline)
    except TimeoutError:
        raise SearchError(504, "AI_TIMEOUT") from None


def contract_openapi() -> dict:
    if app.openapi_schema is None:
        document = get_openapi(title=app.title, version=app.version, routes=app.routes)
        document["paths"]["/internal/v1/recommendations"]["post"]["responses"].pop("422", None)
        app.openapi_schema = document
    return app.openapi_schema


app.openapi = contract_openapi
