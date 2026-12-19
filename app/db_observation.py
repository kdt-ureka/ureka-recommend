"""검색 DB 호출당 JSON 로그 하나. 입력·응답·연결 정보·예외 원문은 받거나 기록하지 않는다."""

import asyncio
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg

from app.errors import SearchError

logger = logging.getLogger("uvicorn.error.search_db")
# Uvicorn 기본 설정에서도 정상 호출의 INFO 기록이 수집되게 이 계측 로거만 지정한다.
logger.setLevel(logging.INFO)
_CALL_SOURCE: ContextVar[str] = ContextVar("search_db_call_source", default="request")


@contextmanager
def readiness_observation() -> Iterator[None]:
    token = _CALL_SOURCE.set("readiness_probe")
    try:
        yield
    finally:
        _CALL_SOURCE.reset(token)


def failure_kind(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, psycopg.errors.ConnectionTimeout):
        return "connection_timeout"
    if isinstance(exc, psycopg.errors.QueryCanceled):
        return "query_canceled"
    if isinstance(exc, TimeoutError):
        return "deadline_timeout"
    if isinstance(exc, psycopg.Error):
        return "database_error"
    if isinstance(exc, SearchError):
        return "deadline_timeout" if exc.code == "AI_TIMEOUT" else "search_error"
    return "unexpected_error"


class SearchObservation:
    def __init__(self, version: int) -> None:
        self.version = version
        self.source = _CALL_SOURCE.get()
        self.started = time.perf_counter()
        self.durations: dict[str, float] = {}
        self.failures: list[dict[str, str]] = []
        self.close_started: float | None = None
        self.current_stage = "configuration"

    def failed(self, stage: str, exc: BaseException) -> None:
        self.failures.append({"stage": stage, "kind": failure_kind(exc)})

    @contextmanager
    def phase(self, stage: str) -> Iterator[None]:
        self.current_stage = stage
        started = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            self.failed(stage, exc)
            raise
        finally:
            self.durations[stage] = (time.perf_counter() - started) * 1000

    def finish_close(self) -> None:
        if self.close_started is not None:
            self.durations["close"] = (time.perf_counter() - self.close_started) * 1000

    def finish(self, exc: BaseException | None) -> None:
        if exc is not None and not self.failures:
            self.failed(self.current_stage, exc)
        record = {
            "event": "search_db_call",
            "source": self.source,
            "version": self.version,
            "outcome": "success" if exc is None else "failure",
            "total_ms": round((time.perf_counter() - self.started) * 1000, 3),
            "stage_ms": {key: round(value, 3) for key, value in self.durations.items()},
            "failures": self.failures,
        }
        # 메시지 자체가 JSON이므로 별도 formatter나 extra 필드 지원이 필요 없다.
        try:
            logger.log(logging.INFO if exc is None else logging.WARNING, json.dumps(record))
        except Exception:
            pass  # 로깅 실패가 검색 응답이나 취소 전파를 바꾸지 않는다
