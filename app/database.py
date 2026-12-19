import asyncio
import json
import logging
import math
import time
from datetime import datetime

import psycopg
from psycopg import sql

from app.config import Settings
from app.db_observation import SearchObservation
from app.embedding import remaining
from app.errors import SearchError

logger = logging.getLogger(__name__)

INPUT_DOMAIN_CODES = frozenset({"INVALID_SEARCH_INPUT", "UNKNOWN_OR_INACTIVE_OPTION", "NO_ACTIVE_SELECTED_PROVIDER"})
CONFIGURATION_DOMAIN_CODES = frozenset(
    {
        "MAPPING_VERSION_MISMATCH",
        "POLICY_VERSION_UNAVAILABLE",
        "EMBEDDING_PROFILE_MISMATCH",
        "CONTENT_MAPPING_INCONSISTENT",
    }
)


# v2·v3 함수의 계약 위반 코드. 사용자 입력 문제가 아니라 어댑터와 DB 사이의 계약 불일치이므로 400이 아니라 503이다.
CONTRACT_VIOLATION_CODES = frozenset({"INVALID_SEARCH_INPUT", "UNSUPPORTED_FILTER"})


# DB가 알려 준 재시도 가능한 상태만 일시적이다: 연결 없음·끊김, 종료 중·접속 불가, 접속 수 초과
TRANSIENT_SQLSTATES = frozenset({"08003", "08006", "57P01", "57P02", "57P03", "53300"})


def is_transient(exc: psycopg.Error) -> bool:
    """DB가 재시도 가능하다고 알려 준 일시 장애이거나 드라이버가 보고한 연결 시간 초과인지.

    원인을 확인할 수 없는 오류는 일시적이 아니다. SQLSTATE가 없는 연결 오류(잘못된 주소·소켓 경로, DNS, TLS, 인증 전
    오류)와 프로토콜 위반(08P01), 권한·함수 없음·계약 위반은 모두 일시적이 아니라서 준비 점검이 바로 반영한다(이전
    성공이 최근이어도 설정 오류를 숨기지 않는다). 내장 시간 초과는 `_call`이 따로 일시적으로 표시한다. 오류 문자열은
    비교하지 않는다.
    """
    return isinstance(exc, psycopg.errors.ConnectionTimeout) or exc.sqlstate in TRANSIENT_SQLSTATES


def database_error(exc: psycopg.Error, version: int = 1) -> SearchError:
    """Only allowlisted domain codes may cross the database boundary; never copy raw diagnostics."""
    if exc.sqlstate == "22023":
        detail = exc.diag.message_detail
        try:
            parsed = json.loads(detail) if isinstance(detail, str) and len(detail) <= 4096 else None
        except (ValueError, RecursionError):
            parsed = None
        code = parsed.get("domain_code") if isinstance(parsed, dict) else None
        if isinstance(code, str):
            if version >= 2 and code in CONTRACT_VIOLATION_CODES:
                logger.error("Search v%s contract violation: %s", version, code)  # 허용 목록의 코드만 기록한다
                return SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
            if code in INPUT_DOMAIN_CODES:
                return SearchError(400, code)
            if code in CONFIGURATION_DOMAIN_CODES:
                return SearchError(503, code)
    if exc.sqlstate == "42501":
        logger.error("Search database failure: SEARCH_PERMISSION_DENIED")
    return SearchError(503, "COMMON_SERVICE_UNAVAILABLE", transient=is_transient(exc))


async def _call(
    settings: Settings, function: str, vector: list[float], spec: dict, deadline: datetime, version: int
) -> dict:
    observation = SearchObservation(version)
    failure = None
    try:
        if not settings.pg_dsn.get_secret_value():
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        try:
            observation.current_stage = "deadline"
            async with asyncio.timeout(remaining(deadline)):
                with observation.phase("connect"):
                    connection = await psycopg.AsyncConnection.connect(
                        settings.pg_dsn.get_secret_value(), connect_timeout=max(1, math.ceil(remaining(deadline)))
                    )
                body_error = None
                try:
                    async with connection as conn:
                        try:
                            with observation.phase("statement_timeout"):
                                await conn.execute(
                                    "SELECT set_config('statement_timeout',%s,true)",
                                    (str(max(1, int(remaining(deadline) * 1000))),),
                                )
                            with observation.phase("execute_fetch"):
                                query = sql.SQL("SELECT rag.{}(%s::{},%s::jsonb)").format(
                                    sql.Identifier(function), sql.Identifier(settings.vector_schema, "vector")
                                )
                                cursor = await conn.execute(query, (json.dumps(vector), json.dumps(spec)))
                                row = await cursor.fetchone()
                                if not row or not isinstance(row[0], dict):
                                    raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
                            return row[0]
                        except BaseException as exc:
                            body_error = exc
                            raise
                        finally:
                            observation.close_started = time.perf_counter()
                except BaseException as exc:
                    # 본문 실패는 phase가 이미 기록한다. 연결 진입·종료 실패만 여기서 추가한다.
                    if exc is not body_error:
                        observation.failed("close" if observation.close_started is not None else "connect", exc)
                    raise
                finally:
                    observation.finish_close()
        except (TimeoutError, psycopg.errors.QueryCanceled) as exc:
            if isinstance(exc, TimeoutError):
                for failure in observation.failures:
                    if failure["kind"] == "cancelled":
                        failure["kind"] = "deadline_timeout"
            raise SearchError(504, "AI_TIMEOUT", transient=True) from None
        except psycopg.Error as exc:
            raise database_error(exc, version) from None
    except BaseException as exc:
        failure = exc
        raise
    finally:
        observation.finish(failure)


async def search(settings: Settings, vector: list[float], spec: dict, deadline: datetime) -> dict:
    return await _call(settings, "search_contents_v1", vector, spec, deadline, 1)


async def search_v2(settings: Settings, vector: list[float], spec: dict, deadline: datetime) -> dict:
    """rag.search_contents_v2. statement_timeout은 v1과 같이 남은 시간으로 정한다(CN 요청)."""
    return await _call(settings, "search_contents_v2", vector, spec, deadline, 2)


async def search_v3(settings: Settings, vector: list[float], spec: dict, deadline: datetime) -> dict:
    """rag.search_contents_v3(이슈 #96). 실행 제한 시간과 오류 처리는 v2와 같다(계약 위반은 503)."""
    return await _call(settings, "search_contents_v3", vector, spec, deadline, 3)


async def ready(settings: Settings) -> bool:
    try:
        async with asyncio.timeout(2):
            async with await psycopg.AsyncConnection.connect(
                settings.pg_dsn.get_secret_value(), connect_timeout=2
            ) as conn:
                cursor = await conn.execute(
                    "SELECT EXISTS(SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace "
                    "WHERE n.nspname='rag' AND p.proname='search_contents_v1' AND p.pronargs=2 "
                    "AND has_function_privilege(p.oid,'EXECUTE'))"
                )
                return (await cursor.fetchone())[0]
    except (psycopg.Error, TimeoutError):
        return False
