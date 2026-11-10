import asyncio
import json
import logging
import math
from datetime import datetime

import psycopg
from psycopg import sql

from app.config import Settings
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


def database_error(exc: psycopg.Error) -> SearchError:
    """Only allowlisted domain codes may cross the database boundary; never copy raw diagnostics."""
    if exc.sqlstate == "22023":
        detail = exc.diag.message_detail
        try:
            parsed = json.loads(detail) if isinstance(detail, str) and len(detail) <= 4096 else None
        except (ValueError, RecursionError):
            parsed = None
        code = parsed.get("domain_code") if isinstance(parsed, dict) else None
        if isinstance(code, str):
            if code in INPUT_DOMAIN_CODES:
                return SearchError(400, code)
            if code in CONFIGURATION_DOMAIN_CODES:
                return SearchError(503, code)
    if exc.sqlstate == "42501":
        logger.error("Search database failure: SEARCH_PERMISSION_DENIED")
    return SearchError(503, "COMMON_SERVICE_UNAVAILABLE")


async def search(settings: Settings, vector: list[float], spec: dict, deadline: datetime) -> dict:
    if not settings.pg_dsn.get_secret_value():
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    try:
        async with asyncio.timeout(remaining(deadline)):
            async with await psycopg.AsyncConnection.connect(
                settings.pg_dsn.get_secret_value(), connect_timeout=max(1, math.ceil(remaining(deadline)))
            ) as conn:
                await conn.execute(
                    "SELECT set_config('statement_timeout',%s,true)", (str(max(1, int(remaining(deadline) * 1000))),)
                )
                query = sql.SQL("SELECT rag.search_contents_v1(%s::{},%s::jsonb)").format(
                    sql.Identifier(settings.vector_schema, "vector")
                )
                cursor = await conn.execute(query, (json.dumps(vector), json.dumps(spec)))
                row = await cursor.fetchone()
                if not row or not isinstance(row[0], dict):
                    raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
                return row[0]
    except (TimeoutError, psycopg.errors.QueryCanceled):
        raise SearchError(504, "AI_TIMEOUT") from None
    except psycopg.Error as exc:
        raise database_error(exc) from None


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
