"""단계 실패·시간 초과·취소 관측과 기존 공개 오류 계약을 함께 확인한다. 실제 DB/LLM 호출 없음."""

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from app import database, db_observation, readiness
from app.config import Settings
from app.errors import SearchError

SECRET = "private-dsn-vector-spec-diagnostic"


class Connection:
    def __init__(self, stage=None, error=None, *, close_error=None, gate=None, clock=None):
        self.stage, self.error, self.close_error = stage, error, close_error
        self.gate, self.clock = gate, clock
        self.closed = False
        self.calls = 0

    async def step(self, stage):
        if self.clock is not None:
            self.clock[0] += 0.01
        if self.stage == stage:
            if self.gate is not None:
                self.gate.set()
                await asyncio.Event().wait()
            raise self.error

    async def __aenter__(self):
        await self.step("enter")
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        await self.step("close")
        if self.close_error:
            raise self.close_error
        return False

    async def execute(self, *args):
        self.calls += 1
        await self.step("statement_timeout" if self.calls == 1 else "execute")
        return self

    async def fetchone(self):
        await self.step("fetch")
        return ({"status": "OK"},)


def patch(monkeypatch, **kwargs):
    conn = Connection(**kwargs)

    async def connect(*args, **kwargs):
        await conn.step("connect")
        return conn

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", connect)
    return conn


def call(version=3, deadline=None):
    function = {1: database.search, 2: database.search_v2, 3: database.search_v3}[version]
    return function(
        Settings(_env_file=None, pg_dsn=f"postgresql://{SECRET}"),
        [1.23456789],
        {"private": SECRET},
        deadline or datetime.now(UTC) + timedelta(seconds=3),
    )


def records(caplog):
    return [json.loads(r.message) for r in caplog.records if r.name == db_observation.logger.name]


@pytest.mark.parametrize("version", [1, 2, 3])
def test_success_timings_are_per_stage_and_contain_no_input(monkeypatch, caplog, version):
    clock = [0.0]
    monkeypatch.setattr(db_observation.time, "perf_counter", lambda: clock[0])
    conn = patch(monkeypatch, clock=clock)
    with caplog.at_level(logging.INFO):
        assert asyncio.run(call(version)) == {"status": "OK"}
    (row,) = records(caplog)
    assert row["source"] == "request" and row["version"] == version
    assert row["outcome"] == "success" and row["failures"] == []
    assert row["stage_ms"] == {"connect": 10, "statement_timeout": 10, "execute_fetch": 20, "close": 10}
    assert row["total_ms"] == 60  # 연결 컨텍스트 진입도 total에 포함한다
    assert conn.closed
    assert SECRET not in caplog.text and "1.23456789" not in caplog.text


@pytest.mark.parametrize(
    "stage,observed",
    [
        ("connect", "connect"),
        ("enter", "connect"),
        ("statement_timeout", "statement_timeout"),
        ("execute", "execute_fetch"),
        ("fetch", "execute_fetch"),
        ("close", "close"),
    ],
)
@pytest.mark.parametrize(
    "error,status,code,transient,kind",
    [
        (TimeoutError(SECRET), 504, "AI_TIMEOUT", True, "deadline_timeout"),
        (psycopg.errors.QueryCanceled(SECRET), 504, "AI_TIMEOUT", True, "query_canceled"),
        (psycopg.errors.ConnectionTimeout(SECRET), 503, "COMMON_SERVICE_UNAVAILABLE", True, "connection_timeout"),
        (psycopg.errors.InsufficientPrivilege(SECRET), 503, "COMMON_SERVICE_UNAVAILABLE", False, "database_error"),
        (psycopg.errors.AdminShutdown(SECRET), 503, "COMMON_SERVICE_UNAVAILABLE", True, "database_error"),
    ],
)
def test_failure_stage_does_not_change_public_error(
    monkeypatch, caplog, stage, observed, error, status, code, transient, kind
):
    patch(monkeypatch, stage=stage, error=error)
    with pytest.raises(SearchError) as caught:
        asyncio.run(call())
    assert (caught.value.status, caught.value.code, caught.value.transient) == (status, code, transient)
    (row,) = records(caplog)
    assert row["outcome"] == "failure"
    assert row["failures"] == [{"stage": observed, "kind": kind}]
    assert SECRET not in caplog.text and all(r.exc_info is None for r in caplog.records)


@pytest.mark.parametrize(
    "stage,observed",
    [
        ("connect", "connect"),
        ("statement_timeout", "statement_timeout"),
        ("execute", "execute_fetch"),
        ("fetch", "execute_fetch"),
        ("close", "close"),
    ],
)
@pytest.mark.parametrize("external_cancel", [False, True])
def test_real_async_deadline_and_external_cancellation(monkeypatch, caplog, stage, observed, external_cancel):
    async def run():
        gate = asyncio.Event()
        conn = patch(monkeypatch, stage=stage, gate=gate)
        deadline = datetime.now(UTC) + timedelta(seconds=3 if external_cancel else 0.02)
        task = asyncio.create_task(call(deadline=deadline))
        await gate.wait()
        if external_cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(SearchError) as caught:
                await task
            assert (caught.value.status, caught.value.code, caught.value.transient) == (504, "AI_TIMEOUT", True)
        if stage != "connect":
            assert conn.closed

    asyncio.run(run())
    (row,) = records(caplog)
    assert row["failures"] == [{"stage": observed, "kind": "cancelled" if external_cancel else "deadline_timeout"}]
    assert SECRET not in caplog.text


def test_body_and_cleanup_failures_are_both_visible(monkeypatch, caplog):
    patch(monkeypatch, stage="execute", error=psycopg.errors.QueryCanceled(SECRET), close_error=TimeoutError(SECRET))
    with pytest.raises(SearchError) as caught:
        asyncio.run(call())
    assert caught.value.code == "AI_TIMEOUT"
    (row,) = records(caplog)
    assert row["failures"] == [
        {"stage": "execute_fetch", "kind": "query_canceled"},
        {"stage": "close", "kind": "deadline_timeout"},
    ]


def test_probe_context_is_task_local_and_restored_after_failure(monkeypatch, caplog):
    patch(monkeypatch)

    async def probe_call():
        with db_observation.readiness_observation():
            await asyncio.sleep(0)
            await call()
            raise ValueError(SECRET)

    async def run():
        await asyncio.gather(probe_call(), call(), return_exceptions=True)
        await call()

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    assert sorted(row["source"] for row in records(caplog)) == ["readiness_probe", "request", "request"]
    assert SECRET not in caplog.text


def test_actual_probe_path_marks_database_and_resets_context(monkeypatch, caplog, tmp_path):
    from tests.test_readiness import RULES3, make_settings
    from tests.test_search_v2 import make_result

    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps(RULES3))
    settings = make_settings(str(mapping))
    patch(monkeypatch)

    async def function(settings, vector, body, deadline):
        await database.search_v2(settings, vector, body, deadline)
        return make_result(body, 0, 0, 0.0)

    monkeypatch.setattr(readiness, "search_v2", function)
    with caplog.at_level(logging.INFO):
        assert asyncio.run(readiness.probe(settings, RULES3)) == readiness.OK
        asyncio.run(call())
    assert [row["source"] for row in records(caplog)] == ["readiness_probe", "request"]


def test_logging_failure_does_not_change_success_or_error(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(db_observation.logger, "log", broken)
    patch(monkeypatch)
    assert asyncio.run(call()) == {"status": "OK"}
    patch(monkeypatch, stage="connect", error=TimeoutError(SECRET))
    with pytest.raises(SearchError) as caught:
        asyncio.run(call())
    assert caught.value.code == "AI_TIMEOUT"


@pytest.mark.parametrize("missing_dsn", [False, True])
def test_pre_connection_errors_are_observed_without_connecting(monkeypatch, caplog, missing_dsn):
    async def forbidden(*args, **kwargs):
        pytest.fail("pre-connection errors must not open a connection")

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", forbidden)
    settings = Settings(_env_file=None, pg_dsn="" if missing_dsn else f"postgresql://{SECRET}")
    with pytest.raises(SearchError) as caught:
        asyncio.run(database.search_v3(settings, [1.0], {}, datetime.now(UTC) - timedelta(seconds=1)))
    assert (caught.value.status, caught.value.code, caught.value.transient) == (
        (503, "COMMON_SERVICE_UNAVAILABLE", False) if missing_dsn else (504, "AI_TIMEOUT", False)
    )
    (row,) = records(caplog)
    assert row["stage_ms"] == {}
    assert row["failures"] == [
        {
            "stage": "configuration" if missing_dsn else "deadline",
            "kind": "search_error" if missing_dsn else "deadline_timeout",
        }
    ]
    assert SECRET not in caplog.text


def test_unknown_failure_is_observed_and_propagated_unchanged(monkeypatch, caplog):
    error = ValueError(SECRET)
    conn = patch(monkeypatch, stage="fetch", error=error)
    with pytest.raises(ValueError) as caught:
        asyncio.run(call())
    assert caught.value is error and conn.closed
    (row,) = records(caplog)
    assert row["failures"] == [{"stage": "execute_fetch", "kind": "unexpected_error"}]
    assert SECRET not in caplog.text


def test_success_log_reaches_default_uvicorn_stderr():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import logging.config; from uvicorn.config import LOGGING_CONFIG; "
                "logging.config.dictConfig(LOGGING_CONFIG); "
                "from app.db_observation import SearchObservation; SearchObservation(3).finish(None)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr.count('"event": "search_db_call"') == 1
    assert '"outcome": "success"' in result.stderr
    assert not result.stdout


def test_success_inside_callers_exception_handler_is_still_success(monkeypatch, caplog):
    patch(monkeypatch)
    with caplog.at_level(logging.INFO):
        try:
            raise ValueError(SECRET)
        except ValueError:
            assert asyncio.run(call()) == {"status": "OK"}
    (row,) = records(caplog)
    assert row["outcome"] == "success" and row["failures"] == []
    assert SECRET not in caplog.text
