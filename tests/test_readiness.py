"""실제 모드 준비 확인(이슈 #50) 시험. 백그라운드 점검 + 캐시 응답. DB 함수는 가짜이고 합성 데이터만 쓴다."""

import asyncio
import json
import time
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import database, readiness
from app.config import Settings, get_settings
from app.errors import SearchError
from app.main import app
from app.readiness import FATAL, OK, TRANSIENT, ProbeState
from tests.test_rag_api import TOKEN
from tests.test_retrieval import RULES3
from tests.test_search_v2 import make_result


@pytest.fixture
def mapping(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps(RULES3))
    return str(path)


def make_settings(mapping, **changes):
    values = {
        "mock_mode": False,
        "internal_service_token": TOKEN,
        "gemini_api_key": "synthetic",
        "content_base_url": "http://content.test",
        "pg_dsn": "postgresql://synthetic",
        "mapping_file": mapping,
        "search_enabled": True,
        **changes,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture
def settings(mapping):
    return make_settings(mapping)


@pytest.fixture(autouse=True)
def clean_state():
    yield
    app.dependency_overrides.clear()
    for name in ("search_probe", "mapping_rules"):
        if hasattr(app.state, name):
            delattr(app.state, name)
    get_settings.cache_clear()


class Database:
    """가짜 v2 검색 함수. 받은 입력을 기록하고 정해진 결과(또는 오류)를 돌려준다."""

    def __init__(self, monkeypatch, result=None, error=None):
        self.calls: list[tuple] = []
        self.result = result or (lambda body: make_result(body, 0, 0, 0.0))
        self.error = error
        monkeypatch.setattr("app.readiness.search_v2", self.search)

    async def search(self, settings, vector, body, deadline):
        self.calls.append((vector, body))
        if self.error:
            raise self.error
        return self.result(body)


def run_probe(settings, rules=None):
    return asyncio.run(readiness.probe(settings, rules))


# ------------------------------------------------------------------ 설정


def test_config_is_valid_only_when_the_values_the_requests_really_use_are_accepted(mapping, tmp_path):
    assert readiness.config_valid(make_settings(mapping))
    broken = {
        "DB 주소 없음": make_settings(mapping, pg_dsn=""),
        "Gemini 키 없음": make_settings(mapping, gemini_api_key=""),
        "내부 토큰 없음": make_settings(mapping, internal_service_token=""),
        "content 주소 없음": make_settings(mapping, content_base_url=""),
        "매핑 파일 없음": make_settings(mapping, mapping_file=""),
        "매핑 파일이 없는 경로": make_settings(mapping, mapping_file=str(tmp_path / "none.json")),
        "지원하지 않는 임베딩 모델": make_settings(mapping, embedding_model="other-model"),
    }
    for name, value in broken.items():
        assert readiness.config_valid(value) is False, name
    bad_profile = tmp_path / "bad.json"
    bad_profile.write_text(json.dumps({**RULES3, "embeddingProfile": {"model": "x"}}))
    assert readiness.config_valid(make_settings(mapping, mapping_file=str(bad_profile))) is False


# ------------------------------------------------------------------ 점검 호출


def test_probe_calls_the_function_once_with_the_minimum_limits_and_no_conditions(settings, monkeypatch):
    database_fake = Database(monkeypatch)
    assert run_probe(settings) == OK
    ((vector, body),) = database_fake.calls
    assert len(vector) == 1024 and vector[0] == 1.0 and not any(vector[1:])  # 고정 단위 벡터(Gemini 호출 없음)
    assert (body["relevance_limit"], body["famous_limit"]) == (1, 0)
    assert body["filters"] == {} and body["filter_groups"] == [] and body["ott_provider_ids"] == []
    assert body["excluded_content_ids"] == [] and body["policy_version"] == "rag-rerank-v2"
    assert body["preference"] == {
        "genre_ids": [],
        "release_date_ranges": [],
        "genre_enabled": False,
        "era_enabled": False,
    }


def test_probe_needs_every_capability_the_adapter_can_send(settings, monkeypatch):
    assert len(readiness.REQUIRED_CAPABILITIES) == 20  # 필터 17개 + 필수 그룹·OTT·제외 목록
    for name in sorted(readiness.REQUIRED_CAPABILITIES):

        def result(body, name=name):
            raw = make_result(body, 0, 0, 0.0)
            raw["metadata"]["capabilities"]["filters"].remove(name)
            return raw

        Database(monkeypatch, result)
        assert run_probe(settings) == FATAL, name  # 기능 누락은 일시적이지 않다


def test_probe_accepts_extra_capabilities_and_a_valid_empty_result(settings, monkeypatch):
    def result(body):
        raw = make_result(body, 0, 0, 0.0)
        raw["metadata"]["capabilities"]["filters"].append("future_filter")
        return raw

    Database(monkeypatch, result)
    assert run_probe(settings) == OK


@pytest.mark.parametrize(
    "error, kind",
    [
        # 일시적: 시간 초과, 연결 실패·DB 일시 장애(database.py가 표시한 것만)
        (SearchError(504, "AI_TIMEOUT", transient=True), TRANSIENT),
        (SearchError(503, "COMMON_SERVICE_UNAVAILABLE", transient=True), TRANSIENT),
        # 계약·설정·권한 위반은 바로 반영한다
        (SearchError(503, "POLICY_VERSION_UNAVAILABLE"), FATAL),
        (SearchError(503, "MAPPING_VERSION_MISMATCH"), FATAL),
        (SearchError(503, "EMBEDDING_PROFILE_MISMATCH"), FATAL),
        (SearchError(503, "COMMON_SERVICE_UNAVAILABLE"), FATAL),  # 권한 없음 등 일시적이라고 표시되지 않은 것
        (SearchError(504, "AI_TIMEOUT"), FATAL),  # 표시가 없으면 일시적으로 보지 않는다
        (SearchError(400, "UNKNOWN_OR_INACTIVE_OPTION"), FATAL),
    ],
)
def test_every_database_failure_is_classified_and_none_is_ready(settings, monkeypatch, error, kind):
    Database(monkeypatch, error=error)
    assert run_probe(settings) == kind


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["metadata"].update(policy_version="rag-rerank-v1"),
        lambda r: r["metadata"].update(mapping_version="other"),
        lambda r: r["metadata"].update(embedding_profile={**r["metadata"]["embedding_profile"], "dimension": 768}),
        lambda r: r.update(contract_version="rag-search-v1"),
        lambda r: r.update(status="PARTIAL"),
        lambda r: r["metadata"].pop("capabilities"),
    ],
)
def test_a_response_that_is_not_the_v2_contract_is_a_fatal_failure(settings, monkeypatch, change):
    def result(body):
        raw = make_result(body, 0, 0, 0.0)
        change(raw)
        return raw

    Database(monkeypatch, result)
    assert run_probe(settings) == FATAL


def test_an_unexpected_exception_never_escapes_is_fatal_and_leaves_no_trace(settings, monkeypatch, caplog):
    Database(monkeypatch, error=RuntimeError("postgres://user:secret@host/db 진단 원문"))
    assert run_probe(settings) == FATAL
    assert "secret" not in caplog.text and "진단 원문" not in caplog.text and "UNEXPECTED" in caplog.text


def test_invalid_config_stops_the_probe_before_any_database_call(mapping, monkeypatch):
    database_fake = Database(monkeypatch)
    assert run_probe(make_settings(mapping, embedding_model="other-model")) == FATAL
    assert database_fake.calls == []


# ------------------------------------------------------------------ DB 오류의 일시적 여부 (database.py)


@pytest.mark.parametrize(
    "exc, transient",
    [
        # DB가 재시도 가능하다고 알려 준 상태만 일시적이다
        (psycopg.errors.ConnectionFailure("lost"), True),  # 08006
        (psycopg.errors.ConnectionDoesNotExist("gone"), True),  # 08003
        (psycopg.errors.AdminShutdown("shutdown"), True),  # 57P01
        (psycopg.errors.CrashShutdown("crash"), True),  # 57P02
        (psycopg.errors.CannotConnectNow("starting"), True),  # 57P03
        (psycopg.errors.TooManyConnections("full"), True),  # 53300
        (psycopg.errors.ConnectionTimeout("connect timeout expired"), True),  # 드라이버가 보고한 연결 시간 초과
        # 원인을 확인할 수 없거나 설정·권한·계약 문제는 일시적이 아니다
        (psycopg.OperationalError("connection refused"), False),  # sqlstate 없음: 잘못된 주소·소켓 경로·DNS·TLS 등
        (psycopg.errors.ProtocolViolation("bad protocol"), False),  # 08P01
        (psycopg.errors.ConnectionException("generic"), False),  # 08000
        (psycopg.errors.SqlclientUnableToEstablishSqlconnection("cannot establish"), False),  # 08001
        (psycopg.errors.SqlserverRejectedEstablishmentOfSqlconnection("rejected"), False),  # 08004: 서버가 거절
        (psycopg.errors.InsufficientPrivilege("denied"), False),  # 권한 상실
        (psycopg.errors.InvalidPassword("bad password"), False),  # 인증 실패
        (psycopg.errors.UndefinedFunction("no function"), False),  # 함수 없음(기능 누락)
        (psycopg.errors.QueryCanceled("canceled"), False),  # 시간 초과는 _call이 따로 처리한다
    ],
)
def test_database_errors_are_transient_only_for_connection_and_availability_problems(exc, transient):
    assert database.is_transient(exc) is transient
    error = database.database_error(exc, 2)
    assert (error.status, error.code) == (503, "COMMON_SERVICE_UNAVAILABLE")  # 공개 응답은 그대로 하나다
    assert error.transient is transient


def test_only_a_timeout_or_a_db_announced_outage_is_transient_through_the_real_call_path(settings, monkeypatch):
    from datetime import UTC, datetime, timedelta

    def call():
        return asyncio.run(database.search_v2(settings, [1.0], {}, datetime.now(UTC) + timedelta(seconds=3)))

    def connecting(error):
        async def connect(*args, **kwargs):
            raise error

        monkeypatch.setattr(psycopg.AsyncConnection, "connect", connect)

    connecting(psycopg.OperationalError("connection refused"))  # 원인을 확인할 수 없는 연결 오류는 일시적이 아니다
    with pytest.raises(SearchError) as caught:
        call()
    assert (caught.value.status, caught.value.code, caught.value.transient) == (
        503,
        "COMMON_SERVICE_UNAVAILABLE",
        False,
    )

    connecting(psycopg.errors.AdminShutdown("shutdown"))
    with pytest.raises(SearchError) as caught:
        call()
    assert (caught.value.status, caught.value.transient) == (503, True)

    connecting(TimeoutError())
    with pytest.raises(SearchError) as caught:
        call()
    assert (caught.value.status, caught.value.code, caught.value.transient) == (504, "AI_TIMEOUT", True)

    connecting(psycopg.errors.ConnectionTimeout("connect timeout expired"))  # 드라이버가 낸 시간 초과도 일시적
    with pytest.raises(SearchError) as caught:
        call()
    assert (caught.value.status, caught.value.code, caught.value.transient) == (503, "COMMON_SERVICE_UNAVAILABLE", True)


# ------------------------------------------------------------------ 간격·편차


def test_retry_delay_doubles_from_five_seconds_up_to_the_cap():
    assert [readiness.retry_delay(n) for n in (1, 2, 3, 4, 5, 20)] == [5.0, 10.0, 20.0, 30.0, 30.0, 30.0]
    assert readiness.SUCCESS_INTERVAL_SECONDS == 30.0 and readiness.FAILURE_MAX_INTERVAL_SECONDS == 30.0


def test_retry_delay_never_overflows_however_long_the_outage_lasts():
    for failures in (1024, 1025, 10**6, 10**18):
        assert readiness.retry_delay(failures) == 30.0


def test_jitter_stays_within_twenty_percent(monkeypatch):
    seen = []

    def fake(low, high):
        seen.append((low, high))
        return high

    monkeypatch.setattr(readiness.random, "uniform", fake)
    assert readiness.jittered(30.0) == pytest.approx(36.0)
    monkeypatch.setattr(readiness.random, "uniform", lambda low, high: low)
    assert readiness.jittered(30.0) == pytest.approx(24.0)
    assert seen == [(0.8, 1.2)]


# ------------------------------------------------------------------ 캐시 판정


def fake_app(state=None):
    namespace = SimpleNamespace()
    if state is not None:
        namespace.search_probe = state
    return SimpleNamespace(state=namespace)


def state_at(age=0.0, transient=0, fatal=False):
    return ProbeState(last_success=time.monotonic() - age, transient_failures=transient, fatal=fatal)


def test_ready_reads_only_the_cache_and_needs_a_recent_success(settings, monkeypatch):
    database_fake = Database(monkeypatch)  # DB를 부르면 calls에 남는다
    assert readiness.ready(fake_app(), settings) is False  # 시작 직후: 아직 점검한 적 없음
    assert readiness.ready(fake_app(ProbeState()), settings) is False  # 점검했지만 성공한 적 없음
    assert readiness.ready(fake_app(state_at()), settings) is True
    assert readiness.ready(fake_app(state_at(age=readiness.MAX_AGE_SECONDS + 1)), settings) is False  # 만료
    assert readiness.ready(fake_app(state_at(age=readiness.MAX_AGE_SECONDS - 5)), settings) is True
    assert database_fake.calls == []


def test_up_to_two_transient_failures_are_tolerated_and_the_third_is_not(settings):
    assert readiness.ready(fake_app(state_at(transient=1)), settings) is True
    assert readiness.ready(fake_app(state_at(transient=2)), settings) is True
    assert readiness.ready(fake_app(state_at(transient=3)), settings) is False


def test_a_confirmed_contract_or_permission_failure_is_not_tolerated_even_with_a_recent_success(settings):
    assert readiness.ready(fake_app(state_at(fatal=True)), settings) is False


def test_switch_off_or_invalid_config_is_never_ready_even_with_a_fresh_success(mapping):
    state = state_at()
    assert readiness.ready(fake_app(state), make_settings(mapping, search_enabled=False)) is False
    assert readiness.ready(fake_app(state), make_settings(mapping, embedding_model="other-model")) is False
    assert readiness.ready(fake_app(state), make_settings(mapping, internal_service_token="")) is False  # 모든 요청 401


def test_ready_never_reads_the_mapping_file(settings, monkeypatch):
    def forbidden(_settings):
        raise AssertionError("ready()가 매핑 파일을 읽었다")

    monkeypatch.setattr(readiness, "load_rules", forbidden)
    assert readiness.ready(fake_app(state_at()), settings) is True


# ------------------------------------------------------------------ 점검 루프


class Loop:
    """monitor를 정해진 점검 결과로 돌리고, 대기 시간과 그때그때의 상태를 기록한다."""

    def __init__(self, monkeypatch, results, stop_after):
        self.results = iter(results)
        self.sleeps: list[float] = []
        self.states: list[tuple] = []
        self.holder = fake_app()
        self.stop_after = stop_after
        monkeypatch.setattr(readiness, "probe", self.probe)
        monkeypatch.setattr(readiness.asyncio, "sleep", self.sleep)
        monkeypatch.setattr(readiness.random, "uniform", lambda low, high: high)  # 편차는 항상 최대(+20%, 5초)

    async def probe(self, _settings, _rules=None):
        return next(self.results)

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        state = getattr(self.holder.state, "search_probe", None)
        if state is not None:
            self.states.append((state.transient_failures, state.fatal, state.last_success is not None))
        if len(self.sleeps) == self.stop_after:
            raise asyncio.CancelledError

    def run(self, settings):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(readiness.monitor(self.holder, settings))


def test_monitor_spreads_the_first_probe_backs_off_on_failures_and_resets_on_success(settings, monkeypatch):
    loop = Loop(monkeypatch, [OK, TRANSIENT, TRANSIENT, TRANSIENT, TRANSIENT, OK], stop_after=7)
    loop.run(settings)
    assert loop.sleeps == [
        5.0,  # 첫 점검 전 분산(0~5초, 여기서는 최대)
        36.0,  # 성공 뒤 30초 + 20%
        6.0,  # 첫 실패 5초 + 20%
        12.0,  # 10초
        24.0,  # 20초
        36.0,  # 30초 상한
        36.0,  # 성공으로 처음 주기로 돌아온다
    ]
    assert loop.states == [  # (일시적 실패 횟수, 위반 확인 여부, 성공 이력 있음)
        (0, False, True),
        (1, False, True),
        (2, False, True),
        (3, False, True),
        (4, False, True),
        (0, False, True),
    ]


def test_monitor_keeps_probing_after_thousands_of_failures_and_recovers(settings, monkeypatch):
    loop = Loop(monkeypatch, [TRANSIENT] * 1100 + [OK], stop_after=1102)
    loop.run(settings)  # 오래 지속된 장애에서도 점검 태스크가 죽지 않는다
    assert loop.sleeps[-2] == 36.0 and loop.states[-1] == (0, False, True)
    assert readiness.ready(loop.holder, settings) is True


def test_a_confirmed_failure_stays_until_the_next_success_even_if_transient_ones_follow(settings, monkeypatch):
    loop = Loop(monkeypatch, [OK, FATAL, TRANSIENT, OK], stop_after=5)
    loop.run(settings)
    assert loop.states == [
        (0, False, True),
        (0, True, True),  # 위반 확인
        (1, True, True),  # 일시적 실패가 이어져도 위반은 풀리지 않는다
        (0, False, True),  # 성공해야 풀린다
    ]


def test_the_first_failure_without_any_success_is_not_ready(settings, monkeypatch):
    loop = Loop(monkeypatch, [TRANSIENT], stop_after=2)
    loop.run(settings)
    assert readiness.ready(loop.holder, settings) is False  # 성공한 적이 없으면 일시적 실패도 준비가 아니다


def test_monitor_retries_reading_the_mapping_until_it_works(settings, mapping, monkeypatch):
    original = open(mapping).read()
    with open(mapping, "w") as handle:
        handle.write("{broken")
    probes: list[dict] = []

    class Reading(Loop):
        async def probe(self, _settings, rules=None):
            probes.append(rules)
            return OK

        async def sleep(self, seconds):
            if len(self.sleeps) == 1:  # 첫 점검 직후 파일이 고쳐진다
                with open(mapping, "w") as handle:
                    handle.write(original)
            await super().sleep(seconds)

    loop = Reading(monkeypatch, [], stop_after=3)
    loop.run(settings)
    assert len(probes) == 1  # 못 읽은 동안은 DB를 부르지 않는다
    assert loop.sleeps[1] == 6.0  # 읽기 실패는 일시적이 아니라서 실패 간격으로 다시 시도한다
    assert readiness.ready(loop.holder, settings) is True


def test_monitor_pins_one_mapping_snapshot_for_the_probe_and_the_search(settings, mapping, monkeypatch):
    seen: list[dict] = []

    class Pinned(Loop):
        async def probe(self, _settings, rules=None):
            seen.append(rules)
            return OK

        async def sleep(self, seconds):
            if len(self.sleeps) == 1:  # 첫 점검 뒤 파일이 바뀐다
                with open(mapping, "w") as handle:
                    json.dump({**RULES3, "mappingVersion": "changed"}, handle)
            await super().sleep(seconds)

    loop = Pinned(monkeypatch, [], stop_after=4)
    loop.run(settings)
    assert len(seen) >= 2
    assert all(rules["mappingVersion"] == RULES3["mappingVersion"] for rules in seen)  # 교체는 재시작으로만
    assert loop.holder.state.mapping_rules is seen[0]


def test_the_search_uses_the_pinned_snapshot_and_falls_back_to_the_file(settings, mapping):
    from app.search_v2 import SearchV2Source

    pinned = {**RULES3, "mappingVersion": "pinned"}
    assert SearchV2Source(fake_app(), settings).rules()["mappingVersion"] == RULES3["mappingVersion"]  # 파일
    holder = fake_app()
    holder.state.mapping_rules = pinned
    assert SearchV2Source(holder, settings).rules() is pinned


# ------------------------------------------------------------------ /readyz


def override(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_readyz_in_mock_mode_is_unchanged():
    response = override(Settings(_env_file=None, mock_mode=True)).get("/readyz")
    assert response.status_code == 200 and response.json() == {"status": "ok", "mode": "mock"}


def test_readyz_in_real_mode_follows_the_switch_the_config_and_the_cache(mapping, monkeypatch):
    database_fake = Database(monkeypatch)
    off = override(make_settings(mapping, search_enabled=False)).get("/readyz")
    assert off.status_code == 503 and off.json() == {"status": "not_ready", "mode": "real"}  # 지금과 같다
    client = override(make_settings(mapping))
    assert client.get("/readyz").status_code == 503  # 아직 점검 전
    app.state.search_probe = state_at()
    assert client.get("/readyz").json() == {"status": "ok", "mode": "real"}
    app.state.search_probe = state_at(transient=2)
    assert client.get("/readyz").status_code == 200  # 일시적 실패 2회까지는 유지
    app.state.search_probe = state_at(transient=3)
    assert client.get("/readyz").status_code == 503
    app.state.search_probe = state_at(fatal=True)
    assert client.get("/readyz").status_code == 503
    app.state.search_probe = state_at(age=1000)
    assert client.get("/readyz").status_code == 503
    assert database_fake.calls == []  # /readyz는 DB를 부르지 않는다


# ------------------------------------------------------------------ 시작·종료


def started(monkeypatch, settings, probes):
    async def fake_probe(_settings, _rules=None):
        probes.append(1)
        return OK

    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr(readiness, "probe", fake_probe)
    monkeypatch.setattr(readiness.random, "uniform", lambda low, high: low if low == 0 else high)  # 첫 분산 없음
    real_sleep = asyncio.sleep

    async def short_sleep(seconds):
        await real_sleep(0 if seconds < 1 else 3600)  # 첫 분산 대기는 건너뛰고 주기 사이에는 잠든다

    monkeypatch.setattr(readiness.asyncio, "sleep", short_sleep)


def test_lifespan_starts_one_probe_task_when_real_and_enabled_and_stops_it(settings, monkeypatch):
    probes: list[int] = []
    started(monkeypatch, settings, probes)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        for _ in range(100):
            if hasattr(app.state, "search_probe") and app.state.search_probe.last_success is not None:
                break
            time.sleep(0.02)
        assert app.state.search_probe.fatal is False and client.get("/readyz").status_code == 200
    assert len(probes) == 1  # 프로세스당 점검은 한 번에 하나(주기 사이에는 잠든다)


def test_restarting_the_same_app_object_starts_without_the_previous_success_or_mapping(settings, monkeypatch):
    probes: list[int] = []
    started(monkeypatch, settings, probes)
    app.state.search_probe = state_at()  # 이전 실행의 성공 기록
    app.state.mapping_rules = {"mappingVersion": "previous"}

    async def never_finishes(_settings, _rules=None):
        await asyncio.sleep(3600)

    monkeypatch.setattr(readiness, "probe", never_finishes)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        assert not hasattr(app.state, "search_probe")  # 이전 성공 기록이 없다
        assert (
            getattr(app.state, "mapping_rules", {}).get("mappingVersion") != "previous"
        )  # 새로 읽은 매핑이거나 아직 없음
        assert client.get("/readyz").status_code == 503  # 첫 점검이 끝나기 전에는 준비되지 않았다


@pytest.mark.parametrize("changes", [{"search_enabled": False}, {"mock_mode": True}])
def test_lifespan_starts_no_task_when_the_switch_is_off_or_in_mock_mode(mapping, monkeypatch, changes):
    probes: list[int] = []
    started(monkeypatch, make_settings(mapping, **changes), probes)
    with TestClient(app):
        time.sleep(0.1)
    assert probes == [] and not hasattr(app.state, "search_probe")
