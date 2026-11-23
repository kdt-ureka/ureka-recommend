"""실제 모드 준비 확인(이슈 #50) 시험. 백그라운드 점검 + 캐시 응답. DB 함수는 가짜이고 합성 데이터만 쓴다."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import readiness
from app.config import Settings, get_settings
from app.errors import SearchError
from app.main import app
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
    if hasattr(app.state, "search_probe"):
        del app.state.search_probe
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


# ------------------------------------------------------------------ 설정


def test_config_is_valid_only_when_the_values_the_requests_really_use_are_accepted(mapping, tmp_path):
    assert readiness.config_valid(make_settings(mapping))
    broken = {
        "DB 주소 없음": make_settings(mapping, pg_dsn=""),
        "Gemini 키 없음": make_settings(mapping, gemini_api_key=""),
        "content 주소 없음": make_settings(mapping, content_base_url=""),
        "매핑 파일 없음": make_settings(mapping, mapping_file=""),
        "매핑 파일이 없는 경로": make_settings(mapping, mapping_file=str(tmp_path / "none.json")),
        "내부 토큰 없음": make_settings(mapping, internal_service_token=""),
        "지원하지 않는 임베딩 모델": make_settings(mapping, embedding_model="other-model"),
    }
    for name, value in broken.items():
        assert readiness.config_valid(value) is False, name
    bad_profile = tmp_path / "bad.json"
    bad_profile.write_text(json.dumps({**RULES3, "embeddingProfile": {"model": "x"}}))
    assert readiness.config_valid(make_settings(mapping, mapping_file=str(bad_profile))) is False


# ------------------------------------------------------------------ 점검 호출


def test_probe_calls_the_function_once_with_the_minimum_limits_and_no_conditions(settings, monkeypatch):
    database = Database(monkeypatch)
    assert asyncio.run(readiness.probe(settings)) is True
    ((vector, body),) = database.calls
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
        assert asyncio.run(readiness.probe(settings)) is False, name


def test_probe_accepts_extra_capabilities_and_a_valid_empty_result(settings, monkeypatch):
    def result(body):
        raw = make_result(body, 0, 0, 0.0)
        raw["metadata"]["capabilities"]["filters"].append("future_filter")
        return raw

    Database(monkeypatch, result)
    assert asyncio.run(readiness.probe(settings)) is True


@pytest.mark.parametrize(
    "error",
    [
        SearchError(503, "POLICY_VERSION_UNAVAILABLE"),
        SearchError(503, "MAPPING_VERSION_MISMATCH"),
        SearchError(503, "EMBEDDING_PROFILE_MISMATCH"),
        SearchError(503, "COMMON_SERVICE_UNAVAILABLE"),  # 권한 없음·연결 실패
        SearchError(504, "AI_TIMEOUT"),
        SearchError(400, "UNKNOWN_OR_INACTIVE_OPTION"),
    ],
)
def test_every_database_failure_means_not_ready(settings, monkeypatch, error):
    Database(monkeypatch, error=error)
    assert asyncio.run(readiness.probe(settings)) is False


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
def test_a_response_that_is_not_the_v2_contract_means_not_ready(settings, monkeypatch, change):
    def result(body):
        raw = make_result(body, 0, 0, 0.0)
        change(raw)
        return raw

    Database(monkeypatch, result)
    assert asyncio.run(readiness.probe(settings)) is False


def test_an_unexpected_exception_never_escapes_and_leaves_no_trace(settings, monkeypatch, caplog):
    Database(monkeypatch, error=RuntimeError("postgres://user:secret@host/db 진단 원문"))
    assert asyncio.run(readiness.probe(settings)) is False
    assert "secret" not in caplog.text and "진단 원문" not in caplog.text and "UNEXPECTED" in caplog.text


def test_invalid_config_stops_the_probe_before_any_database_call(mapping, monkeypatch):
    database = Database(monkeypatch)
    assert asyncio.run(readiness.probe(make_settings(mapping, embedding_model="other-model"))) is False
    assert database.calls == []


# ------------------------------------------------------------------ 캐시 판정


def fake_app(state=None):
    namespace = SimpleNamespace()
    if state is not None:
        namespace.search_probe = state
    return SimpleNamespace(state=namespace)


def test_ready_reads_only_the_cache(settings, monkeypatch):
    database = Database(monkeypatch)  # DB를 부르면 calls에 남는다
    now = time.monotonic()
    assert readiness.ready(fake_app(), settings) is False  # 시작 직후: 아직 점검한 적 없음
    assert readiness.ready(fake_app((True, now)), settings) is True
    assert readiness.ready(fake_app((True, now - readiness.MAX_AGE_SECONDS - 1)), settings) is False  # 만료
    assert readiness.ready(fake_app((True, now - readiness.MAX_AGE_SECONDS + 5)), settings) is True
    assert database.calls == []


def test_the_latest_failure_wins_over_a_recent_success(settings):
    assert readiness.ready(fake_app((False, time.monotonic())), settings) is False


def test_switch_off_or_invalid_config_is_never_ready_even_with_a_fresh_success(mapping):
    state = (True, time.monotonic())
    assert readiness.ready(fake_app(state), make_settings(mapping, search_enabled=False)) is False
    assert readiness.ready(fake_app(state), make_settings(mapping, embedding_model="other-model")) is False
    assert readiness.ready(fake_app(state), make_settings(mapping, internal_service_token="")) is False  # 모든 요청 401


def test_monitor_stores_each_result_and_retries_failures_sooner(settings, monkeypatch):
    results = iter([True, False, False])
    sleeps: list[float] = []

    async def fake_probe(_settings, _rules=None):
        return next(results)

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(readiness, "probe", fake_probe)
    monkeypatch.setattr(readiness.asyncio, "sleep", fake_sleep)
    holder = fake_app()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(readiness.monitor(holder, settings))
    assert sleeps == [
        readiness.SUCCESS_INTERVAL_SECONDS,
        readiness.FAILURE_INTERVAL_SECONDS,
        readiness.FAILURE_INTERVAL_SECONDS,
    ]
    assert holder.state.search_probe[0] is False  # 마지막 결과(실패)가 남는다


def test_ready_never_reads_the_mapping_file(settings, tmp_path, monkeypatch):
    def forbidden(_settings):
        raise AssertionError("ready()가 매핑 파일을 읽었다")

    monkeypatch.setattr(readiness, "load_rules", forbidden)
    assert readiness.ready(fake_app((True, time.monotonic())), settings) is True


def test_monitor_pins_one_mapping_snapshot_for_the_probe_and_the_search(settings, mapping, monkeypatch):
    seen: list[dict] = []

    async def fake_probe(_settings, rules=None):
        seen.append(rules)
        return True

    async def fake_sleep(_seconds):
        if len(seen) == 1:  # 첫 점검 뒤 파일이 바뀐다
            with open(mapping, "w") as handle:
                json.dump({**RULES3, "mappingVersion": "changed"}, handle)
        if len(seen) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(readiness, "probe", fake_probe)
    monkeypatch.setattr(readiness.asyncio, "sleep", fake_sleep)
    holder = fake_app()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(readiness.monitor(holder, settings))
    assert seen[0]["mappingVersion"] == seen[1]["mappingVersion"] == RULES3["mappingVersion"]  # 교체는 재시작으로만
    assert holder.state.mapping_rules is seen[0]


def test_the_search_uses_the_pinned_snapshot_and_falls_back_to_the_file(settings, mapping):
    from app.search_v2 import SearchV2Source

    pinned = {**RULES3, "mappingVersion": "pinned"}
    assert SearchV2Source(fake_app(), settings).rules()["mappingVersion"] == RULES3["mappingVersion"]  # 파일
    holder = fake_app()
    holder.state.mapping_rules = pinned
    assert SearchV2Source(holder, settings).rules() is pinned


def test_monitor_retries_reading_the_mapping_until_it_works(settings, mapping, monkeypatch):
    sleeps: list[float] = []
    probes: list[dict] = []
    original = open(mapping).read()
    with open(mapping, "w") as handle:
        handle.write("{broken")

    async def fake_probe(_settings, rules=None):
        probes.append(rules)
        return True

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            with open(mapping, "w") as handle:
                handle.write(original)
        if len(sleeps) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(readiness, "probe", fake_probe)
    monkeypatch.setattr(readiness.asyncio, "sleep", fake_sleep)
    holder = fake_app()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(readiness.monitor(holder, settings))
    assert sleeps[0] == readiness.FAILURE_INTERVAL_SECONDS and len(probes) == 1  # 못 읽은 동안은 DB를 부르지 않는다
    assert holder.state.search_probe[0] is True


# ------------------------------------------------------------------ /readyz


def override(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_readyz_in_mock_mode_is_unchanged():
    response = override(Settings(_env_file=None, mock_mode=True)).get("/readyz")
    assert response.status_code == 200 and response.json() == {"status": "ok", "mode": "mock"}


def test_readyz_in_real_mode_follows_the_switch_the_config_and_the_cache(mapping, monkeypatch):
    database = Database(monkeypatch)
    off = override(make_settings(mapping, search_enabled=False)).get("/readyz")
    assert off.status_code == 503 and off.json() == {"status": "not_ready", "mode": "real"}  # 지금과 같다
    client = override(make_settings(mapping))
    assert client.get("/readyz").status_code == 503  # 아직 점검 전
    app.state.search_probe = (True, time.monotonic())
    assert client.get("/readyz").json() == {"status": "ok", "mode": "real"}
    app.state.search_probe = (False, time.monotonic())
    assert client.get("/readyz").status_code == 503
    app.state.search_probe = (True, time.monotonic() - 1000)
    assert client.get("/readyz").status_code == 503
    assert database.calls == []  # /readyz는 DB를 부르지 않는다


# ------------------------------------------------------------------ 시작·종료


def started(monkeypatch, settings, probes):
    async def fake_probe(_settings, _rules=None):
        probes.append(1)
        return True

    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr(readiness, "probe", fake_probe)


def test_lifespan_starts_one_probe_task_when_real_and_enabled_and_stops_it(settings, monkeypatch):
    probes: list[int] = []
    started(monkeypatch, settings, probes)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        for _ in range(100):
            if hasattr(app.state, "search_probe"):
                break
            time.sleep(0.02)
        assert app.state.search_probe[0] is True and client.get("/readyz").status_code == 200
    assert len(probes) == 1  # 프로세스당 점검은 한 번에 하나(주기 사이에는 잠든다)


@pytest.mark.parametrize("changes", [{"search_enabled": False}, {"mock_mode": True}])
def test_lifespan_starts_no_task_when_the_switch_is_off_or_in_mock_mode(mapping, monkeypatch, changes):
    probes: list[int] = []
    started(monkeypatch, make_settings(mapping, **changes), probes)
    with TestClient(app):
        time.sleep(0.1)
    assert probes == [] and not hasattr(app.state, "search_probe")
