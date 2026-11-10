"""Real PostgreSQL transport test with a synthetic vector domain/function, not pgvector search."""

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from app.config import Settings
from app.database import ready, search
from app.errors import SearchError
from app.mapping import PROFILE


@pytest.fixture
def database_settings():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Explicit test database required")
    assert conninfo_to_dict(url)["dbname"] == "ureka_recommend_test"
    with psycopg.connect(url) as conn:
        conn.execute("DROP SCHEMA IF EXISTS rag CASCADE; DROP SCHEMA IF EXISTS catalog CASCADE")
        conn.execute("CREATE SCHEMA catalog; CREATE SCHEMA rag; CREATE DOMAIN catalog.vector AS text")
        conn.execute("""
            CREATE FUNCTION rag.search_contents_v1(v catalog.vector, spec jsonb) RETURNS jsonb
            LANGUAGE plpgsql AS $$ BEGIN
              IF spec ? '_testError' THEN
                RAISE EXCEPTION 'private SQL diagnostic postgres://secret'
                  USING ERRCODE = spec->'_testError'->>'state',
                    DETAIL = spec->'_testError'->>'detail';
              END IF;
              IF spec ? '_testDelay' THEN PERFORM pg_sleep(1); END IF;
              RETURN jsonb_build_object('contract_version','rag-search-v1','status','OK','items','[]'::jsonb,
                'metadata',jsonb_build_object('mapping_version',spec->'mapping_version',
                  'policy_version',spec->'policy_version','embedding_profile',spec->'embedding_profile','result_count',0));
            END $$
        """)
    return Settings(_env_file=None, mock_mode=False, pg_dsn=url)


def test_real_postgres_function_transport(database_settings):
    spec = {"mapping_version": "synthetic", "policy_version": "synthetic", "embedding_profile": PROFILE}
    assert asyncio.run(ready(database_settings)) is True
    value = asyncio.run(search(database_settings, [1.0] + [0.0] * 1023, spec, datetime.now(UTC) + timedelta(seconds=2)))
    assert value["metadata"]["mapping_version"] == "synthetic"
    assert value["items"] == []


def test_postgres_timeout_is_not_zero_results(database_settings):
    with pytest.raises(SearchError) as error:
        asyncio.run(
            search(
                database_settings,
                [1.0] + [0.0] * 1023,
                {"_testDelay": True},
                datetime.now(UTC) + timedelta(milliseconds=100),
            )
        )
    assert error.value.code == "AI_TIMEOUT"


@pytest.mark.parametrize("code", ["INVALID_SEARCH_INPUT", "UNKNOWN_OR_INACTIVE_OPTION", "NO_ACTIVE_SELECTED_PROVIDER"])
def test_postgres_input_domain_is400(database_settings, code):
    spec = {"_testError": {"state": "22023", "detail": json.dumps({"domain_code": code})}}
    with pytest.raises(SearchError) as error:
        asyncio.run(search(database_settings, [1.0], spec, datetime.now(UTC) + timedelta(seconds=2)))
    assert (error.value.status, error.value.code) == (400, code)


@pytest.mark.parametrize(
    "code",
    [
        "MAPPING_VERSION_MISMATCH",
        "POLICY_VERSION_UNAVAILABLE",
        "EMBEDDING_PROFILE_MISMATCH",
        "CONTENT_MAPPING_INCONSISTENT",
    ],
)
def test_postgres_configuration_domain_is503(database_settings, code):
    spec = {"_testError": {"state": "22023", "detail": json.dumps({"domain_code": code})}}
    with pytest.raises(SearchError) as error:
        asyncio.run(search(database_settings, [1.0], spec, datetime.now(UTC) + timedelta(seconds=2)))
    assert (error.value.status, error.value.code) == (503, code)


@pytest.mark.parametrize(
    "detail",
    [
        "private SQL diagnostic postgres://secret",
        "null",
        "[]",
        '"INVALID_SEARCH_INPUT"',
        "{}",
        '{"domain_code": []}',
        '{"domain_code": "UNRECOGNIZED"}',
    ],
)
def test_bad_detail_stays_unavailable(database_settings, detail, caplog):
    spec = {"_testError": {"state": "22023", "detail": detail}}
    with pytest.raises(SearchError) as error:
        asyncio.run(search(database_settings, [1.0], spec, datetime.now(UTC) + timedelta(seconds=2)))
    assert (error.value.status, error.value.code) == (503, "COMMON_SERVICE_UNAVAILABLE")
    assert "postgres://secret" not in str(error.value) + caplog.text


@pytest.mark.parametrize(
    "state,status,code",
    [
        ("57014", 504, "AI_TIMEOUT"),
        ("08006", 503, "COMMON_SERVICE_UNAVAILABLE"),
        ("42501", 503, "COMMON_SERVICE_UNAVAILABLE"),
        ("XX000", 503, "COMMON_SERVICE_UNAVAILABLE"),
    ],
)
def test_other_sqlstates_ignore_input_detail(database_settings, state, status, code, caplog):
    spec = {"_testError": {"state": state, "detail": '{"domain_code":"INVALID_SEARCH_INPUT"}'}}
    with pytest.raises(SearchError) as error:
        asyncio.run(search(database_settings, [1.0], spec, datetime.now(UTC) + timedelta(seconds=2)))
    assert (error.value.status, error.value.code) == (status, code)
    if state == "42501":
        assert "SEARCH_PERMISSION_DENIED" in caplog.text
    assert "private SQL diagnostic" not in caplog.text


def test_db_input_error_http_envelope(database_settings, monkeypatch, caplog):
    from fastapi.testclient import TestClient

    import app.main as main
    from app.config import get_settings
    from tests.test_search_api import body

    async def query(app, settings, request, deadline):
        return await search(
            database_settings,
            [1.0],
            {
                "_testError": {
                    "state": "22023",
                    "detail": json.dumps(
                        {
                            "domain_code": "INVALID_SEARCH_INPUT",
                            "private": "postgres://secret",
                        }
                    ),
                },
            },
            deadline,
        )

    monkeypatch.setattr(main, "run", query)
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    try:
        response = TestClient(main.app).post(
            "/internal/v1/recommendations",
            json=body(),
            headers={
                "X-Internal-Token": "synthetic-test",
                "X-Request-Id": "contract-trace",
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_SEARCH_INPUT"
        assert response.json()["meta"]["requestId"] == "contract-trace"
        assert "postgres://secret" not in response.text + caplog.text
    finally:
        get_settings.cache_clear()
