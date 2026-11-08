"""Real PostgreSQL transport test with a synthetic vector domain/function, not pgvector search."""

import asyncio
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
