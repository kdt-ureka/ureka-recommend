import asyncio
import math
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.config import Settings
from app.embedding import embed, validate_vector
from app.errors import SearchError
from app.mapping import PROFILE, build_spec
from app.pipeline import project
from app.schemas import SearchRequest
from tests.test_search_api import body


@pytest.mark.parametrize("values", [[], [0] * 1024, [math.nan] * 1024, [math.inf] * 1024, [True] * 1024])
def test_invalid_vector(values):
    with pytest.raises(SearchError):
        validate_vector(values)


def test_vector_is_normalized():
    v = validate_vector([1] * 1024)
    assert len(v) == 1024
    assert math.isclose(sum(x * x for x in v), 1)


@pytest.mark.parametrize("attempts", [3, 4])
def test_embedding_attempt_bound(attempts):
    app = FastAPI()
    calls = []
    app.state.embedding_transport = httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(503))
    settings = Settings(_env_file=None, gemini_api_key="synthetic", max_attempts=attempts)
    with pytest.raises(SearchError):
        asyncio.run(embed(app, settings, "test", datetime.now(UTC) + timedelta(seconds=15), "trace"))
    assert len(calls) == attempts


def test_embedding_success_stops_and_auth_failure_not_retried():
    for status in (200, 401):
        app = FastAPI()
        calls = []
        app.state.embedding_transport = httpx.MockTransport(
            lambda r, calls=calls, status=status: (
                calls.append(r) or httpx.Response(status, json={"embedding": {"values": [1] + [0] * 1023}})
            )
        )
        settings = Settings(_env_file=None, gemini_api_key="synthetic")
        if status == 200:
            vector, attempts = asyncio.run(
                embed(app, settings, "test", datetime.now(UTC) + timedelta(seconds=15), "trace")
            )
            assert attempts == 1 and len(vector) == 1024
        else:
            with pytest.raises(SearchError):
                asyncio.run(embed(app, settings, "test", datetime.now(UTC) + timedelta(seconds=15), "trace"))
        assert len(calls) == 1


def test_embedding_does_not_forward_internal_request_id():
    app = FastAPI()
    calls = []
    app.state.embedding_transport = httpx.MockTransport(
        lambda r: calls.append(r) or httpx.Response(200, json={"embedding": {"values": [1] + [0] * 1023}})
    )
    settings = Settings(_env_file=None, gemini_api_key="synthetic")
    asyncio.run(embed(app, settings, "test", datetime.now(UTC) + timedelta(seconds=15), "trace"))
    assert len(calls) == 1
    assert "X-Request-Id" not in calls[0].headers
    assert calls[0].headers["x-goog-api-key"] == "synthetic"


def test_expired_embedding_never_calls_provider():
    app = FastAPI()
    calls = []
    app.state.embedding_transport = httpx.MockTransport(lambda r: calls.append(r))
    with pytest.raises(SearchError):
        asyncio.run(
            embed(
                app,
                Settings(_env_file=None, gemini_api_key="synthetic"),
                "test",
                datetime.now(UTC) - timedelta(seconds=1),
                "trace",
            )
        )
    assert not calls


def test_mapping_groups_and_missing_condition_are_not_silently_dropped():
    genre, group = str(uuid4()), str(uuid4())
    rules = {
        "mappingVersion": "fixture",
        "policyVersion": "fixture",
        "embeddingProfile": PROFILE,
        "activeOttProviderIds": [],
        "eras": {},
        "genres": {
            genre: {
                "groupOptionId": group,
                "selectedOptionId": genre,
                "mediaTypes": ["movie"],
                "mustGenreIds": [],
                "anyGenreIds": [35],
            }
        },
    }
    req = SearchRequest.model_validate(body(preferences={"genreIds": [genre]}))
    spec = build_spec(req, rules, 20)
    assert spec["filter_groups"][0]["any_genre_ids"] == [35]
    assert spec["mapping_version"] == "fixture"
    req = SearchRequest.model_validate(body(preferences={"genreIds": [genre]}, conditions={"maxRuntimeMinutes": 30}))
    with pytest.raises(SearchError):
        build_spec(req, rules, 20)


def test_db_versions_rank_duplicates_and_zero():
    spec = {
        "mapping_version": "fixture",
        "policy_version": "fixture",
        "embedding_profile": PROFILE,
        "candidate_limit": 20,
        "excluded_content_ids": [],
    }
    result = {"contract_version": "rag-search-v1", "status": "OK", "items": [], "metadata": {**spec, "result_count": 0}}
    assert project(result, spec, 3)["candidates"] == []
    result["metadata"]["policy_version"] = "wrong"
    with pytest.raises(SearchError):
        project(result, spec, 3)
    result["metadata"]["policy_version"] = "fixture"
    identity = str(uuid4())
    result["items"] = [{"content_id": identity, "media_type": "movie", "final_score": 1}] * 2
    result["metadata"]["result_count"] = 2
    with pytest.raises(SearchError):
        project(result, spec, 3)


def test_embedding_cancels_at_deadline():
    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await asyncio.sleep(1)
            raise AssertionError("Deadline did not cancel")

    app = FastAPI()
    app.state.embedding_transport = Slow()
    with pytest.raises(SearchError) as error:
        asyncio.run(
            embed(
                app,
                Settings(_env_file=None, gemini_api_key="synthetic"),
                "test",
                datetime.now(UTC) + timedelta(milliseconds=20),
                "trace",
            )
        )
    assert error.value.code == "AI_TIMEOUT"
