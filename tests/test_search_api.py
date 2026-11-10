from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import app


def body(**changes):
    return {
        "contractVersion": "recommend-search-v2",
        "requestId": "contract-trace",
        "deadlineAt": (datetime.now(UTC) + timedelta(seconds=15)).isoformat(),
        "query": "rainy movie",
        "preferences": {},
        "conditions": {},
        "excludedContentIds": [],
        "targetCount": 3,
        **changes,
    }


def test_search_json_contract(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    with TestClient(app) as client:
        response = client.post(
            "/internal/v1/recommendations",
            json=body(),
            headers={"X-Internal-Token": "synthetic-test", "X-Request-Id": "contract-trace"},
        )
    assert response.status_code == 200, "SEARCH-JSON-CONTRACT"
    data = response.json()
    assert data["contractVersion"] == "recommend-search-v2"
    assert data["metadata"]["resultCount"] == len(data["candidates"])
    assert "replyText" not in data and "responseType" not in data
    assert response.headers["X-Request-Id"] == "contract-trace"
    get_settings.cache_clear()


def test_search_requires_internal_token(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    response = TestClient(app).post("/internal/v1/recommendations", json=body())
    assert response.status_code == 401
    get_settings.cache_clear()


@pytest.mark.parametrize(
    "changes",
    [
        {"contractVersion": "old"},
        {"query": "  "},
        {"targetCount": True},
        {"targetCount": 4},
        {"conversationMessages": []},
        {"excludedContentIds": ["bad"]},
        {"conditions": {"unknown": True}},
    ],
)
def test_bad_input_rejected(monkeypatch, changes):
    from app.config import get_settings

    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    r = TestClient(app).post(
        "/internal/v1/recommendations", json=body(**changes), headers={"X-Internal-Token": "synthetic-test"}
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "COMMON_INVALID_INPUT"
    get_settings.cache_clear()


def test_expired_deadline(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    r = TestClient(app).post(
        "/internal/v1/recommendations",
        json=body(deadlineAt="2020-01-01T00:00:00+09:00"),
        headers={"X-Internal-Token": "synthetic-test"},
    )
    assert r.status_code == 504
    get_settings.cache_clear()


def test_zero_and_excluded_results(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "synthetic-test")
    get_settings.cache_clear()
    r = TestClient(app).post(
        "/internal/v1/recommendations",
        json=body(excludedContentIds=["00000000-0000-7000-8000-000000000020"]),
        headers={"X-Internal-Token": "synthetic-test"},
    )
    assert r.status_code == 200
    assert r.json()["candidates"] == []
    assert r.json()["metadata"]["resultCount"] == 0
    assert r.json()["metadata"]["mock"] is True
    get_settings.cache_clear()


def test_openapi_and_trace_contract():
    document = TestClient(app).get("/openapi.json").json()
    responses = document["paths"]["/internal/v1/recommendations"]["post"]["responses"]
    assert "422" not in responses and "400" in responses
    assert "$ref" in responses["401"]["content"]["application/json"]["schema"]
