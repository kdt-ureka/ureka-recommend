"""API 명세서 v2 internal 탭(INT-REC-001, INT-REC-002)과 채팅 서비스 계약 확인."""

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app

TOKEN = "test-internal-token"
A = "00000000-0000-7000-8000-000000000301"
B = "00000000-0000-7000-8000-000000000302"


def with_settings(**kwargs):
    app.dependency_overrides[get_settings] = lambda: Settings(
        mock_mode=True, internal_service_token=TOKEN, mock_content_ids=[A, B], **kwargs
    )


def teardown_function():
    app.dependency_overrides.clear()


def recommend_body(excluded=None):
    return {
        "requestId": "req-1",
        "personaType": "custom",
        "personaInstructions": "잔잔한 영화를 우선한다",
        "preferences": {"genreIds": ["g1"], "ottProviderIds": [], "eraIds": []},
        "text": "비 오는 날 볼 영화",
        "conditions": {},
        "conversationMessages": [{"role": "user", "text": "비 오는 날 볼 영화"}],
        "excludedContentIds": excluded or [],
        "targetCount": 3,
    }


def test_internal_v1_requires_token():
    with_settings()
    client = TestClient(app)
    assert client.post("/internal/v1/recommendations", json=recommend_body()).status_code == 401
    r = client.post("/internal/v1/recommendations", json=recommend_body(), headers={"X-Internal-Token": "wrong"})
    assert r.status_code == 401


def test_internal_v1_rejects_all_when_token_unset():
    app.dependency_overrides[get_settings] = lambda: Settings(mock_mode=True, internal_service_token="")
    client = TestClient(app)
    r = client.post("/internal/v1/recommendations", json=recommend_body(), headers={"X-Internal-Token": ""})
    assert r.status_code == 401


def test_recommendations_shape_and_excluded_ids():
    with_settings()
    client = TestClient(app)
    r = client.post("/internal/v1/recommendations", json=recommend_body([A]), headers={"X-Internal-Token": TOKEN})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"responseType", "replyText", "recommendations", "promptVersion", "modelVersion"}
    assert body["replyText"].strip()
    assert [p["contentId"] for p in body["recommendations"]] == [B]
    assert all(p["reason"] for p in body["recommendations"])


def test_recommendations_system_persona_has_null_preferences():
    with_settings()
    client = TestClient(app)
    body = recommend_body()
    body["personaType"] = "system"
    body["preferences"] = None
    r = client.post("/internal/v1/recommendations", json=body, headers={"X-Internal-Token": TOKEN})
    assert r.status_code == 200


def test_persona_profiles_shape():
    with_settings()
    client = TestClient(app)
    r = client.post(
        "/internal/v1/persona-profiles",
        json={"requestId": "req-2", "preferences": {"genreIds": ["g1", "g2"], "ottProviderIds": ["o1"], "eraIds": []}},
        headers={"X-Internal-Token": TOKEN},
    )
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"name", "description", "personaInstructions"}
    assert 0 < len(body["name"].strip()) <= 20 and "\n" not in body["name"]
    assert body["description"].strip() and body["personaInstructions"].strip()


def test_real_mode_is_not_implemented():
    with_settings(gemini_api_key="k", pg_dsn="postgresql://x")
    app.dependency_overrides[get_settings] = lambda: Settings(
        mock_mode=False, internal_service_token=TOKEN, gemini_api_key="k", pg_dsn="postgresql://x"
    )
    client = TestClient(app)
    r = client.post("/internal/v1/recommendations", json=recommend_body(), headers={"X-Internal-Token": TOKEN})
    assert r.status_code == 503
