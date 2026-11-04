import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app

client = TestClient(app)


def events(body: str) -> list[dict]:
    return [json.loads(line[len("data: ") :]) for line in body.split("\n") if line.startswith("data: ")]


def test_healthz():
    assert client.get("/healthz").json() == {"status": "ok"}


def test_readyz_mock():
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["mode"] == "mock"


def test_readyz_real_without_config_is_503():
    app.dependency_overrides[get_settings] = lambda: Settings(mock_mode=False, gemini_api_key="", pg_dsn="")
    try:
        r = client.get("/readyz")
        assert r.status_code == 503
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("scenario", ["ok-3", "ok-2", "ok-1", "zero", "out-of-scope", "not-movie"])
def test_recommend_mock_order(scenario):
    r = client.post("/internal/recommend", json={"question": "비 오는 날 볼 영화", "scenario": scenario})
    assert r.status_code == 200
    evs = events(r.text)
    types = [e["type"] for e in evs]
    assert types[0] == "accepted" and types[-2:] == ["result", "done"]
    assert set(types[1:-2]) == {"delta"}
    result = evs[-2]["data"]
    assert {"intent", "picks", "notice", "suggestedGenres", "fixedMessage"} <= result.keys()


def test_recommend_mock_error():
    r = client.post("/internal/recommend", json={"question": "아무거나", "scenario": "error"})
    assert [e["type"] for e in events(r.text)] == ["accepted", "error"]


def test_recommend_rejects_empty_question():
    assert client.post("/internal/recommend", json={"question": ""}).status_code == 422


def test_readyz_real_with_config_is_still_503():
    # 설정값이 있어도 미구현 파이프라인은 ready로 표시하지 않는다.
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        mock_mode=False,
        gemini_api_key="test-placeholder-not-a-real-key",
        pg_dsn="postgresql://unused:unused@127.0.0.1:1/unused",
    )
    try:
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json()["reason"] == "recommendation_pipeline_not_implemented"
    finally:
        app.dependency_overrides.clear()


def test_recommend_real_reports_not_implemented():
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, mock_mode=False)
    try:
        response = client.post("/internal/recommend", json={"question": "볼 영화"})
        assert response.headers["content-type"].startswith("text/event-stream")
        parsed = events(response.text)
        assert [event["type"] for event in parsed] == ["accepted", "error"]
        assert parsed[-1]["code"] == "NOT_IMPLEMENTED"
    finally:
        app.dependency_overrides.clear()


def test_settings_does_not_load_parent_env(tmp_path, monkeypatch):
    parent = tmp_path / "workspace"
    parent.mkdir()
    repo = parent / "ureka-recommend"
    repo.mkdir()
    (parent / ".env").write_text("MOCK_MODE=false\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("MOCK_MODE", raising=False)
    settings = Settings()
    assert settings.mock_mode is True
