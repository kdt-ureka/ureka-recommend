from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app


def test_health():
    assert TestClient(app).get("/healthz").json() == {"status": "ok"}


def test_real_not_ready_without_dependencies():
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, mock_mode=False)
    try:
        assert TestClient(app).get("/readyz").status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_old_sse_endpoint_removed():
    assert TestClient(app).post("/internal/recommend", json={"question": "old"}).status_code == 404


def test_settings_no_parent_env(tmp_path, monkeypatch):
    parent = tmp_path / "workspace"
    repo = parent / "ureka-recommend"
    repo.mkdir(parents=True)
    (parent / ".env").write_text("MOCK_MODE=false\n")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("MOCK_MODE", raising=False)
    assert Settings(_env_file=None).mock_mode is True
