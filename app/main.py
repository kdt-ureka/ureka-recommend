from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .config import Settings, get_settings
from .internal_v2 import router as internal_v2_router
from .pipeline import recommend_stream
from .schemas import RecommendRequest

SettingsDep = Annotated[Settings, Depends(get_settings)]

app = FastAPI(title="Ureka Recommend", version="0.1.0")
app.include_router(internal_v2_router)

_settings = get_settings()
if _settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


@app.get("/healthz")
def healthz() -> dict:
    """프로세스가 살아 있는지만 본다."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz(settings: SettingsDep) -> JSONResponse:
    """mock만 준비 완료로 표시한다. 실제 추천 파이프라인은 후속 구현이다."""
    if settings.mock_mode:
        return JSONResponse({"status": "ok", "mode": "mock"})

    return JSONResponse(
        {
            "status": "not_ready",
            "mode": "real",
            "reason": "recommendation_pipeline_not_implemented",
        },
        status_code=503,
    )


@app.post("/internal/recommend")
def recommend(req: RecommendRequest, settings: SettingsDep) -> StreamingResponse:
    return StreamingResponse(
        recommend_stream(req, settings),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
