from datetime import datetime

from pydantic import ValidationError

from app import mock
from app.config import Settings
from app.embedding import remaining
from app.errors import SearchError
from app.schemas import RagRequest, RagResponse


async def run(settings: Settings, request: RagRequest, deadline: datetime) -> dict:
    remaining(deadline)
    if not settings.mock_mode:
        # 해석·생성·검색(확장 검색 함수)이 준비되기 전에는 실제 모드를 열지 않는다(docs#48 6절, 05 인계).
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    response = mock.respond(settings, request)
    try:
        RagResponse.model_validate(response)
    except (ValidationError, ValueError):
        # 모의 설정(예: MOCK_CONTENT_IDS)이 계약을 어기면 잘못된 응답 대신 503으로 알린다.
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None
    # 응답을 만들고 검증하는 동안 마감이 지났으면 늦은 성공 대신 504로 끝낸다.
    remaining(deadline)
    return response
