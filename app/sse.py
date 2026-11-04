"""SSE 이벤트. 순서: accepted → delta(페르소나 한 줄, 글자 단위) → result(1번) → done / 실패 시 error.

한 이벤트 = `data: {"type": ..., ...}\\n\\n` 한 줄 (frontend StreamEvent 와 같은 모양).
"""

import json
from typing import Any

from .schemas import RecommendResult


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def accepted() -> str:
    return _event({"type": "accepted"})


def delta(text: str) -> str:
    return _event({"type": "delta", "text": text})


def result(data: RecommendResult) -> str:
    return _event({"type": "result", "data": data.model_dump(by_alias=True)})


def done() -> str:
    return _event({"type": "done"})


def error(code: str, message: str) -> str:
    return _event({"type": "error", "code": code, "message": message})
