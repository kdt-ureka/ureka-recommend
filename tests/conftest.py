"""시험 공통 준비."""

import pytest


@pytest.fixture(autouse=True)
def followup_marks_off_by_default(monkeypatch):
    """모든 시험은 변경 표시 스위치가 꺼진 상태(서비스 기본값)에서 시작한다. 실행 환경에 값이 있어도 따르지 않는다."""
    monkeypatch.delenv("FOLLOWUP_MARKS_ENABLED", raising=False)
    # 검색 함수 선택도 기본값(v2)에서 시작한다(이슈 #96)
    monkeypatch.delenv("SEARCH_FUNCTION", raising=False)
    monkeypatch.delenv("SEARCH_POLICY_V3", raising=False)
    monkeypatch.delenv("EXCLUSION_FILTERS_ENABLED", raising=False)  # 제외 칸 스위치도 기본값(꺼짐)에서 시작한다


@pytest.fixture
def followup_marks(monkeypatch, followup_marks_off_by_default):
    """후속 요청을 변경 표시 경로(app/followup.py)로 해석하게 스위치를 켠다(기본은 꺼짐).

    시험이 만드는 Settings는 환경 변수를 읽는다. 지금 해석의 출력 형식으로 가짜 모델 응답을 주는 시험은
    스위치를 켜지 않고 지금 경로를 검증한다.
    """
    monkeypatch.setenv("FOLLOWUP_MARKS_ENABLED", "true")
