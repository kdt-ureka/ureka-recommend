class SearchError(Exception):
    def __init__(self, status: int, code: str, *, transient: bool = False) -> None:
        self.status = status
        self.code = code
        # 일시적인 실패(시간 초과·연결 실패)인지. 응답 코드는 그대로이고, 준비 점검(readiness)만 구분해서 쓴다.
        self.transient = transient
        # 외부 AI 호출이 실패한 뒤에도 시도 횟수 같은 실행 기록을 남긴다(metadata.execution, docs#48 3절)
        self.metrics: dict | None = None
        super().__init__(code)


class LimitExceeded(SearchError):
    """해석의 목록(각 100개)이나 해석 전체 크기(32,768바이트) 상한을 넘었다(공통 스키마 5.1절).

    기본 처리는 지금과 같은 502이며 값을 자르지 않는다. 유효한 이전 추천·수정 해석이 있는 요청에서는 해석 단계가
    이 오류를 받아 `CONDITION_LIMIT_EXCEEDED` 안내로 바꿀 수 있다.
    """

    def __init__(self) -> None:
        super().__init__(502, "AI_UPSTREAM_ERROR")


MESSAGES = {
    "AUTH_UNAUTHORIZED": "로그인이 필요합니다",
    "COMMON_INVALID_INPUT": "입력값을 확인해 주세요",
    "INVALID_SEARCH_INPUT": "검색 입력값을 확인해 주세요",
    "UNKNOWN_OR_INACTIVE_OPTION": "검색 조건을 다시 선택해 주세요",
    "NO_ACTIVE_SELECTED_PROVIDER": "이용 가능한 OTT를 다시 선택해 주세요",
    "MAPPING_VERSION_MISMATCH": "검색 설정을 확인할 수 없습니다",
    "POLICY_VERSION_UNAVAILABLE": "검색 정책을 사용할 수 없습니다",
    "EMBEDDING_PROFILE_MISMATCH": "검색 모델 설정을 확인할 수 없습니다",
    "CONTENT_MAPPING_INCONSISTENT": "검색 데이터 구성을 확인할 수 없습니다",
    "COMMON_NOT_FOUND": "찾을 수 없습니다",
    "COMMON_METHOD_NOT_ALLOWED": "지원하지 않는 요청입니다.",
    "COMMON_SERVICE_UNAVAILABLE": "일시적으로 사용할 수 없습니다",
    "AI_TIMEOUT": "AI 응답이 지연되고 있습니다",
    "AI_UNAVAILABLE": "AI 서비스를 일시적으로 사용할 수 없습니다",
    "AI_UPSTREAM_ERROR": "AI 응답을 처리하지 못했습니다",
    "INTERNAL_ERROR": "일시적인 오류가 발생했습니다",
}
