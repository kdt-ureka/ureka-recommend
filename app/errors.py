class SearchError(Exception):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


MESSAGES = {
    "AUTH_UNAUTHORIZED": "로그인이 필요합니다",
    "COMMON_INVALID_INPUT": "입력값을 확인해 주세요",
    "COMMON_NOT_FOUND": "찾을 수 없습니다",
    "COMMON_METHOD_NOT_ALLOWED": "지원하지 않는 요청입니다.",
    "COMMON_SERVICE_UNAVAILABLE": "일시적으로 사용할 수 없습니다",
    "AI_TIMEOUT": "AI 응답이 지연되고 있습니다",
    "AI_UNAVAILABLE": "AI 서비스를 일시적으로 사용할 수 없습니다",
    "AI_UPSTREAM_ERROR": "AI 응답을 처리하지 못했습니다",
    "INTERNAL_ERROR": "일시적인 오류가 발생했습니다",
}
