import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env", extra="ignore", populate_by_name=True
    )
    mock_mode: bool = True
    internal_service_token: SecretStr = Field(default=SecretStr(""), validation_alias="INTERNAL_SERVICE_TOKEN")
    # 지표 주소(`GET /internal/v1/metrics`) 전용 토큰(이슈 #116). 수집기가 `Authorization: Bearer`로 보낸다.
    # 추천 요청의 내부 토큰과 따로 둔다. 비어 있으면 지표 주소는 항상 401이다
    recommend_metrics_token: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    pg_dsn: SecretStr = SecretStr("")
    mapping_file: str = ""
    embedding_model: str = "gemini-embedding-001"
    # 해석·생성에 쓰는 Gemini 모델(기술선정문서). 키는 임베딩과 같은 GEMINI_API_KEY
    generation_model: str = "gemini-3.1-flash-lite"
    # 화면 선택지 이름을 받을 content 주소(API-CONTENT-001). 실제 모드에서 필요
    content_base_url: str = ""
    vector_schema: str = "catalog"
    max_attempts: int = Field(default=3, ge=1, le=4)
    retry_base_delay: float = Field(default=0.25, ge=0, le=1.0)
    candidate_limit: int = Field(default=20, ge=3, le=100)
    # 보충(D54) 호출을 시작하기 전에 남아 있어야 하는 시간(초). 남은 시간이 이 값 이하이면 보충하지 않고 부족 결과로
    # 끝낸다. 정본은 초 수를 정하지 않는다(02 4절 "recommend 설정 기준"). 기본 3초: 로컬 표본 측정(이슈 #103, 같은 사례
    # 한 건)에서 보충 3편 1.87초·6편 2.6~2.8초였고 4편은 재지 않았다. 서버 실측 뒤 다시 본다. 0은 시작 기준 없이
    # 보충 마감(recommend 마감 0.5초 전)까지 시도하는 예외 설정이다.
    backfill_min_remaining_seconds: float = Field(default=3.0, ge=0, lt=15)
    # 미지원 조건 안내(CONDITION_NOTICE) 응답 생성. 꺼 두고 병합한다(공통 스키마 5.1절 적용 순서):
    # 모든 recommend 인스턴스가 previousConditionNoticeCode를 받고 chat의 전송과 복원 시험을 확인한 뒤 켠다.
    condition_notice_enabled: bool = False
    # 상한 초과 안내(CONDITION_LIMIT_EXCEEDED)를 previousChangeNotApplied가 없는 요청에서 새로 만들지(이슈 #56).
    # 꺼져 있으면 그런 요청의 상한 초과는 지금처럼 검색 전 502다(5.1절 롤백 1단계). previousChangeNotApplied가 있는
    # 요청(이미 안내를 받은 대화)은 이 스위치와 상관없이 항상 처리한다(롤백 2단계). 적용 순서: 모든 recommend가
    # 새 필드를 받고 chat 전송·복원 시험을 확인한 뒤 켠다.
    condition_limit_notice_enabled: bool = False
    # 실제 모드의 추천·장르 추천 검색(content v2 검색 → 선택 → 이유)을 켠다(이슈 #50). 꺼 두고 병합한다.
    # 꺼져 있으면 기존처럼 503이다. 미지원 조건 검사는 이 스위치와 상관없이 항상 검색보다 앞에 둔다(켜져 있어도
    # 미지원 조건이 남은 요청은 검색하지 않는다). 환경 설정이라 바꾸면 재시작해야 반영된다.
    search_enabled: bool = False
    # 기준 작품("○○ 같은")과 제목 제외("○○은 빼고")를 검색 함수에 넘긴다(이슈 #80, 공통 스키마 5.1절). 꺼 두고 병합한다.
    # 꺼져 있거나, 그 환경의 검색 함수가 두 입력을 지원하지 않거나, 제목을 그대로 보낼 수 없으면(기준 제목 4개 이상,
    # 200자 초과) 지금처럼 미지원 조건 안내로 끝낸다. 켜는 순서: chat과 recommend가 두 안내 코드를 받도록 먼저
    # 배포 → 환경마다 DB 반영과 확인 → 이 스위치. 되돌릴 때는 이 스위치를 먼저 끈다.
    reference_title_search_enabled: bool = False
    # 후속 요청(이전 해석이 추천·조건 변경인 CHAT 요청)의 해석을 "바뀐 것만 표시" 프롬프트(interp-change-v1)로
    # 한다(이슈 #53, app/followup.py). 꺼 두고 병합한다. 꺼져 있으면 후속 요청도 지금 해석(interp-v3.2.1)이 맡는다.
    # 직전 변경이 적용되지 않은 요청(previousChangeNotApplied)도 켜면 이 프롬프트가 맡는다(이슈 #88, 5.1절의 다시 정한
    # 판정). 꺼져 있으면 그 요청은 5.1절 "구현 전 동작"대로다. 첫 요청은 이 스위치와 상관없이 지금 해석이다.
    # 켜면 후속 요청의 해석 입력 토큰이 늘어난다(평가에서 약 2.7배). 되돌릴 때는 이 스위치만 끈다.
    followup_marks_enabled: bool = False
    # 부를 검색 함수(이슈 #96, v3 정의서 7절). v2는 rag.search_contents_v2와 정책 rag-rerank-v2, v3은
    # rag.search_contents_v3과 아래 정책이다. 실제 추천과 준비 점검이 같은 함수를 쓴다. 기본은 v2라 병합해도 동작이
    # 같다. 켜는 순서: 그 환경 DB에 v3 함수·정책·기준 비율과 실행 권한 → 이 값을 v3로 바꿔 재시작 → 준비 점검 통과
    # 확인 → chat의 클릭 요약 전송. 되돌릴 때는 chat 전송을 먼저 끄고 이 값을 v2로 바꾼다(v2는 클릭 요약을 받기만 한다).
    # 준비 점검이 실패해도 v2로 자동 전환하지 않는다
    search_function: Literal["v2", "v3"] = "v2"
    # v3 검색에 보낼 정책 이름(v3 정의서 1·4.4절). 정책 이름은 고정하지 않는다(#154 시험에서 바꿔 쓴다). 여기서는 계약의
    # 형식(공백만은 안 됨, 100자 이하, V28과 같음)만 보고 값은 바꾸지 않는다(DB가 이름을 그대로 대조한다). 양끝 공백은
    # 거절한다: 응답의 정책 이름(Nonblank)이 양끝 공백을 지워 기본 정책과 같은 이름으로 기록될 수 있다(F-96-001). 정책이
    # 있는지·활성인지·v3 식인지는 준비 점검이 확인한다. 기본 정책이 아니면 점수 합 검사만 건너뛴다(L-253)
    # v2를 고른 환경은 이 값을 쓰지 않으므로 검사하지 않는다(v3에서 v2로 되돌릴 때 이 값 때문에 시작이 막히지 않게)
    search_policy_v3: str = "rag-rerank-v3"
    # 질문에서 뺀 나라·원어를 해석의 제외 칸(countriesNone·languagesNone)에 담는다(이슈 #90, 공통 스키마 3절).
    # 켜면 첫 요청은 interp-v3.4, 후속 요청은 FOLLOWUP_MARKS_ENABLED가 켜져 있을 때 interp-change-v1.2를 쓴다.
    # 그 스위치가 꺼져 있으면 후속 요청은 interp-v3.2.1 그대로다(안전장치). FOLLOWUP_MARKS_ENABLED가 켜진 환경에서
    # 켠다. 꺼져 있으면 모델
    # 입력·응답 형식이 지금과 같고, 이전 해석에 있던 제외 칸은 코드가 이어받기만 한다. 켜는 순서: chat이 두 칸을
    # 받고 저장·복원하도록 배포 → 이 스위치(계약의 배포 순서 ②). 두 칸이 대화에 저장되기 시작한 뒤에는 두 칸을 받는
    # 버전 아래로 내리지 않는다. 검색 함수 v2는 이 필터를 받지 않아 검색에는 넘기지 않는다(안내 없음, 알려진 한계)
    exclusion_filters_enabled: bool = False
    # 채팅 줄거리 찾기(공통 스키마 5.2절, L-290·L-291·L-293). 꺼 두고 병합한다. 꺼져 있으면 intent=title_search는
    # 지금처럼 OUT_OF_SCOPE + TITLE_SEARCH_UNAVAILABLE이고, 이전 해석으로 온 찾기 해석은 일반 해석으로 이어 처리한다.
    # 제목만 말한 요청을 가르는 규칙은 interp-v3.5·interp-change-v1.5에만 있어 EXCLUSION_FILTERS_ENABLED와
    # FOLLOWUP_MARKS_ENABLED가 켜진 환경에서만 켤 수 있다(아니면 시작하지 않는다). 켜는 순서: chat 수신기 배포 →
    # recommend 배포(꺼짐) → 모든 chat이 새 수신기이고 시청 목록을 watchedContentIds로 따로 보내는지 확인 → 이 스위치.
    # 되돌릴 때는 이 스위치를 먼저 끈다.
    plot_search_enabled: bool = False
    # 섞은 질의 벡터에서 기준 작품 쪽의 비중(검색 함수 v2 정의서 3.5절). 함수에는 기본값이 없어 항상 보낸다.
    reference_weight: float = Field(default=0.5, ge=0, le=1)
    # Gemini 호출 기록(단계·프롬프트 버전·모델·토큰·지연·시도·오류 코드)을 Langfuse에 보낸다(이슈 #61).
    # 꺼 두고 병합한다.
    # 꺼져 있으면 langfuse를 가져오지도 않고 외부로 아무것도 보내지 않는다. 키가 비어 있으면 켜도 보내지 않는다.
    # langfuse는 개발용 의존성이라 서버 이미지에는 없다(로컬·평가 전용).
    langfuse_enabled: bool = False
    # 사용자 질문과 해석 호출의 모델 출력 원문도 함께 보낸다. 기본은 꺼짐(숫자·버전만). 로컬·평가에서 프롬프트를
    # 볼 때만 켠다. 출력 원문에는 모델이 뽑은 조건이 들어 있고 모델이 입력을 되풀이하면 그것도 실리므로, 실제
    # 사용자 문장이 있는 환경에서는 켜지 않는다. 프롬프트 본문은 추적 코드가 직접 싣지 않는다(모델이 되풀이하면
    # 출력에 실릴 수 있다). langfuse_enabled가 꺼져 있으면 이 값은 쓰이지 않는다.
    langfuse_capture_text: bool = False
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # Langfuse 화면에서 환경을 나눠 보는 이름(예: local, dev, prod). 비우면 Langfuse 기본값
    langfuse_environment: str = Field(default="", pattern=r"^[a-z0-9_-]{0,40}$")
    # 모의 추천 작품 ID(지어낸 값). 3편 응답을 만들 수 있게 3개를 둔다.
    mock_content_ids: list[str] = [
        "00000000-0000-7000-8000-000000000020",
        "00000000-0000-7000-8000-000000000021",
        "00000000-0000-7000-8000-000000000022",
    ]

    legacy_internal_token: SecretStr = Field(
        default=SecretStr(""), validation_alias="INTERNAL_TOKEN", exclude=True, repr=False
    )

    @model_validator(mode="after")
    def v3_policy_name(self) -> "Settings":
        if self.search_function != "v3":
            return self
        value = self.search_policy_v3
        if not value.strip() or len(value) > 100:
            raise ValueError("SEARCH_POLICY_V3 must be 1-100 characters and not blank")
        if value != value.strip():
            raise ValueError("SEARCH_POLICY_V3 must not start or end with whitespace")
        return self

    @model_validator(mode="after")
    def plot_search_prompts(self) -> "Settings":
        if self.plot_search_enabled and not (self.exclusion_filters_enabled and self.followup_marks_enabled):
            raise ValueError("PLOT_SEARCH_ENABLED needs EXCLUSION_FILTERS_ENABLED and FOLLOWUP_MARKS_ENABLED")
        return self

    @model_validator(mode="after")
    def use_legacy_internal_token(self) -> "Settings":
        if "internal_service_token" not in self.model_fields_set and "legacy_internal_token" in self.model_fields_set:
            self.internal_service_token = self.legacy_internal_token
            logging.getLogger(__name__).warning("INTERNAL_TOKEN is deprecated; use INTERNAL_SERVICE_TOKEN instead")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
