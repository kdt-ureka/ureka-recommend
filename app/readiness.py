"""실제 모드 준비 확인 (이슈 #50). 백그라운드 점검 + 캐시 응답.

`/readyz`가 요청마다 DB를 부르지 않는다. 앱이 시작될 때(실제 모드, 검색 스위치 켜짐) 점검 태스크 하나를 띄워 주기적으로
v2 검색 함수를 최소 한도로 호출해 보고, `/readyz`는 그 결과만 즉시 읽는다. 그래서 Kubernetes의 readiness 시간 상한
(차트가 지정하지 않으면 1초)과 DB 점검 시간이 분리되고, Pod마다 DB 부하가 일정하다(프로세스당 한 번에 하나).

점검은 고정 단위 벡터와 v2 함수의 최소 한도(관련도 1, 유명작 0)로 부른다. Gemini 호출이 없어 비용이 없다. 한도가 작아도
함수는 검색 가능한 작품 전체의 벡터 거리 계산과 상위 100편 선택, 매체별 인지도 분모 집계를 하므로 비용이 실제 검색과
거의 같다(content V19, 곽민준 님 확인). 그래서 서버 규모에서 시간을 재서 주기와 상한을 정한다(CN, 아래 값은 임시).

통과 기준: 응답이 v2 계약(버전·정책·프로필·매핑 버전, 형식)에 맞고, `capabilities.filters`가 어댑터가 보낼 수 있는
조건 이름을 모두 포함한다. 함수가 있기만 하면 통과시키지 않는다.

실패는 두 종류로 나눈다. 일시적 실패(시간 초과, DB가 재시도 가능하다고 알린 연결 끊김·종료 중·접속 불가·접속 수 초과)는
마지막 성공이 최근이면 연속 횟수까지 봐주고, 계약·설정·권한 위반(기능 누락, 정책·매핑·프로필 불일치, 응답 형식, 실행
권한 상실, 원인을 확인할 수 없는 연결 오류, 알 수 없는 오류)은 바로 준비되지 않은 것으로 본다. 한 번 위반을 확인하면
일시적 실패가 이어져도 다음 성공까지 위반 상태가 유지된다.
"""

import asyncio
import logging
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI

from app.candidates import SearchSpec
from app.config import Settings
from app.database import search_v2, search_v3
from app.db_observation import readiness_observation
from app.errors import SearchError
from app.mapping import load_rules
from app.search_v2 import FILTER_FIELDS, build_search_spec, contract_for, parse_result, validate_body

logger = logging.getLogger(__name__)

# 아래 시간·횟수는 서버 규모에서 같은 입력으로 측정하기 전의 임시 값이다(CN과 확정).
PROBE_TIMEOUT_SECONDS = 3.0  # DB 호출 자체의 시간 상한. /readyz 응답 시간과 무관하다
SUCCESS_INTERVAL_SECONDS = 30.0
FAILURE_INITIAL_INTERVAL_SECONDS = 5.0  # 실패하면 이 간격에서 시작해 연속 실패마다 2배로 늘린다
FAILURE_MAX_INTERVAL_SECONDS = 30.0  # 상한. 낮을수록 DB가 복구된 뒤 준비 상태로 돌아오는 시간이 짧다
JITTER_RATIO = 0.2  # 모든 대기 시간에 ±20% 편차를 줘서 Pod들의 점검 시점이 퍼지게 한다
FIRST_PROBE_SPREAD_SECONDS = 5.0  # 첫 점검은 0~5초 안에서 분산해 시작한다(동시에 모든 Pod가 부르지 않게)
TRANSIENT_FAILURES_ALLOWED = 2  # 일시적 실패가 연속 3회가 되면 준비되지 않은 것으로 본다
MAX_AGE_SECONDS = 90.0  # 마지막 성공이 이보다 오래되면 준비되지 않은 것으로 본다
OK, TRANSIENT, FATAL = "ok", "transient", "fatal"  # 점검 결과의 종류(내부 전용, 응답 코드는 공개 503 하나)
EMBEDDING_MODEL = "gemini-embedding-001"  # embedding.embed가 지원하는 유일한 모델
# 어댑터가 보낼 수 있는 조건: 필터 17개 + 필수 그룹·OTT·제외 목록
REQUIRED_CAPABILITIES = frozenset(FILTER_FIELDS.values()) | {
    "filter_groups",
    "ott_provider_ids",
    "excluded_content_ids",
}


def local_valid(settings: Settings) -> bool:
    """파일·DB를 읽지 않는 설정 확인. 실제 추천 요청이 쓰는 값이 갖춰졌는지, 실제 코드가 받아들이는 값인지 본다."""
    return bool(
        settings.pg_dsn.get_secret_value()
        and settings.gemini_api_key.get_secret_value()
        and settings.internal_service_token.get_secret_value()  # 비면 모든 추천 요청이 401이다
        and settings.content_base_url
        and settings.mapping_file
        and settings.embedding_model == EMBEDDING_MODEL  # 다른 값이면 모든 추천의 임베딩이 503이다
    )


def config_valid(settings: Settings, rules: dict | None = None) -> bool:
    """local_valid + 매핑 파일(또는 이미 읽은 스냅샷)이 형식·버전·임베딩 프로필에 맞는지."""
    if not local_valid(settings):
        return False
    if rules is not None:
        return True
    try:
        load_rules(settings)
    except SearchError:
        return False
    return True


# 마지막으로 성공한 점검에서 함수가 알려 준 지원 조건 이름(capabilities.filters). 점검 루프는 프로세스당 하나라
# 여기 한 곳에 둔다. monitor가 점검 직전에 비우고, 성공한 점검이 채우면 그 앱의 ProbeState.capabilities로 옮긴다.
SEEN_CAPABILITIES: set[str] = set()


async def probe(settings: Settings, rules: dict | None = None) -> str:
    """설정이 고른 검색 함수(v2·v3)를 최소 한도로 한 번 호출해 지원 여부를 확인한다. OK·TRANSIENT·FATAL 중 하나.

    실제 추천과 같은 함수·버전·정책·응답 검사를 쓴다(이슈 #96). 함수 없음·권한 없음·정책 불일치(꺼진 정책,
    다른 식의 정책, 빈 기준 비율 표의 POLICY_VERSION_UNAVAILABLE)는 FATAL이다. 다른 함수로 자동 전환하지 않는다.

    rules는 실제 검색이 쓰는 매핑 스냅샷이다(monitor가 넘긴다). 없으면 파일을 읽는다. 실패 사유는 코드만 기록한다.
    성공하면 함수가 알려 준 지원 조건 이름을 SEEN_CAPABILITIES에 채운다."""
    try:
        if not config_valid(settings, rules):
            logger.warning("Search readiness probe skipped: CONFIG_INVALID")
            return FATAL
        contract = contract_for(settings)
        body = build_search_spec(
            SearchSpec(query="probe", filters={}, conditions={}, excluded_ids=[]),
            rules if rules is not None else load_rules(settings),
            contract,
        )
        body["relevance_limit"], body["famous_limit"] = 1, 0
        validate_body(body, contract)
        deadline = datetime.now(UTC) + timedelta(seconds=PROBE_TIMEOUT_SECONDS)
        function = search_v2 if contract.version == 2 else search_v3
        with readiness_observation():
            raw = await function(settings, [1.0] + [0.0] * 1023, body, deadline)
        parse_result(raw, body)  # 버전·정책·프로필·매핑 버전과 결과 형식. 필터 없는 정상 0건도 유효하다
        if not REQUIRED_CAPABILITIES <= set(raw["metadata"]["capabilities"]["filters"]):
            logger.warning("Search readiness probe failed: CAPABILITIES_MISSING")
            return FATAL
        SEEN_CAPABILITIES.clear()
        SEEN_CAPABILITIES.update(raw["metadata"]["capabilities"]["filters"])
        return OK
    except SearchError as exc:
        kind = TRANSIENT if exc.transient else FATAL
        logger.warning("Search readiness probe failed: %s (%s)", exc.code, kind)
        return kind
    except Exception:
        # 점검 때문에 앱이 멈추지 않는다. 원문·진단은 남기지 않고, 알 수 없는 오류는 일시적으로 보지 않는다
        logger.warning("Search readiness probe failed: UNEXPECTED")
        return FATAL


@dataclass
class ProbeState:
    """마지막 성공 시각과, 그 뒤의 일시적 실패 연속 횟수, 계약·설정·권한 위반을 확인했는지.

    capabilities는 마지막으로 성공한 점검에서 함수가 알려 준 지원 조건 이름이다. 점검 결과와 한 객체에 두어
    같은 수명·실패 판정을 받는다(search_capabilities)."""

    last_success: float | None = None
    transient_failures: int = 0
    fatal: bool = False
    capabilities: frozenset[str] = frozenset()


def retry_delay(consecutive_failures: int) -> float:
    """연속 실패 횟수(1부터)에 따른 다음 점검까지의 기본 간격(편차 적용 전): 5, 10, 20, 30, 30…초."""
    # 상한(30초)에 닿은 뒤에는 거듭제곱을 키우지 않는다. 오래 지속된 장애에서도 오버플로가 나지 않는다.
    exponent = min(max(consecutive_failures - 1, 0), 10)
    return min(FAILURE_INITIAL_INTERVAL_SECONDS * 2**exponent, FAILURE_MAX_INTERVAL_SECONDS)


def jittered(seconds: float) -> float:
    return seconds * random.uniform(1 - JITTER_RATIO, 1 + JITTER_RATIO)


async def monitor(app: FastAPI, settings: Settings) -> None:
    """프로세스당 하나만 도는 점검 루프. 결과를 app.state.search_probe(ProbeState)에 남긴다.

    매핑은 한 번 읽어 app.state.mapping_rules에 고정한다. 점검과 실제 검색(SearchV2Source)이 같은 스냅샷을 쓰고,
    매핑 교체는 프로세스 재시작으로만 한다. 읽기에 실패하면 성공할 때까지 다음 주기에 다시 읽는다.
    첫 점검은 0~5초 안에서 분산하고, 이후 대기에는 모두 편차를 주며, 실패가 이어지면 간격을 늘린다."""
    state = ProbeState()
    failures = 0
    await asyncio.sleep(random.uniform(0, FIRST_PROBE_SPREAD_SECONDS))
    while True:
        if getattr(app.state, "mapping_rules", None) is None:
            try:
                app.state.mapping_rules = load_rules(settings)
            except SearchError:
                pass
        rules = getattr(app.state, "mapping_rules", None)
        SEEN_CAPABILITIES.clear()  # 이번 점검이 채운 값만 옮긴다(이전 점검의 값이 남아 있지 않게)
        result = FATAL if rules is None else await probe(settings, rules)
        if result == OK:
            state.last_success, state.transient_failures, state.fatal, failures = time.monotonic(), 0, False, 0
            # 이 환경의 검색 함수가 지원하는 조건 이름. 기준 작품·제목 제외를 넘길 수 있는지 요청마다 여기서 본다
            # (retrieval.title_search_supported → search_capabilities). 실패한 점검은 값을 바꾸지 않지만,
            # 점검 상태가 유효하지 않으면(위반·만료·연속 실패) 읽는 쪽이 쓰지 않는다.
            state.capabilities = frozenset(SEEN_CAPABILITIES)
        else:
            failures += 1
            if result == TRANSIENT:
                state.transient_failures += 1
            else:
                state.fatal = True  # 다음 성공까지 유지된다(일시적 실패가 이어져도 풀리지 않는다)
        app.state.search_probe = state
        await asyncio.sleep(jittered(SUCCESS_INTERVAL_SECONDS if result == OK else retry_delay(failures)))


def ready(app: FastAPI, settings: Settings) -> bool:
    """/readyz의 실제 모드 판정. DB를 부르지 않고 캐시만 읽는다.

    검색 스위치가 꺼져 있거나 설정이 맞지 않으면 준비되지 않았다. 아직 성공한 적이 없거나, 마지막 성공이 90초를
    넘었거나, 계약·설정·권한 위반을 확인했거나, 일시적 실패가 연속 3회가 되면 준비되지 않았다. 그 밖(마지막 성공이
    최근이고 일시적 실패가 2회 이하)에는 준비된 것으로 본다.
    """
    if not settings.search_enabled or not local_valid(settings):  # 파일·DB를 읽지 않는다
        return False
    return probe_valid(app)


def probe_valid(app: FastAPI) -> bool:
    """점검 결과가 지금 믿을 수 있는가: 성공한 적이 있고, 위반이 없고, 연속 일시 실패가 허용 안이고, 최근이다."""
    state = getattr(app.state, "search_probe", None)
    return bool(
        isinstance(state, ProbeState)
        and state.last_success is not None
        and not state.fatal
        and state.transient_failures <= TRANSIENT_FAILURES_ALLOWED
        and time.monotonic() - state.last_success <= MAX_AGE_SECONDS
    )


def search_capabilities(app: FastAPI) -> frozenset[str]:
    """이 환경의 검색 함수가 지원한다고 확인된 조건 이름. 점검 결과가 유효할 때만 돌려준다.

    /readyz가 준비되지 않았다고 답하는 상태(위반 확인, 마지막 성공이 오래됨, 일시 실패가 이어짐, 재시작 뒤 첫 성공 전)
    에서는 빈 집합이다. 지원 여부를 확인하지 못한 환경에 새 입력을 보내지 않기 위해서다(공통 스키마 5.1절).
    """
    if not probe_valid(app):
        return frozenset()
    return app.state.search_probe.capabilities
