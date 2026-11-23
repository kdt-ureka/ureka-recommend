"""실제 모드 준비 확인 (이슈 #50). 백그라운드 점검 + 캐시 응답.

`/readyz`가 요청마다 DB를 부르지 않는다. 앱이 시작될 때(실제 모드, 검색 스위치 켜짐) 점검 태스크 하나를 띄워 주기적으로
v2 검색 함수를 최소 한도로 호출해 보고, `/readyz`는 그 결과만 즉시 읽는다. 그래서 Kubernetes의 readiness 시간 상한
(차트가 지정하지 않으면 1초)과 DB 점검 시간이 분리되고, Pod마다 DB 부하가 일정하다(프로세스당 한 번에 하나).

점검은 고정 단위 벡터와 v2 함수의 최소 한도(관련도 1, 유명작 0)로 부른다. Gemini 호출이 없어 비용이 없다. 한도가 작아도
함수는 의미 검색 상위 100편 계산과 매체별 인지도 분모 집계를 하므로 실제 DB에서 시간을 재서 주기를 정한다.
통과 기준: 응답이 v2 계약(버전·정책·프로필·매핑 버전, 형식)에 맞고, `capabilities.filters`가 어댑터가 보낼 수 있는
조건 이름을 모두 포함한다. 함수가 있기만 하면 통과시키지 않는다.
"""

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI

from app.candidates import SearchSpec
from app.config import Settings
from app.database import search_v2
from app.errors import SearchError
from app.mapping import load_rules
from app.search_v2 import FILTER_FIELDS, build_search_spec, parse_result, validate_body

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_SECONDS = 3.0  # DB 호출 자체의 시간 상한. /readyz 응답 시간과 무관하다
SUCCESS_INTERVAL_SECONDS = 30.0
FAILURE_INTERVAL_SECONDS = 5.0  # 실패하면 더 자주 다시 점검한다
MAX_AGE_SECONDS = 90.0  # 마지막 점검이 이보다 오래되면 준비되지 않은 것으로 본다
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


async def probe(settings: Settings, rules: dict | None = None) -> bool:
    """v2 검색 함수를 최소 한도로 한 번 호출해 지원 여부를 확인한다. 실패 사유는 코드만 기록한다.

    rules는 실제 검색이 쓰는 매핑 스냅샷이다(monitor가 넘긴다). 없으면 파일을 읽는다."""
    try:
        if not config_valid(settings, rules):
            logger.warning("Search readiness probe skipped: CONFIG_INVALID")
            return False
        body = build_search_spec(
            SearchSpec(query="probe", filters={}, conditions={}, excluded_ids=[]),
            rules if rules is not None else load_rules(settings),
        )
        body["relevance_limit"], body["famous_limit"] = 1, 0
        validate_body(body)
        deadline = datetime.now(UTC) + timedelta(seconds=PROBE_TIMEOUT_SECONDS)
        raw = await search_v2(settings, [1.0] + [0.0] * 1023, body, deadline)
        parse_result(raw, body)  # 버전·정책·프로필·매핑 버전과 결과 형식. 필터 없는 정상 0건도 유효하다
        if not REQUIRED_CAPABILITIES <= set(raw["metadata"]["capabilities"]["filters"]):
            logger.warning("Search readiness probe failed: CAPABILITIES_MISSING")
            return False
        return True
    except SearchError as exc:
        logger.warning("Search readiness probe failed: %s", exc.code)
        return False
    except Exception:  # 점검 때문에 앱이 멈추지 않는다. 원문·진단은 남기지 않는다
        logger.warning("Search readiness probe failed: UNEXPECTED")
        return False


async def monitor(app: FastAPI, settings: Settings) -> None:
    """프로세스당 하나만 도는 점검 루프. 결과를 app.state에 (성공 여부, 시각)으로 남긴다.

    매핑은 한 번 읽어 app.state.mapping_rules에 고정한다. 점검과 실제 검색(SearchV2Source)이 같은 스냅샷을 쓰고,
    매핑 교체는 프로세스 재시작으로만 한다. 읽기에 실패하면 성공할 때까지 다음 주기에 다시 읽는다."""
    while True:
        if getattr(app.state, "mapping_rules", None) is None:
            try:
                app.state.mapping_rules = load_rules(settings)
            except SearchError:
                pass
        rules = getattr(app.state, "mapping_rules", None)
        ok = rules is not None and await probe(settings, rules)
        app.state.search_probe = (ok, time.monotonic())
        await asyncio.sleep(SUCCESS_INTERVAL_SECONDS if ok else FAILURE_INTERVAL_SECONDS)


def ready(app: FastAPI, settings: Settings) -> bool:
    """/readyz의 실제 모드 판정. DB를 부르지 않고 캐시만 읽는다.

    검색 스위치가 꺼져 있거나 설정이 맞지 않으면 준비되지 않았다.
    마지막 점검이 실패면 이전 성공이 최근이어도 즉시 준비되지 않은 것이다.
    """
    if not settings.search_enabled or not local_valid(settings):  # 파일·DB를 읽지 않는다
        return False
    state = getattr(app.state, "search_probe", None)
    return bool(state and state[0] and time.monotonic() - state[1] <= MAX_AGE_SECONDS)
