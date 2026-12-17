"""실행 도구: 평가 문항마다 서비스의 실제 추천 흐름을 끝까지 돌리고 결과를 파일에 남긴다.

문항 하나가 요청 하나다. 서버가 요청을 받았을 때와 같은 순서(해석 → 검색 → 선택·이유 → 보충)를 서비스 코드
`app.pipeline.run`으로 그대로 돌린다. 이 도구는 채점하지 않는다. 결과만 남기고, 판정은 eval/judge.py가, 지표 계산은
채점 도구가 한다.

해석·임베딩·생성은 Gemini를 부르므로 유료다. `--approve calls<N>`으로 승인한 전송 횟수에 닿으면 보내기 전에 멈추고,
`--dry-run`은 아무것도 보내지 않고 준비물만 확인한다. Gemini 밖의 주소로는 아무것도 보내지 않는다.
설정은 환경 변수나 .env를 읽지 않고 이 파일에 고정한 값을 쓴다(키와 DB 주소만 환경 변수에서 받는다).
`--readiness`를 주면 서버처럼 준비 점검 루프를 띄워 둔 채로 돈다. `--reference-title`을 주면 거기에 더해 유사 작품
검색(기준 작품·제목 제외)을 켠다. 끈 실행과 켠 실행을 견줄 때는 끈 쪽에 `--readiness`를 줘서 점검 조건을 맞춘다.
사용법과 준비물은 eval/README.md.
"""

import argparse
import asyncio
import contextlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import psycopg
from fastapi import FastAPI
from pydantic import ValidationError

from app import condition_notice, pipeline, readiness, retrieval
from app import search_v2 as search_module
from app.candidates import SearchSpec
from app.config import Settings
from app.errors import SearchError
from app.generate import BACKFILL_VERSION, GEN_VERSION
from app.interpret import PROMPT_VERSION
from app.mapping import load_rules
from app.schemas import RagRequest
from app.search_v2 import (
    TITLE_CAPABILITIES,
    build_search_spec,
    contract_for,
    parse_result,
    titles_sendable,
    validate_body,
)
from eval.search_eval import (
    OTT_CODES,
    RUN_NAME,
    Database,
    data_folder,
    digest,
    flag,
    inside,
    invalid,
    load_questions,
    read_rows,
    snapshot,
    strict_json,
)

KEY_ENV = "GEMINI_API_KEY"
DSN_ENV = "PG_DSN"  # 서비스 코드가 검색 함수를 부를 때 쓰는 주소. 서비스와 같은 이름이다
GEMINI_HOST = "generativelanguage.googleapis.com"
OTHER_FILE = "other_questions.csv"
SERVER_SECONDS = 15  # 서버가 요청 하나에 쓰는 상한(app/main.py)
READY_WAIT_SECONDS = 20  # 준비 점검 루프의 첫 성공을 기다리는 상한(첫 점검은 0~5초 안에 시작한다)
PROBE_SECONDS = 10  # 시작 전 검색 함수 확인의 시간 상한
STAGES = 4  # 요청 하나가 Gemini를 부를 수 있는 단계 수: 해석, 임베딩, 생성, 보충
RETRYABLE = frozenset({429, 500, 502, 503, 504})  # 서비스가 다시 보내는 응답
RUN_WIDE = frozenset({401, 403, 404})  # 키·권한·모델 이름의 문제. 어느 요청을 보내도 같은 응답이다
KEY_MESSAGE = re.compile(
    r"api key (is )?(not valid|invalid|not found|missing|expired)|invalid api key|pass a valid api key", re.IGNORECASE
)
APPROVAL = re.compile(r"calls([1-9][0-9]{0,4})")
SECRET = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
LABEL_KINDS = {"GENRE": "genres", "SITUATION": "situations", "MOOD": "moods", "ERA": "eras"}
ROOT = Path(__file__).resolve().parents[1]
# 서버와 같게 고정하는 스위치(결정 L-065). 서버의 값은 기록 기준이며, 바뀌면 여기를 고친다.
# reference_title_search_enabled만 실행 옵션(--reference-title)으로 켤 수 있다. 줄거리 찾기(--plot-search)는
# plot_search_enabled와 그 스위치에 필요한 두 해석 스위치(exclusion_filters_enabled·followup_marks_enabled)를 함께 켠다.
# 지금 서버(gitops prod)와 같게 돌릴 때 쓰는 옵션: 검색 함수(--search-function v3), 매핑(--mapping v2),
# 두 안내(--notices: condition_notice_enabled·condition_limit_notice_enabled). 주지 않으면 지난 기준선과 같은 값이다.
# 다른 값은 옵션으로 바꾸지 않는다
NOTICE_SWITCHES = {"condition_notice_enabled": True, "condition_limit_notice_enabled": True}
MAPPINGS = {"v1": "genre-map-v1.json", "v2": "genre-map-v2.json"}
PLOT_SWITCHES = {"plot_search_enabled": True, "exclusion_filters_enabled": True, "followup_marks_enabled": True}
SWITCHES = {
    "mock_mode": False,
    "search_enabled": True,
    "condition_notice_enabled": False,
    "condition_limit_notice_enabled": False,
    "reference_title_search_enabled": False,
    "followup_marks_enabled": False,
    "exclusion_filters_enabled": False,
    "plot_search_enabled": False,
    "langfuse_enabled": False,
    "langfuse_capture_text": False,
}
# 코드의 기본값을 그대로 쓰는 설정. 환경 변수에 다른 값이 있어도 따르지 않도록 값을 직접 넣는다
DEFAULTS = (
    "embedding_model",
    "generation_model",
    "vector_schema",
    "max_attempts",
    "retry_base_delay",
    "candidate_limit",
    "backfill_min_remaining_seconds",
    "reference_weight",
    # 검색 함수의 기본은 v2다. v3는 --search-function v3로 고른다(정책은 코드 기본값 그대로)
    "search_function",
    "search_policy_v3",
)


class CapReached(BaseException):
    """승인한 전송 횟수에 닿았다. 이 요청은 보내지 않았다. 서비스 코드가 삼키지 않도록 BaseException이다."""


class Blocked(BaseException):
    """Gemini의 해석·생성·임베딩이 아닌 곳으로 보내려 했다. 보내지 않았다."""


class Refused(BaseException):
    """Gemini가 키나 모델 설정 때문에 요청을 거절했다. 모든 요청이 같은 응답을 받는다.

    서비스는 이것을 502로 답하고 다음 요청으로 넘어간다. 평가에서 그대로 두면 모든 문항이 502인 실행이 "완료"로 남고,
    유료 요청을 문항 수만큼 쓴다. 그래서 처음 거절된 곳에서 실행을 멈춘다.
    """


# ---------------------------------------------------------------- 전송 감시


class Guard(httpx.AsyncBaseTransport):
    """서비스 코드의 Gemini 전송을 감싼다. 보내기 직전에 세고, 승인한 횟수에 닿으면 보내지 않는다.

    재시도도 한 번씩 센다. 서비스 코드는 호출마다 클라이언트를 닫으므로 실제 전송기는 요청마다 새로 만든다.
    """

    def __init__(self, cap: int, make: Callable[[], httpx.AsyncBaseTransport] = httpx.AsyncHTTPTransport):
        self.cap, self.make = cap, make
        self.sent = {"generate": 0, "embed": 0}

    def total(self) -> int:
        return sum(self.sent.values())

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        kind = None
        if request.url.host == GEMINI_HOST and request.url.scheme == "https" and request.method == "POST":
            kind = "embed" if request.url.path.endswith(":embedContent") else None
            kind = "generate" if request.url.path.endswith(":generateContent") else kind
        if kind is None:
            raise Blocked
        if self.total() >= self.cap:
            raise CapReached
        self.sent[kind] += 1
        inner = self.make()
        try:
            response = await inner.handle_async_request(request)
            await response.aread()  # 전송기를 닫기 전에 본문을 다 읽어 둔다
            status = response.status_code
            if status in RUN_WIDE or (status == 400 and about_key(response)):
                raise Refused(status)
            # 그 밖의 응답은 판단하지 않고 서비스에 넘긴다. 정상인지, 다시 보낼지, 오류로 끝낼지는 서비스 코드가 정하고
            # 평가는 그 결과를 쓴다(이 도구가 응답을 따로 해석하면 서비스의 판단과 어긋나는 틈이 생긴다)
            return response
        finally:
            await inner.aclose()


def about_key(response: httpx.Response) -> bool:
    """400 응답이 키가 유효하지 않다는 내용인지. Gemini는 틀린 키에 401이 아니라 400을 주기도 한다.

    본문의 모양이 달라 알아보지 못하면 실행은 멈추지 않고 문항마다 서비스의 오류로 기록된다. 이 도구는 그 이상을
    짐작하지 않는다(환경 문제와 서비스 코드의 문제가 같은 모양으로 나타나, 짐작하면 코드의 문제까지 걸러 버린다).
    그래서 전체 실행 전에 `--only`로 한 문항을 먼저 돌려 정상 응답이 오는지 본다(README).
    """
    try:
        error = response.json()["error"]
        reasons = [detail.get("reason") for detail in error.get("details") or [] if isinstance(detail, dict)]
        # 구조화된 사유와 상태를 먼저 본다. 메시지는 키가 유효하지 않거나 없다고 밝힌 문구일 때만 쓴다
        # ("api key"라는 글자가 들어 있다는 것만으로는 키 문제가 아니다)
        return (
            "API_KEY_INVALID" in reasons
            or error.get("status") in ("UNAUTHENTICATED", "PERMISSION_DENIED")
            or bool(KEY_MESSAGE.search(str(error.get("message") or "")))
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


# ---------------------------------------------------------------- 입력


def load_other(path: Path, raw: bytes) -> list[dict]:
    """추천이 아닌 문항(데이터 밖, 프롬프트 인젝션, 특정 작품 찾기, 인물 질문). 정답 조건이 없고 기대 답만 있다."""
    name, seen, rows = path.name, set(), []
    for line, row in read_rows(path, name, ("qid", "question", "intent_label", "expected_answer"), raw):
        if not row["qid"].strip() or row["qid"] != row["qid"].strip() or row["qid"] in seen:
            raise invalid(name, line, "문항 번호가 비었거나 앞뒤에 공백이 있거나 겹친다")
        seen.add(row["qid"])
        if not row["question"].strip() or not row["intent_label"].strip():
            raise invalid(name, line, "질문이나 라벨이 비었다")
        rows.append(row)
    return rows


def providers_of(question: dict, providers: dict[str, str], active: set[str]) -> list[str]:
    """문항의 정답 조건에 켜진 OTT를 사용자의 구독 OTT(preferences.ottProviderIds)로 옮긴다.

    평가 v4에서 OTT는 질문 문장이 아니라 화면에서 고른 값이었다. 서비스에서 그 자리는 구독 OTT다.
    """
    hard = strict_json(question["structured_query"])["hard_filters"]
    codes = [code for key, code in OTT_CODES.items() if flag(hard, key)]
    missing = [code for code in codes if code not in providers]
    if missing:
        raise ValueError(f"DB에 없는 OTT: {missing}")
    outside = [code for code in codes if providers[code] not in active]
    if outside:  # 서비스가 이런 선택을 입력 오류로 끝낸다. 유료 해석 호출을 쓰기 전에 걸러 둔다
        raise ValueError(f"매핑의 활성 OTT가 아니다: {outside}")
    return sorted(providers[code] for code in codes)


def build_request(run: str, qid: str, question: str, otts: list[str], now: datetime) -> dict:
    """첫 요청(이전 대화 없음, 화면 선택 없음). chat이 보내는 것과 같은 모양이다."""
    return {
        "contractVersion": "recommend-rag-v1",
        "requestId": f"eval-{run}-{qid}",
        "deadlineAt": (now + timedelta(seconds=SERVER_SECONDS)).isoformat(),
        "requestKind": "CHAT",
        "query": question,
        "preferences": {"genreIds": [], "ottProviderIds": otts, "eraIds": []},
        "conditions": {},
        "finalOverrides": {},
        "previousInterpretation": None,
        "excludedContentIds": [],
        "targetCount": 3,
    }


def plan(
    run: str, questions: list[dict], other: list[dict], providers: dict[str, str], active: set[str]
) -> tuple[list[dict], list[dict]]:
    """문항을 실행 순서대로 늘어놓는다. 돌릴 수 없는 문항은 따로 돌려준다.

    돌릴 수 없는 경우: 정답 조건을 읽을 수 없음, OTT가 DB나 매핑에 없음, 요청이 계약에 맞지 않음(질문이 너무 긺 등).
    사유에는 조건 이름·OTT 코드·검증 오류의 종류와 칸 이름만 넣는다. 질문과 입력 값은 넣지 않는다.
    """
    items, broken = [], []
    rows = [(q, "rec", "") for q in questions] + [(q, "other", q["intent_label"]) for q in other]
    for q, kind, label in rows:
        otts: list[str] = []
        try:
            if kind == "rec":
                otts = providers_of(q, providers, active)
            RagRequest.model_validate(build_request(run, q["qid"], q["question"], otts, datetime.now(UTC)))
        except ValidationError as exc:
            where = sorted(
                {f"{'.'.join(str(part) for part in error['loc'])}: {error['type']}" for error in exc.errors()}
            )
            broken.append({"qid": q["qid"], "reason": f"요청이 계약에 맞지 않는다: {where}"})
        except ValueError as exc:  # 이 도구와 조건 판독 함수가 만든 문구다(조건 이름과 OTT 코드만 들어 있다)
            broken.append({"qid": q["qid"], "reason": str(exc)[:200]})
        except Exception as exc:  # 조건의 모양이 다르다. 내용이 섞이지 않게 종류만 남긴다
            broken.append({"qid": q["qid"], "reason": f"정답 조건을 읽을 수 없다: {type(exc).__name__}"})
        else:
            items.append({"qid": q["qid"], "set": kind, "label": label, "question": q["question"], "otts": otts})
    return items, broken


# ---------------------------------------------------------------- 서비스 준비


class FixedSettings(Settings):
    """환경 변수와 .env를 읽지 않는 서비스 설정. 직접 넣은 값과 코드의 기본값만 쓴다."""

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        return (init_settings,)


def fixed_settings(
    key: str,
    dsn: str,
    reference_title: bool = False,
    plot_search: bool = False,
    *,
    search_function: str = "v2",
    mapping: str = "v1",
    notices: bool = False,
) -> Settings:
    """서비스 설정. 환경 변수와 .env를 따르지 않고 여기 고정한 값만 쓴다.

    reference_title은 실행 옵션으로 받은 유사 작품 검색 스위치다. 주지 않으면 고정값(꺼짐) 그대로다.
    plot_search는 줄거리 찾기 스위치다(이슈 #110). 켜면 그 스위치가 요구하는 두 해석 스위치도 켠다.
    search_function·mapping·notices는 지금 서버와 같게 돌릴 때 주는 값이다. 기본값은 지난 기준선과 같다."""
    if search_function not in ("v2", "v3") or mapping not in MAPPINGS:
        raise ValueError("search_function은 v2·v3, mapping은 v1·v2 중 하나다")
    defaults = {name: Settings.model_fields[name].default for name in DEFAULTS} | {"search_function": search_function}
    switches = SWITCHES | {"reference_title_search_enabled": reference_title}
    switches |= (PLOT_SWITCHES if plot_search else {}) | (NOTICE_SWITCHES if notices else {})
    return FixedSettings(
        **switches,
        **defaults,
        gemini_api_key=key,
        pg_dsn=dsn,
        internal_service_token="eval",  # 내부 토큰은 HTTP 진입점에서만 쓴다. 이 도구는 그 뒤의 흐름을 직접 부른다
        content_base_url="http://content.invalid",  # 화면 선택지 이름은 아래에서 DB로 채워 두므로 부르지 않는다
        mapping_file=str(ROOT / "app" / "mappings" / MAPPINGS[mapping]),
        langfuse_public_key="",
        langfuse_secret_key="",
    )


class Reader:
    """본 실행에서 화면 선택지 이름·OTT·작품 키를 읽는 접속. 서비스 코드가 검색하는 DB와 같은 주소(PG_DSN)를 쓴다.

    두 접속이 다른 DB를 보면 추천된 작품의 작품 키가 다른 작품을 가리킬 수 있으므로 주소를 하나로 묶는다.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn

    def rows(self, statement: str) -> list[list[str]]:
        with psycopg.connect(self.dsn, connect_timeout=PROBE_SECONDS) as conn:
            return [[str(value) for value in row] for row in conn.execute(statement).fetchall()]


class SearchWatch:
    """서비스 코드의 검색 함수 호출을 감싸 검색 DB 쪽 실패를 센다.

    DB에 접속하지 못하거나 권한·설정이 틀려 난 실패는 평가 환경의 문제다. 서비스는 이것도 503으로 답하므로 응답만
    봐서는 서비스 품질과 구분되지 않는다. 세는 것은 근거가 있는 환경 실패뿐이다: 서비스의 DB 호출부가 503으로 바꿔 올린
    것, DB 드라이버의 오류, 연결(운영체제) 오류. 시간 초과(504)는 서비스가 정한 마감 안의 실제 동작이라 세지 않는다.
    그 밖의 예외(검색 코드의 버그)도 세지 않는다. 다른 서비스 코드의 예외와 똑같이 500으로 기록돼 평가에 쓰인다.
    """

    def __init__(self):
        self.failures = 0
        self.titled = 0  # 기준 작품·제목 제외가 실린 검색 요청 수
        self.seen: dict | None = None  # 마지막 추천 검색이 돌려준 후보의 작품 키(#93)
        # 서비스는 요청의 계약에 따라 v2나 v3 함수를 부른다(search_v2.call_function). 둘 다 감싼다
        self.originals = {"search_v2": search_module.search_v2, "search_v3": search_module.search_v3}

    def wrapped(self, name: str) -> Callable:
        async def call(settings, vector, spec, deadline):
            return await self.observe(self.originals[name], settings, vector, spec, deadline)

        return call

    async def __call__(self, settings, vector, spec, deadline):
        return await self.observe(self.originals["search_v2"], settings, vector, spec, deadline)

    async def observe(self, original, settings, vector, spec, deadline):
        if "reference_titles" in spec or "exclude_titles" in spec:
            self.titled += 1
        try:
            result = await original(settings, vector, spec, deadline)
        except SearchError as exc:
            if exc.status == 503:
                self.failures += 1
            raise
        except (psycopg.Error, OSError):
            self.failures += 1
            raise
        if spec.get("relevance_limit") == search_module.RELEVANCE_LIMIT:
            # 준비 점검의 검색(관련도 1편)은 빼고 추천 검색만 남긴다. 함수가 돌려준 순서 그대로이고, 서비스의 결과 검사
            # 전의 값이다. 평가 요청에는 제외 목록이 없으므로 검사를 통과했다면 생성 AI가 본 후보와 순서까지 같다
            self.seen = {slot: candidate_keys(result, slot) for slot in ("relevance", "famous")}
        return result

    def __enter__(self) -> "SearchWatch":
        search_module.search_v2 = self
        search_module.search_v3 = self.wrapped("search_v3")
        return self

    def __exit__(self, *exc) -> None:
        search_module.search_v2 = self.originals["search_v2"]
        search_module.search_v3 = self.originals["search_v3"]


def candidate_keys(result: object, slot: str) -> list | None:
    """검색 함수 결과의 한 칸에서 작품 키만 순서대로 꺼낸다. 모양이 다르면 None(서비스 검사가 따로 실패시킨다)."""
    rows = result.get(slot) if isinstance(result, dict) else None
    if not isinstance(rows, list):
        return None
    return [row.get("content_key") if isinstance(row, dict) else None for row in rows]


def reading(stage: str, read: Callable[[], object]) -> object:
    """DB를 읽다가 난 오류는 단계와 종류만 알리고 멈춘다. 오류 원문에는 접속 주소와 비밀번호가 실릴 수 있다."""
    try:
        return read()
    except Exception as exc:
        raise SystemExit(f"DB 조회에 실패해 시작하지 않는다({stage}): {type(exc).__name__}") from None


async def probe(settings: Settings, rules: dict) -> None:
    """모델에 보내기 전에 서비스와 같은 경로로 검색 함수를 한 번 불러 본다(무료). 실패하면 예외가 난다."""
    contract = contract_for(settings)  # 설정이 고른 검색 함수(v2·v3)를 서비스와 같은 경로로 부른다
    body = build_search_spec(SearchSpec(query="probe", filters={}, conditions={}, excluded_ids=[]), rules, contract)
    body["relevance_limit"], body["famous_limit"] = 1, 0
    validate_body(body, contract)
    deadline = datetime.now(UTC) + timedelta(seconds=PROBE_SECONDS)
    parse_result(await search_module.call_function(settings, [1.0] + [0.0] * 1023, body, deadline), body)


def titles_ready(app: FastAPI) -> bool:
    """서비스가 지금 기준 작품·제목 제외를 검색 함수에 넘길 수 있다고 보는가(유효한 준비 점검의 지원 조건)."""
    return TITLE_CAPABILITIES <= readiness.search_capabilities(app)


async def title_support(settings: Settings, rules: dict) -> str:
    """이 DB의 검색 함수가 기준 작품·제목 제외 입력을 지원한다고 알리는가. 서비스의 준비 점검을 한 번 돌린다(무료).

    "supported", "unsupported"(점검은 성공했고 두 입력이 지원 조건에 없다), 또는 점검이 실패한 종류
    ("transient"·"fatal")를 돌려준다. 미지원과 점검 실패는 조치가 다르다(DB를 바꾼다 / 접속·권한·계약을 본다).
    점검은 실패 사유의 원문을 남기지 않으므로 여기서도 종류만 안다.
    """
    readiness.SEEN_CAPABILITIES.clear()
    result = await readiness.probe(settings, rules)
    if result != readiness.OK:
        return result
    return "supported" if TITLE_CAPABILITIES <= readiness.SEEN_CAPABILITIES else "unsupported"


class ProbeWatch:
    """준비 점검 루프가 돌린 점검을 결과 종류별로 센다. 시간 초과를 읽을 때 점검이 얼마나 돌았고 실패했는지 본다."""

    def __init__(self):
        self.counts = {readiness.OK: 0, readiness.TRANSIENT: 0, readiness.FATAL: 0}
        self.original = readiness.probe

    async def __call__(self, settings, rules=None):
        result = await self.original(settings, rules)
        self.counts[result] = self.counts.get(result, 0) + 1
        return result

    def __enter__(self) -> "ProbeWatch":
        readiness.probe = self
        return self

    def __exit__(self, *exc) -> None:
        readiness.probe = self.original


class TitleWatch:
    """서비스가 "이 요청의 기준 작품·제목 제외를 검색 함수에 넘기는가"를 판정한 순간을 기록한다.

    제목 조건이 있는 요청에서만 남긴다. 판정 자체는 서비스 코드가 하고 이 감시는 값을 바꾸지 않는다.

    - ready: 그 순간 준비 점검의 지원 조건이 유효했는가
    - sendable: 제목이 보낼 수 있는 범위였는가(서비스 규칙: 기준 제목 4개 이상, 200자 넘는 제목은 넘기지 않는다)
    - blockedByProbe: **준비 점검 때문에 이 요청의 처리 결과가 달라졌는가.** 점검이 유효했다면 내렸을 판정으로 서비스의
      미지원 조건 판정(condition_notice.first_code)을 다시 해 보고, 실제 판정의 결과와 다를 때만 참이다. 특정 회차처럼
      제목보다 먼저 걸리는 조건이 있는 요청은 점검과 상관없이 검색 전에 끝나므로 거짓이다(공통 스키마 5.1절의 우선순위)
    - sent(문항 기록에서 채운다): 제목이 실제로 검색 요청에 실렸는가
    """

    def __init__(self):
        self.last: dict | None = None
        self.original = retrieval.title_search_supported

    def __call__(self, app, settings, interpretation):
        decided = self.original(app, settings, interpretation)
        filters = interpretation.get("filters", {})
        if filters.get("referenceTitles") or filters.get("excludeTitles"):
            sendable = titles_sendable(filters)
            if_ready = settings.reference_title_search_enabled and sendable  # 점검이 유효했다면 내렸을 판정
            actual = condition_notice.first_code(interpretation, titles_supported=decided)
            self.last = {
                "ready": titles_ready(app),
                "sendable": sendable,
                "blockedByProbe": actual != condition_notice.first_code(interpretation, titles_supported=if_ready),
            }
        return decided

    def __enter__(self) -> "TitleWatch":
        retrieval.title_search_supported = self
        return self

    def __exit__(self, *exc) -> None:
        retrieval.title_search_supported = self.original


async def with_readiness(app: FastAPI, settings: Settings, work: Callable[[], object], titles: bool) -> str:
    """서버처럼 준비 점검 루프(readiness.monitor)를 띄워 둔 채로 work를 돌린다.

    서버는 검색이 켜져 있으면 유사 작품 스위치와 상관없이 이 루프를 돌린다. 서비스는 유효한 점검 결과가 있을 때만 기준
    작품·제목 제외를 검색 함수에 넘기고, 결과는 마지막 성공에서 일정 시간이 지나면 무효가 된다. 실행이 그보다 길어서
    시작할 때 한 번 점검해서는 모자란다. 루프의 첫 성공을 기다렸다가 시작하고(titles가 참이면 두 입력의 지원까지),
    기다려도 확인되지 않으면 아무것도 보내지 않고 멈춘 이유를 돌려준다.
    """
    task = asyncio.create_task(readiness.monitor(app, settings))
    confirmed = titles_ready if titles else readiness.probe_valid
    try:
        limit = time.monotonic() + READY_WAIT_SECONDS
        while not confirmed(app):
            if task.done() or time.monotonic() > limit:
                what = "기준 작품·제목 제외 지원을" if titles else "검색 준비를"
                return f"준비 점검 루프가 {what} 확인하지 못했다"
            await asyncio.sleep(0.02)
        return await work()
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


def labels_from(db: Database) -> dict[str, dict[str, str]]:
    """화면 선택지 이름. 서버에서는 content 서비스가 같은 표를 읽어 준다."""
    table: dict[str, dict[str, str]] = {kind: {} for kind in LABEL_KINDS.values()}
    for kind, option, label in db.rows(
        "select kind, option_id::text, label from catalog.preference_options where is_active"
    ):
        if kind in LABEL_KINDS:
            table[LABEL_KINDS[kind]][option] = label
    return table


def prepare(settings: Settings, labels: dict, guard: Guard) -> FastAPI:
    """서비스 코드가 읽는 앱 상태를 채운다. 매핑은 서버처럼 한 번 읽어 고정한다."""
    app = FastAPI()
    app.state.mapping_rules = load_rules(settings)
    app.state.catalog_cache = (float("inf"), labels)  # 만료되지 않는 보관값. content 서비스를 부르지 않는다
    app.state.genai_transport = guard
    app.state.embedding_transport = guard
    return app


# ---------------------------------------------------------------- 문항 하나


async def run_one(app: FastAPI, settings: Settings, body: dict) -> dict:
    """서버의 요청 처리(app/main.py)와 같은 순서로 한 요청을 돌린다. 결과의 종류는 셋이다.

    OK: 계약에 맞는 응답.
    service_error: 서비스가 오류로 끝낸 것. 시간 초과(504)와 서비스가 정한 오류 코드, 그리고 서비스 코드에서 난 그 밖의
    예외(서버라면 500 INTERNAL_ERROR로 답한다)가 여기에 든다. 사용자가 받았을 결과이므로 평가에 그대로 쓴다.
    tool_error: 요청을 만들지 못한 것처럼 서비스 코드에 들어가기 전의 문제.
    전송 감시가 멈춘 경우는 여기서 잡지 않고 위로 올린다.
    """
    started = time.perf_counter()
    row = {"outcome": "OK", "status": 200, "code": None, "response": None, "error": ""}
    try:
        request = RagRequest.model_validate(body)
        deadline = min(request.deadlineAt, datetime.now(UTC) + timedelta(seconds=SERVER_SECONDS))
    except Exception as exc:
        row |= {"outcome": "tool_error", "status": None, "error": f"요청 조립 실패: {type(exc).__name__}"}
        row["seconds"] = round(time.perf_counter() - started, 2)
        return row
    try:
        async with asyncio.timeout(max(0, (deadline - datetime.now(UTC)).total_seconds())):
            row["response"] = await pipeline.run(app, settings, request, deadline)
    except TimeoutError:
        row |= {"outcome": "service_error", "status": 504, "code": "AI_TIMEOUT"}
    except SearchError as exc:
        row |= {"outcome": "service_error", "status": exc.status, "code": exc.code}
    except Exception as exc:  # 사유의 원문은 남기지 않는다(요청 내용이 섞일 수 있다). 종류 이름만 남긴다
        row |= {"outcome": "service_error", "status": 500, "code": "INTERNAL_ERROR", "error": type(exc).__name__}
    row["seconds"] = round(time.perf_counter() - started, 2)
    return row


def masked(value: object) -> object:
    """키처럼 생긴 글자를 가린다. 서비스 응답에 키가 실릴 경로는 없지만 파일에 쓰기 전에 한 번 더 본다."""
    if isinstance(value, str):
        return SECRET.sub("[MASKED]", value)
    if isinstance(value, list):
        return [masked(item) for item in value]
    if isinstance(value, dict):
        return {key: masked(item) for key, item in value.items()}
    return value


def picked(response: dict | None) -> list[str]:
    items = (response or {}).get("recommendations") or []
    return [item["contentId"] for item in items]


def keys_of(db: Database, ids: list[str]) -> dict[str, str]:
    """작품 ID(UUID) → 평가에서 쓰는 작품 키(movie:123)."""
    ids = sorted(set(ids))
    if not ids:
        return {}
    if not all(UUID.fullmatch(value) for value in ids):
        raise ValueError("작품 ID 형식이 아니다")
    listed = ", ".join(f"'{value}'" for value in ids)
    statement = (
        "select content_id::text, media_type || ':' || external_id from catalog.content_external_ids "
        f"where source = 'tmdb' and content_id in ({listed})"
    )
    rows = db.rows(statement)
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("한 작품 ID에 작품 키가 둘 이상이다")
    return {row[0]: row[1] for row in rows}


# ---------------------------------------------------------------- 실행


def commit() -> str | None:
    """실행한 코드의 커밋. git이 없는 환경(컨테이너)에서는 .git을 직접 읽고, 그것도 안 되면 None이다."""
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", done.stdout.strip()):
            return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        head = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            head = (ROOT / ".git" / head[5:]).read_text(encoding="utf-8").strip()
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else None
    except OSError:
        return None


def describe(settings: Settings, rules: dict) -> dict:
    """요약에 남길 고정 조건. 비밀값은 넣지 않는다."""
    prompts = sorted((ROOT / "app" / "prompts").glob("*.txt"))
    return {
        # 실제로 쓴 값을 적는다. 옵션으로 켠 스위치도 여기에 남는다
        "settings": {name: getattr(settings, name) for name in (*SWITCHES, *DEFAULTS)},
        "serverSeconds": SERVER_SECONDS,
        "promptVersions": {"interpret": PROMPT_VERSION, "generate": GEN_VERSION, "backfill": BACKFILL_VERSION},
        "promptFiles": {path.name: digest(path) for path in prompts},
        "search": {
            "contract": contract_for(settings).contract_version,
            "policy": contract_for(settings).policy_version,
            "mapping": rules["mappingVersion"],
        },
        "mappingFile": digest(Path(settings.mapping_file)),
        "commit": commit(),
        "script": digest(Path(__file__)),
    }


async def run_all(
    items: list[dict],
    run: str,
    app: FastAPI,
    settings: Settings,
    guard: Guard,
    watch: SearchWatch,
    lookup: Callable[[list[str]], dict[str, str]],
    write: Callable[[dict], None],
    loop: bool = False,
    title_watch: TitleWatch | None = None,
) -> str:
    """문항을 차례로 돌리고 하나 끝날 때마다 저장한다. 멈춘 이유를 돌려준다(끝까지 갔으면 빈 문자열).

    전송 감시가 멈춘 문항(상한, 허용하지 않은 주소, 모델의 거절)은 결과에 쓰지 않는다(반쯤 돈 결과를 남기지 않는다).
    추천된 작품의 작품 키를 찾지 못하면 그 문항은 도구 오류다(응답은 남긴다). 정상적으로 0편인 것과 다르다.
    loop가 참이면(준비 점검 루프를 띄운 실행) 문항 앞뒤로 점검이 유효했는지를 probeValid로 남긴다(진단용).
    title_watch가 있으면(유사 작품 검색을 켠 실행) 제목 조건이 있던 문항에 서비스의 판정 순간을 titleSearch로 남긴다.
    결과는 고치지 않고 기록만 한다.
    """
    for item in items:
        before, failures, titled = dict(guard.sent), watch.failures, watch.titled
        watch.seen = None
        valid_before = loop and readiness.probe_valid(app)
        if title_watch:
            title_watch.last = None
        body = build_request(run, item["qid"], item["question"], item["otts"], datetime.now(UTC))
        try:
            row = await run_one(app, settings, body)
        except CapReached:
            return "승인한 전송 횟수에 닿았다"
        except Blocked:
            return "허용하지 않은 주소로 보내려 했다"
        except Refused as exc:
            return f"모델이 키나 모델 설정 때문에 요청을 거절했다(HTTP {exc.args[0]})"
        ids = picked(row["response"])
        try:
            found = lookup(ids)
        except Exception as exc:
            row |= {"outcome": "tool_error", "error": f"작품 키 조회 실패: {type(exc).__name__}"}
            found = {}
        else:
            if any(value not in found for value in ids):
                row |= {"outcome": "tool_error", "error": "추천된 작품의 작품 키가 DB에 없다"}
        write(
            masked(
                {
                    "qid": item["qid"],
                    "set": item["set"],
                    "label": item["label"],
                    "requestId": body["requestId"],
                    "ottProviderIds": item["otts"],
                    **row,
                    "picks": [found.get(value) for value in ids],
                    "candidates": watch.seen,  # 검색하지 않은 문항(안내·오류)은 None
                    "sends": {kind: guard.sent[kind] - before[kind] for kind in guard.sent},
                    "dbFailure": watch.failures > failures,  # 검색 DB 쪽 실패. 평가 환경의 문제다
                }
                | ({"probeValid": {"before": valid_before, "after": readiness.probe_valid(app)}} if loop else {})
                | (
                    {"titleSearch": title_watch.last and {"sent": watch.titled > titled} | title_watch.last}
                    if title_watch
                    else {}
                )
            )
        )
    return ""


def main(argv: list[str] | None = None, *, database: Database | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(description="끝까지 연결한 추천 실행(Gemini 호출은 유료, --dry-run은 무료)")
    parser.add_argument("--data", required=True, help="문항이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="실행 이름. 결과는 <data>/out/<run>에 남는다")
    parser.add_argument("--docker", help="모의 실행에서만: DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--only", default="", help="쉼표로 구분한 qid만 실행")
    parser.add_argument(
        "--approve", help="승인한 전송 횟수 상한(해석·임베딩·생성·보충과 재시도를 모두 센다). 예: calls400"
    )
    parser.add_argument("--dry-run", action="store_true", help="아무것도 보내지 않고 준비물과 건수만 확인한다")
    parser.add_argument(
        "--readiness",
        action="store_true",
        help="서버처럼 준비 점검 루프를 띄워 둔 채로 돈다(DB만 부른다). 켠 실행과 견줄 끈 실행에 준다",
    )
    parser.add_argument(
        "--reference-title",
        action="store_true",
        help="유사 작품 검색(기준 작품·제목 제외)을 켠다. --readiness를 포함한다. 두 입력을 지원하는 DB가 필요하다",
    )
    parser.add_argument(
        "--plot-search",
        action="store_true",
        help="줄거리 찾기(이슈 #110)를 켠다. 제외 칸·변경 표시 해석 스위치도 함께 켠다",
    )
    parser.add_argument(
        "--search-function",
        choices=("v2", "v3"),
        default="v2",
        help="부를 검색 함수. v3는 그 DB에 v3 함수·정책·기준 비율이 있어야 한다(기본 v2)",
    )
    parser.add_argument(
        "--mapping",
        choices=tuple(MAPPINGS),
        default="v1",
        help="장르 매핑 파일(기본 v1). v2는 DB에 v2 스냅샷이 필요하다",
    )
    parser.add_argument(
        "--notices",
        action="store_true",
        help="미지원 조건 안내와 상한 초과 안내를 켠다(서버와 같게 돌릴 때)",
    )
    a = parser.parse_args(argv)

    if not RUN_NAME.fullmatch(a.run):
        raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    cap = 0
    if not a.dry_run:
        approved = APPROVAL.fullmatch(a.approve or "")
        if not approved:
            raise SystemExit(
                "유료 호출이다. --approve calls<N>으로 승인한 전송 횟수를 주거나 --dry-run으로 건수만 센다"
            )
        cap = int(approved.group(1))
        for name in (KEY_ENV, DSN_ENV):
            if not os.environ.get(name):
                raise SystemExit(f"환경 변수 {name}가 없다")
        if a.docker:
            raise SystemExit(f"본 실행은 DB 접속을 {DSN_ENV} 하나로만 한다(--docker는 모의 실행에서만 쓴다)")

    # 입력 파일은 한 번씩만 읽는다. 요약의 해시는 실제로 읽어 쓴 내용의 해시다
    hashes: dict[str, str] = {}
    path = inside(data, data / "questions.csv")
    raw, hashes["questions"] = snapshot(path)
    questions = load_questions(path, raw)
    path = inside(data, data / OTHER_FILE)
    if not path.is_file():  # 추천이 아닌 문항이 빠진 채로 "전체 실행"이 되지 않게 한다
        raise SystemExit(f"문항 파일이 없다: {OTHER_FILE}")
    raw, hashes["other"] = snapshot(path)
    other = load_other(path, raw)
    if not questions or not other:  # 열 이름만 있는 파일로 "전체 실행"이 끝나지 않게 한다
        raise SystemExit("문항 파일에 문항이 없다(추천 문항과 그 밖 문항이 모두 하나 이상 있어야 한다)")
    if {q["qid"] for q in questions} & {q["qid"] for q in other}:
        raise SystemExit("두 문항 파일에 같은 문항 번호가 있다")
    known = [q["qid"] for q in questions] + [q["qid"] for q in other]
    wanted = [qid for qid in a.only.split(",") if qid] if a.only else []
    if a.only and (not wanted or len(set(wanted)) != len(wanted) or set(wanted) - set(known)):
        raise SystemExit(f"--only에 없는 문항 번호나 겹치는 번호가 있다: {sorted(set(wanted) - set(known))}")
    if wanted:
        questions = [q for q in questions if q["qid"] in wanted]
        other = [q for q in other if q["qid"] in wanted]

    # 본 실행은 서비스 코드가 검색하는 주소 하나로 모든 것을 읽는다. 모의 실행은 키와 주소 없이도 돌 수 있게 따로 받는다
    if database is not None:
        db = database
    elif a.dry_run:
        db = Database(a.docker, a.database, "catalog")
    else:
        db = Reader(os.environ[DSN_ENV])
    statement = "select code, ott_provider_id::text from catalog.ott_providers where is_active"
    providers = dict(reading("OTT", lambda: db.rows(statement)))
    labels = reading("화면 선택지", lambda: labels_from(db))
    settings = fixed_settings(
        os.environ.get(KEY_ENV, "") if not a.dry_run else "",
        os.environ.get(DSN_ENV, ""),
        a.reference_title,
        a.plot_search,
        search_function=a.search_function,
        mapping=a.mapping,
        notices=a.notices,
    )
    guard = Guard(cap) if transport is None else Guard(cap, lambda: transport)
    try:
        app = prepare(settings, labels, guard)
    except SearchError:
        raise SystemExit("매핑 파일이 맞지 않아 시작하지 않는다") from None
    items, broken = plan(a.run, questions, other, providers, set(app.state.mapping_rules["activeOttProviderIds"]))
    if broken and not a.dry_run:  # 돌릴 수 없는 문항이 있으면 이 실행은 비교에 쓸 수 없다. 보내기 전에 멈춘다
        listed = "; ".join(f"{item['qid']}: {item['reason']}" for item in broken)
        raise SystemExit(f"돌릴 수 없는 문항이 있어 시작하지 않는다(모의 실행으로 확인한다): {listed}")
    counts = {
        "문항": len(items),
        "추천 문항": sum(item["set"] == "rec" for item in items),
        "그 밖 문항": sum(item["set"] == "other" for item in items),
        "돌리지 못하는 문항": len(broken),
        "전송(문항당 1회일 때)": len(items),
        "전송(재시도 없이 최대)": len(items) * STAGES,
        "전송(재시도 포함 최대)": len(items) * STAGES * settings.max_attempts,
    }
    if not a.dry_run and cap < len(items):
        raise SystemExit(f"승인한 전송 횟수({cap})가 문항 수({len(items)})보다 적다")
    watch = SearchWatch()
    loop = a.readiness or a.reference_title  # 준비 점검 루프를 띄우는가. 유사 작품 검색을 켜면 늘 띄운다
    probes, title_watch = ProbeWatch(), TitleWatch() if a.reference_title else None
    if not a.dry_run:  # 서비스와 같은 경로로 검색 함수를 불러 본다. 여기서 실패하면 아무것도 보내지 않는다
        try:
            with watch:
                asyncio.run(probe(settings, app.state.mapping_rules))
        except SearchError as exc:
            raise SystemExit(f"검색 DB 확인에 실패해 시작하지 않는다: {exc.status} {exc.code}") from None
        except Exception as exc:
            raise SystemExit(f"검색 DB 확인에 실패해 시작하지 않는다: {type(exc).__name__}") from None
        # 켰는데 이 DB의 검색 함수가 두 입력을 받지 못하면 유사 작품 문항이 모두 안내로 끝난다. 보내기 전에 멈춘다
        support = asyncio.run(title_support(settings, app.state.mapping_rules)) if a.reference_title else "supported"
        if support == "unsupported":
            raise SystemExit(
                "--reference-title을 줬지만 이 DB의 검색 함수가 기준 작품·제목 제외 입력을 지원하지 않아 "
                "시작하지 않는다(검색 함수가 최신인 DB인지 확인한다)"
            )
        if support != "supported":
            raise SystemExit(f"--reference-title의 지원 확인용 준비 점검이 실패해 시작하지 않는다(결과: {support})")

    statement = "select count(*) from catalog.contents where is_searchable"
    searchable = int(reading("작품 수", lambda: db.rows(statement))[0][0])

    out.mkdir(parents=True)
    inside(data, out)
    summary = {
        "run": a.run,
        "dryRun": a.dry_run,
        "finished": False,
        # full: 두 문항 파일의 모든 문항. partial: --only로 고른 문항만(기준선으로 쓰지 않는다)
        "scope": "partial" if wanted else "full",
        "only": wanted,
        "startedAt": datetime.now(UTC).isoformat(),
        "cap": cap,
        "inputs": hashes,
        "counts": counts,
        "broken": broken,
        "fixed": describe(settings, app.state.mapping_rules) | {"readinessLoop": loop},
        "searchableContents": searchable,
    }
    stopped = ""
    if not a.dry_run:
        with open(out / "results.jsonl", "a", encoding="utf-8") as handle:

            def write(row: dict) -> None:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()

            def work():
                return run_all(
                    items, a.run, app, settings, guard, watch, lambda ids: keys_of(db, ids), write, loop, title_watch
                )

            with watch, probes, title_watch or contextlib.nullcontext():
                stopped = asyncio.run(with_readiness(app, settings, work, a.reference_title) if loop else work())
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        outcomes = {name: sum(row["outcome"] == name for row in rows) for name in ("OK", "service_error", "tool_error")}
        # 서비스 코드의 예외(500)와 검색 DB 쪽 실패는 따로 센다. 앞의 것은 평가에 쓰는 결과이고 뒤의 것은 환경 문제다
        outcomes["internalError"] = sum(row["status"] == 500 for row in rows)
        outcomes["dbFailure"] = sum(row["dbFailure"] for row in rows)
        if loop:  # 루프가 돌린 점검의 결과별 횟수. 시간 초과를 읽을 때 함께 본다
            summary["readinessProbes"] = dict(probes.counts)
        if title_watch:
            asked = [row["titleSearch"] for row in rows if row["titleSearch"]]
            summary["titleSearch"] = {
                "asked": len(asked),  # 제목 조건이 있어 서비스가 전달 여부를 판정한 문항
                "sent": sum(item["sent"] for item in asked),
                "unsendable": sum(not item["sendable"] for item in asked),  # 서비스 규칙: 제목이 너무 많거나 길다
            }
            # 준비 점검이 유효하지 않아 처리 결과가 달라진 문항. 검색 DB 쪽 실패처럼 평가 환경의 문제다.
            # 제목 조건이 없는 문항, 제목을 넘긴 뒤 점검이 끊긴 문항, 제목보다 먼저 걸리는 조건(특정 회차)으로 끝난
            # 문항은 들지 않는다
            outcomes["titleSearchNotReady"] = sum(item["blockedByProbe"] for item in asked)
        summary |= {
            "sent": guard.sent,
            "done": len(rows),
            "outcomes": outcomes,
            "stopped": stopped,
            # 끝까지 갔고, 도구 오류와 검색 DB 쪽 실패가 없을 때만 채점에 쓸 수 있는 실행이다. 문항이 모두 서비스
            # 오류로 끝났어도 완료다(고친 코드가 전부 실패하는 것도 비교에 필요한 결과다, L-069). 그런 실행은 요약의
            # 결과 종류별 수에 그대로 드러난다
            "finished": not stopped
            and len(rows) == len(items)
            and not outcomes["tool_error"]
            and not outcomes["dbFailure"]
            and not outcomes.get("titleSearchNotReady", 0),
        }
    summary["finishedAt"] = datetime.now(UTC).isoformat()
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 질문·응답·작품은 화면에 찍지 않는다. 파일에만 남긴다
    shown = dict(counts)
    if not a.dry_run:
        shown |= {
            "끝난 문항": summary["done"],
            **summary["outcomes"],
            "전송": guard.total(),
            "finished": summary["finished"],
        }
    print(json.dumps({"run": a.run, "dryRun": a.dry_run, **shown}, ensure_ascii=False))
    if stopped:
        print(f"멈춤: {stopped}")
    print(f"기록: {out}")
    return 0 if (a.dry_run and not broken) or summary["finished"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
