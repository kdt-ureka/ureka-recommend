"""실행 도구: 평가 문항마다 서비스의 실제 추천 흐름을 끝까지 돌리고 결과를 파일에 남긴다.

문항 하나가 요청 하나다. 서버가 요청을 받았을 때와 같은 순서(해석 → 검색 → 선택·이유 → 보충)를 서비스 코드
`app.pipeline.run`으로 그대로 돌린다. 이 도구는 채점하지 않는다. 결과만 남기고, 판정은 eval/judge.py가, 지표 계산은
채점 도구가 한다.

해석·임베딩·생성은 Gemini를 부르므로 유료다. `--approve calls<N>`으로 승인한 전송 횟수에 닿으면 보내기 전에 멈추고,
`--dry-run`은 아무것도 보내지 않고 준비물만 확인한다. Gemini 밖의 주소로는 아무것도 보내지 않는다.
설정은 환경 변수나 .env를 읽지 않고 이 파일에 고정한 값을 쓴다(키와 DB 주소만 환경 변수에서 받는다).
사용법과 준비물은 eval/README.md.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi import FastAPI

from app import pipeline
from app.config import Settings
from app.errors import SearchError
from app.generate import BACKFILL_VERSION, GEN_VERSION
from app.interpret import PROMPT_VERSION
from app.mapping import load_rules
from app.schemas import RagRequest
from app.search_v2 import CONTRACT_VERSION, POLICY_VERSION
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
STAGES = 4  # 요청 하나가 Gemini를 부를 수 있는 단계 수: 해석, 임베딩, 생성, 보충
APPROVAL = re.compile(r"calls([1-9][0-9]{0,4})")
SECRET = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
LABEL_KINDS = {"GENRE": "genres", "SITUATION": "situations", "MOOD": "moods", "ERA": "eras"}
ROOT = Path(__file__).resolve().parents[1]
# 서버와 같게 고정하는 스위치(결정 L-065). 서버의 값은 기록 기준이며, 바뀌면 여기를 고친다
SWITCHES = {
    "mock_mode": False,
    "search_enabled": True,
    "condition_notice_enabled": False,
    "condition_limit_notice_enabled": False,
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
)


class CapReached(BaseException):
    """승인한 전송 횟수에 닿았다. 이 요청은 보내지 않았다. 서비스 코드가 삼키지 않도록 BaseException이다."""


class Blocked(BaseException):
    """Gemini의 해석·생성·임베딩이 아닌 곳으로 보내려 했다. 보내지 않았다."""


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
            return response
        finally:
            await inner.aclose()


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
    questions: list[dict], other: list[dict], providers: dict[str, str], active: set[str]
) -> tuple[list[dict], list[dict]]:
    """문항을 실행 순서대로 늘어놓는다. 조건을 읽을 수 없는 문항은 돌리지 않고 따로 돌려준다."""
    items, broken = [], []
    for q in questions:
        try:
            otts = providers_of(q, providers, active)
        except (ValueError, KeyError, TypeError) as exc:
            broken.append({"qid": q["qid"], "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})
            continue
        items.append({"qid": q["qid"], "set": "rec", "label": "", "question": q["question"], "otts": otts})
    for q in other:
        items.append(
            {"qid": q["qid"], "set": "other", "label": q["intent_label"], "question": q["question"], "otts": []}
        )
    return items, broken


# ---------------------------------------------------------------- 서비스 준비


def fixed_settings(key: str, dsn: str) -> Settings:
    """서비스 설정. 환경 변수와 .env를 따르지 않고 여기 고정한 값만 쓴다."""
    defaults = {name: Settings.model_fields[name].default for name in DEFAULTS}
    return Settings(
        _env_file=None,
        **SWITCHES,
        **defaults,
        gemini_api_key=key,
        pg_dsn=dsn,
        internal_service_token="eval",  # 내부 토큰은 HTTP 진입점에서만 쓴다. 이 도구는 그 뒤의 흐름을 직접 부른다
        content_base_url="http://content.invalid",  # 화면 선택지 이름은 아래에서 DB로 채워 두므로 부르지 않는다
        mapping_file=str(ROOT / "app" / "mappings" / "genre-map-v1.json"),
        langfuse_public_key="",
        langfuse_secret_key="",
    )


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

    OK: 계약에 맞는 응답. service_error: 서비스가 오류 응답으로 끝낸 것(시간 초과 포함, 서비스의 실제 결과다).
    tool_error: 그 밖의 예외(도구나 환경의 문제). 전송 감시가 멈춘 경우는 여기서 잡지 않고 위로 올린다.
    """
    started = time.perf_counter()
    row = {"outcome": "OK", "status": 200, "code": None, "response": None, "error": ""}
    try:
        request = RagRequest.model_validate(body)
        deadline = min(request.deadlineAt, datetime.now(UTC) + timedelta(seconds=SERVER_SECONDS))
        async with asyncio.timeout(max(0, (deadline - datetime.now(UTC)).total_seconds())):
            row["response"] = await pipeline.run(app, settings, request, deadline)
    except TimeoutError:
        row |= {"outcome": "service_error", "status": 504, "code": "AI_TIMEOUT"}
    except SearchError as exc:
        row |= {"outcome": "service_error", "status": exc.status, "code": exc.code}
    except Exception as exc:  # 사유의 원문은 남기지 않는다(요청 내용이 섞일 수 있다)
        row |= {"outcome": "tool_error", "status": None, "error": type(exc).__name__}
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
    return {row[0]: row[1] for row in db.rows(statement)}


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
        "settings": SWITCHES | {name: getattr(settings, name) for name in DEFAULTS},
        "serverSeconds": SERVER_SECONDS,
        "promptVersions": {"interpret": PROMPT_VERSION, "generate": GEN_VERSION, "backfill": BACKFILL_VERSION},
        "promptFiles": {path.name: digest(path) for path in prompts},
        "search": {"contract": CONTRACT_VERSION, "policy": POLICY_VERSION, "mapping": rules["mappingVersion"]},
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
    lookup: Callable[[list[str]], dict[str, str]],
    write: Callable[[dict], None],
) -> str:
    """문항을 차례로 돌리고 하나 끝날 때마다 저장한다. 멈춘 이유를 돌려준다(끝까지 갔으면 빈 문자열).

    전송 감시가 멈춘 문항은 결과에 쓰지 않는다(반쯤 돈 결과를 남기지 않는다).
    """
    for item in items:
        before = dict(guard.sent)
        body = build_request(run, item["qid"], item["question"], item["otts"], datetime.now(UTC))
        try:
            row = await run_one(app, settings, body)
        except CapReached:
            return "승인한 전송 횟수에 닿았다"
        except Blocked:
            return "허용하지 않은 주소로 보내려 했다"
        ids = picked(row["response"])
        try:
            found = lookup(ids)
        except Exception as exc:
            row |= {"outcome": "tool_error", "error": f"작품 키 조회 실패: {type(exc).__name__}"}
            found = {}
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
                    "sends": {kind: guard.sent[kind] - before[kind] for kind in guard.sent},
                }
            )
        )
    return ""


def main(argv: list[str] | None = None, *, database: Database | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(description="끝까지 연결한 추천 실행(Gemini 호출은 유료, --dry-run은 무료)")
    parser.add_argument("--data", required=True, help="문항이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="실행 이름. 결과는 <data>/out/<run>에 남는다")
    parser.add_argument("--docker", help="작품 정보를 읽을 DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--only", default="", help="쉼표로 구분한 qid만 실행")
    parser.add_argument(
        "--approve", help="승인한 전송 횟수 상한(해석·임베딩·생성·보충과 재시도를 모두 센다). 예: calls400"
    )
    parser.add_argument("--dry-run", action="store_true", help="아무것도 보내지 않고 준비물과 건수만 확인한다")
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

    # 입력 파일은 한 번씩만 읽는다. 요약의 해시는 실제로 읽어 쓴 내용의 해시다
    hashes: dict[str, str] = {}
    path = inside(data, data / "questions.csv")
    raw, hashes["questions"] = snapshot(path)
    questions = load_questions(path, raw)
    other: list[dict] = []
    path = inside(data, data / OTHER_FILE)
    if path.is_file():  # 없어도 된다. 없으면 추천 문항만 돌린다
        raw, hashes["other"] = snapshot(path)
        other = load_other(path, raw)
    if {q["qid"] for q in questions} & {q["qid"] for q in other}:
        raise SystemExit("두 문항 파일에 같은 문항 번호가 있다")

    db = database or Database(a.docker, a.database, "catalog")
    providers = dict(db.rows("select code, ott_provider_id::text from catalog.ott_providers where is_active"))
    labels = labels_from(db)
    settings = fixed_settings(os.environ.get(KEY_ENV, "") if not a.dry_run else "", os.environ.get(DSN_ENV, ""))
    guard = Guard(cap) if transport is None else Guard(cap, lambda: transport)
    app = prepare(settings, labels, guard)  # 매핑 파일이 맞지 않으면 여기서 멈춘다
    items, broken = plan(questions, other, providers, set(app.state.mapping_rules["activeOttProviderIds"]))
    if a.only:
        wanted = a.only.split(",")
        items = [item for item in items if item["qid"] in wanted]
        broken = [item for item in broken if item["qid"] in wanted]
    if not items and not broken:
        raise SystemExit("실행할 문항이 없다")
    for item in items:  # 요청이 계약에 맞는지 보내기 전에 모두 확인한다
        RagRequest.model_validate(build_request(a.run, item["qid"], item["question"], item["otts"], datetime.now(UTC)))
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

    out.mkdir(parents=True)
    inside(data, out)
    summary = {
        "run": a.run,
        "dryRun": a.dry_run,
        "finished": False,
        "startedAt": datetime.now(UTC).isoformat(),
        "cap": cap,
        "inputs": hashes,
        "counts": counts,
        "broken": broken,
        "fixed": describe(settings, app.state.mapping_rules),
        "searchableContents": int(db.rows("select count(*) from catalog.contents where is_searchable")[0][0]),
    }
    stopped = ""
    if not a.dry_run:
        with open(out / "results.jsonl", "a", encoding="utf-8") as handle:

            def write(row: dict) -> None:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()

            stopped = asyncio.run(run_all(items, a.run, app, settings, guard, lambda ids: keys_of(db, ids), write))
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        outcomes = {name: sum(row["outcome"] == name for row in rows) for name in ("OK", "service_error", "tool_error")}
        summary |= {
            "sent": guard.sent,
            "done": len(rows),
            "outcomes": outcomes,
            "stopped": stopped,
            # 끝까지 갔고 도구 오류가 없을 때만 채점에 쓸 수 있는 실행이다
            "finished": not stopped and len(rows) == len(items) and not outcomes["tool_error"] and not broken,
        }
    summary["finishedAt"] = datetime.now(UTC).isoformat()
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 질문·응답·작품은 화면에 찍지 않는다. 파일에만 남긴다
    shown = dict(counts)
    if not a.dry_run:
        shown |= {"끝난 문항": summary["done"], **summary["outcomes"], "전송": guard.total()}
    print(json.dumps({"run": a.run, "dryRun": a.dry_run, **shown}, ensure_ascii=False))
    if stopped:
        print(f"멈춤: {stopped}")
    print(f"기록: {out}")
    return 0 if (a.dry_run and not broken) or summary["finished"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
