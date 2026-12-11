"""후속 요청 끝까지 연결 평가의 실행 도구(이슈 #107).

떠 있는 로컬 통합 환경(ureka-local)에 **chat 경유로 대화를 차례로** 보낸다. 대화마다 시험 회원을 새로 만들고
(인증 메일은 Mailpit에서 읽는다) 온보딩(장르 3개·OTT)을 한 뒤 턴을 보낸다. 턴마다 SSE 응답과 chat의 추천 실행 기록
(해석·실행 시간)을 결과 파일에 남긴다. 채점하지 않는다(eval/fe_score.py).

- recommend·chat의 스위치는 이 도구가 바꾸지 않는다. 띄운 환경의 설정이 곧 평가 조건이다(결과에 남긴다)
- 해석·임베딩·고르기·보충과 페르소나 생성이 Gemini를 부르므로 유료다. `--approve turns<N>`으로 승인한 턴 수를
  넘기지 않는다. `--dry-run`은 아무것도 보내지 않고 준비물과 턴 수만 확인한다
- DB는 비밀번호 없이 컨테이너 안에서 읽는다(`--docker`, `docker exec ... psql`)
- 문항·결과는 저장소 밖 데이터 폴더에만 둔다(eval/README.md). 화면에는 수와 대화 번호만 찍는다
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

from eval.search_eval import data_folder, digest, inside

DATASET = "dataset-fe.jsonl"
GROUPS = {
    "genre-change": 4,
    "release": 4,
    "exclude-add": 5,
    "exclude-switch": 2,
    "include-to-exclude": 2,
    "value-change": 2,
    "media-change": 2,
    "country-release": 3,
    "again-restart": 3,
    "after-notice": 3,
}
APPROVE = re.compile(r"turns(\d+)")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
SETTINGS_PROBE = (
    "from app.config import Settings; s = Settings(); import json; print(json.dumps({k: getattr(s, k) for k in ("
    "'mock_mode', 'search_enabled', 'search_function', 'followup_marks_enabled', 'exclusion_filters_enabled', "
    "'reference_title_search_enabled', 'condition_notice_enabled', 'condition_limit_notice_enabled', "
    "'backfill_min_remaining_seconds')}))"
)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Endpoints:
    def __init__(self, host: str, auth: int, chat: int, content: int, mailpit: int) -> None:
        self.auth = f"http://{host}:{auth}/api/auth/v1"
        self.chat = f"http://{host}:{chat}/api/chat/v1"
        self.content = f"http://{host}:{content}/api/content/v1"
        self.mailpit = f"http://{host}:{mailpit}"


def call(base: str, method: str, path: str, body: dict | None = None, token: str | None = None, idem: bool = False):
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if idem:
        headers["Idempotency-Key"] = str(uuid.uuid4())
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with opener.open(request, timeout=60) as response:
            text = response.read().decode()
            return response.status, json.loads(text) if text else None
    except urllib.error.HTTPError as error:
        text = error.read().decode()
        try:
            return error.code, json.loads(text)
        except ValueError:
            return error.code, None


# ---------------------------------------------------------------- 문항


def parse_approve(value: str) -> int:
    match = APPROVE.fullmatch(value or "")
    if not match or int(match.group(1)) <= 0:
        raise SystemExit("--approve는 turns<N> 모양이어야 한다(예: turns80)")
    return int(match.group(1))


def load_dataset(path: Path, only: set[str]) -> list[dict]:
    """대화 목록. 형식은 eval/README.md의 "후속 요청 끝까지 연결 평가". 어긋나면 내용 없이 대화 번호와 사유만 알린다."""
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise SystemExit(f"{DATASET} {line_no}행: JSON이 아니다") from None
        cid = row.get("cid")
        turns = row.get("turns")
        onboarding = row.get("onboarding") or {}
        if not (isinstance(cid, str) and re.fullmatch(r"FE-\d{3}", cid)):
            raise SystemExit(f"{DATASET} {line_no}행: cid 형식")
        if row.get("group") not in GROUPS:
            raise SystemExit(f"{cid}: group 이름")
        if not (isinstance(turns, list) and 2 <= len(turns) <= 3):
            raise SystemExit(f"{cid}: turns는 2~3개")
        if not all(isinstance(t, dict) and isinstance(t.get("text"), str) and t["text"].strip() for t in turns):
            raise SystemExit(f"{cid}: 턴 문장이 비었다")
        if not (isinstance(onboarding.get("genres"), list) and len(onboarding["genres"]) == 3):
            raise SystemExit(f"{cid}: 온보딩 장르는 3개")
        if not isinstance(onboarding.get("otts"), list):
            raise SystemExit(f"{cid}: 온보딩 OTT 목록")
        rows.append(row)
    ids = [row["cid"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{DATASET}: cid가 겹친다")
    if only:
        missing = only - set(ids)
        if missing:
            raise SystemExit(f"--only에 없는 대화: {', '.join(sorted(missing))}")
        rows = [row for row in rows if row["cid"] in only]
    return rows


def resolve_onboarding(row: dict, catalogs: dict) -> tuple[list[str], list[str]]:
    """선택지 이름을 ID로 바꾼다. 같은 이름이 여럿이면 화면 순서의 첫 것(화면에서 먼저 보이는 것)을 쓴다."""
    genres: dict[str, str] = {}
    for genre in catalogs.get("genres", []):
        genres.setdefault(genre["label"], genre["id"])
    otts = {ott["label"]: ott["ottProviderId"] for ott in catalogs.get("otts", [])}
    want_genres, want_otts = row["onboarding"]["genres"], row["onboarding"]["otts"]
    missing = [name for name in want_genres if name not in genres] + [name for name in want_otts if name not in otts]
    if missing:
        raise SystemExit(f"{row['cid']}: 지금 선택지에 없는 이름 {len(missing)}개")
    return [genres[name] for name in want_genres], [otts[name] for name in want_otts]


# ---------------------------------------------------------------- 회원·대화


def mail_code(endpoints: Endpoints, email: str) -> str:
    query = urllib.parse.quote("to:" + email)
    for _ in range(60):
        with opener.open(f"{endpoints.mailpit}/api/v1/search?query={query}", timeout=5) as response:
            messages = json.load(response).get("messages", [])
        if messages:
            with opener.open(f"{endpoints.mailpit}/api/v1/message/{messages[0]['ID']}", timeout=5) as response:
                found = re.search(r"\b\d{6}\b", json.load(response).get("Text", ""))
            if found:
                return found.group()
        time.sleep(0.5)
    raise RuntimeError("인증 메일이 오지 않았다")


def signup(endpoints: Endpoints, stamp: str) -> str:
    email = f"fe{stamp}@example.com"
    status, body = call(endpoints.auth, "POST", "/email-verifications", {"email": email})
    if status != 202:
        raise RuntimeError(f"인증 요청 {status}")
    verification = body["data"]["verificationId"]
    status, body = call(
        endpoints.auth,
        "POST",
        f"/email-verifications/{verification}/confirmation",
        {"code": mail_code(endpoints, email)},
    )
    if status != 200:
        raise RuntimeError(f"인증 확인 {status}")
    proof = body["data"]["emailVerificationToken"]
    _, terms = call(endpoints.auth, "GET", "/terms")
    agreements = [{"termId": t["termId"], "agreed": True} for t in terms["data"]["items"] if t["required"]]
    status, body = call(
        endpoints.auth,
        "POST",
        "/users",
        {
            "username": f"fe{stamp}",
            "email": email,
            "password": "abcde12345",  # 로컬 시험 회원(flow.py와 같은 규칙)
            "nickname": f"fe{stamp[:6]}",
            "emailVerificationToken": proof,
            "agreements": agreements,
        },
    )
    if status != 201:
        raise RuntimeError(f"가입 {status}")
    return body["data"]["accessToken"]


def parse_sse(lines) -> list[tuple[str, dict]]:
    """SSE 줄을 (이벤트 이름, 데이터)로 읽는다. done·error에서 멈춘다."""
    events, name = [], None
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
            if name in ("done", "error"):
                break
    return events


def send_turn(endpoints: Endpoints, token: str, text: str, conversation: str | None) -> tuple[float, list]:
    body = json.dumps({"text": text, "conversationId": conversation}).encode()
    request = urllib.request.Request(
        endpoints.chat + "/conversations/chat-requests",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": str(uuid.uuid4()),
            "Accept": "text/event-stream",
        },
    )
    started = time.monotonic()
    try:
        with opener.open(request, timeout=90) as response:
            events = parse_sse(response)
    except urllib.error.HTTPError as error:
        events = [("http_error", {"status": error.code})]
    except (urllib.error.URLError, TimeoutError) as error:
        events = [("transport_error", {"reason": type(error).__name__})]
    return round(time.monotonic() - started, 2), events


# ---------------------------------------------------------------- DB(컨테이너 안에서 읽기)


def psql(container: str, database: str, query: str) -> list[dict]:
    done = subprocess.run(
        ["docker", "exec", container, "psql", "-U", "ureka", "-d", database, "-At", "-c", query],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{database} 조회 실패")
    return [json.loads(line) for line in done.stdout.splitlines() if line.strip()]


def run_record(container: str, chat_request_id: str) -> dict | None:
    """chat이 남긴 추천 실행 기록(해석·실행 시간·안내). 추천을 부르지 않은 턴이면 None."""
    if not re.fullmatch(r"[0-9a-f-]{36}", chat_request_id or ""):
        return None
    rows = psql(
        container,
        "chat_db",
        "SELECT row_to_json(r) FROM (SELECT status, result_count, notice, execution_versions, "
        "input_snapshot->'previousInterpretation' AS previous FROM chat.recommendation_runs "
        f"WHERE chat_request_id = '{chat_request_id}' ORDER BY created_at DESC LIMIT 1) r",
    )
    if rows:
        return rows[0]
    # 안내(CONDITION_NOTICE 등) 턴은 recommendation_runs를 만들지 않는다. 답변 메시지에 실행 정보가 있다.
    rows = psql(
        container,
        "chat_db",
        "SELECT row_to_json(r) FROM (SELECT q.status, 0 AS result_count, "
        "CASE WHEN m.payload->'executionVersions'->>'messageCode' IS NULL THEN NULL "
        "ELSE jsonb_build_object('code', m.payload->'executionVersions'->>'messageCode') END AS notice, "
        "m.payload->'executionVersions' AS execution_versions, "
        "q.input_snapshot->'previousInterpretation' AS previous FROM chat.chat_requests q "
        "JOIN chat.messages m ON m.message_id = q.assistant_message_id "
        f"WHERE q.chat_request_id = '{chat_request_id}' AND m.payload ? 'executionVersions') r",
    )
    return rows[0] if rows else None


def recommend_settings(container: str) -> dict:
    done = subprocess.run(
        ["docker", "exec", container, "python", "-c", SETTINGS_PROBE], capture_output=True, text=True, timeout=60
    )
    if done.returncode != 0:
        raise SystemExit("recommend 설정을 읽지 못했다(컨테이너 이름 확인)")
    return json.loads(done.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- 실행


def turn_result(row: dict, index: int, secs: float, events: list, record: dict | None) -> dict:
    result = next((data for name, data in events if name == "result"), None) or {}
    recommendation = result.get("recommendation") or {}
    items = recommendation.get("items") or []
    error = next((data for name, data in events if name in ("error", "http_error", "transport_error")), None)
    versions = ((record or {}).get("execution_versions") or {}).get("recommend") or {}
    interpretation = ((record or {}).get("execution_versions") or {}).get("interpretation")
    return {
        "cid": row["cid"],
        "group": row["group"],
        "turn": index,
        "seconds": secs,
        "error": {"code": error.get("code") or error.get("status") or error.get("reason")} if error else None,
        "contentIds": [((item.get("content") or {}).get("contentId")) for item in items],
        "shortage": recommendation.get("shortage"),
        "responseType": ((record or {}).get("execution_versions") or {}).get("responseType"),
        "interpretation": interpretation,
        "promptVersions": versions.get("promptVersions"),
        "execution": versions.get("execution"),
        "notice": (record or {}).get("notice"),
        "hadPrevious": bool((record or {}).get("previous")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="후속 요청 끝까지 연결 평가 실행(chat 경유, 유료. --dry-run은 무료)")
    parser.add_argument("--data", required=True, help=f"{DATASET}가 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="실행 이름. 결과는 <data>/out/<run>에 남는다")
    parser.add_argument("--approve", default="", help="보낼 턴 수 상한, 예: turns80")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", default="", help="쉼표로 구분한 cid만")
    parser.add_argument("--docker", default="ureka-postgres-1", help="DB 컨테이너")
    parser.add_argument("--recommend-container", default="ureka-ureka-recommend-1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--ports", default="8081,8082,8083,18025", help="auth,chat,content,mailpit")
    a = parser.parse_args()

    if not RUN_NAME.fullmatch(a.run):
        raise SystemExit("실행 이름은 영문·숫자·.-_만(경로 불가)")
    data = data_folder(Path(a.data))
    dataset = inside(data, data / DATASET)
    only = {item.strip() for item in a.only.split(",") if item.strip()}
    rows = load_dataset(dataset, only)
    turns = sum(len(row["turns"]) for row in rows)
    print(f"대화 {len(rows)}개, 턴 {turns}개")
    if a.dry_run:
        return
    limit = parse_approve(a.approve)
    if turns > limit:
        raise SystemExit(f"턴 {turns}개가 승인한 {limit}개를 넘는다. 보내지 않았다")
    out = data / "out" / a.run
    if out.exists():
        raise SystemExit("같은 이름의 실행 결과가 이미 있다")
    auth, chat, content, mailpit = (int(p) for p in a.ports.split(","))
    endpoints = Endpoints(a.host, auth, chat, content, mailpit)
    switches = recommend_settings(a.recommend_container)
    status, catalogs = call(endpoints.content, "GET", "/catalogs")
    if status != 200:
        raise SystemExit("content 선택지를 읽지 못했다")
    catalogs = catalogs["data"]
    for row in rows:
        resolve_onboarding(row, catalogs)  # 보내기 전에 모든 이름을 확인한다
    out.mkdir(parents=True)  # 확인을 모두 통과한 뒤에 만든다(멈춘 실행이 빈 폴더를 남기지 않게)
    out = inside(data, out)
    summary = {
        "run": a.run,
        "startedAt": datetime.now(UTC).isoformat(),
        "dataset": digest(dataset),
        "recommendSettings": switches,
        "conversations": len(rows),
        "turns": turns,
        "sent": 0,
        "errors": 0,
    }
    with (out / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            genre_ids, ott_ids = resolve_onboarding(row, catalogs)
            stamp = uuid.uuid4().hex[:8]  # 아이디 길이 제한 안에서 겹치지 않게
            try:
                token = signup(endpoints, stamp)
                status, _ = call(
                    endpoints.chat, "POST", "/personas", {"genreIds": genre_ids, "ottProviderIds": ott_ids}, token, True
                )
                if status not in (200, 201):
                    raise RuntimeError(f"페르소나 {status}")
            except (RuntimeError, urllib.error.URLError) as error:
                print(f"{row['cid']}: 준비 실패({error}), 건너뜀", flush=True)
                handle.write(json.dumps({"cid": row["cid"], "setupError": str(error)}, ensure_ascii=False) + "\n")
                continue
            conversation = None
            for index, turn in enumerate(row["turns"], 1):
                secs, events = send_turn(endpoints, token, turn["text"], conversation)
                summary["sent"] += 1
                accepted = next((data for name, data in events if name == "accepted"), {})
                conversation = accepted.get("conversationId", conversation)
                record = run_record(a.docker, accepted.get("chatRequestId", ""))
                line = turn_result(row, index, secs, events, record)
                summary["errors"] += line["error"] is not None
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
                handle.flush()
            print(f"{row['cid']} 끝", flush=True)
    summary["finishedAt"] = datetime.now(UTC).isoformat()
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"보낸 턴 {summary['sent']}개, 오류 {summary['errors']}개 → {out}")


if __name__ == "__main__":
    sys.exit(main())
