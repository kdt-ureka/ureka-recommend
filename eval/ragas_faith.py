"""추천 이유를 ragas Faithfulness로 채점하고 우리 충실도 판정과 맞춰 본다(이슈 #112). **LLM 호출은 유료다.**

끝까지 실행한 결과(`eval.e2e_run`)의 추천 이유 하나마다 ragas가 두 번 묻는다: 이유를 주장으로 나누고, 주장마다 작품
정보에 근거가 있는지 판정한다. 점수는 근거가 있는 주장의 비율(0~1)이다.

- 대상과 작품 정보는 추천 이유 판정(`eval.reason_judge`)과 같다: 추천 문항에서 AI가 쓴 추천 이유, 판정자에게 보여 주는
  것과 같은 작품 카드. 그래서 추천을 같은 `id`로 찾고, 우리 판정(`supported`)과 추천별로 맞춰 볼 수 있다
- 우리 판정의 "모든 사실 주장이 뒷받침됨"에 맞추어 ragas 점수가 1.0인 것을 "근거 있음"으로 본다
- 판단 지표는 우리 판정이다. 이 값은 표준 지표와 어디서 다른지를 보는 대조 자료다

채점 모델은 Gemini다. Google의 OpenAI 호환 주소에 `openai` 클라이언트로 붙고, 주소는 코드에 고정한다. ragas가 몇 번
부를지는 우리가 정하지 못하므로, 실제로 나가는 HTTP 요청을 세어 승인한 횟수에 닿으면 보내지 않는다. 클라이언트의 자동
재시도는 끈다. 키는 환경 변수 `GEMINI_API_KEY`로만 받는다.
"""

import argparse
import asyncio
import csv
import json
import math
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from eval.e2e_run import OTHER_FILE, load_other
from eval.e2e_score import load_run, refuse
from eval.judge import APPROVAL, KEY_ENV, append, lock, writable
from eval.ragas_eval import INSTALL_HINT, TRACK_ENV
from eval.reason_judge import RECORD_FILE as JUDGED_FILE
from eval.reason_judge import load_cards, reason_ids, reason_items
from eval.reason_judge import load_record as load_judged
from eval.search_eval import (
    RUN_NAME,
    Database,
    data_folder,
    digest,
    inside,
    invalid,
    load_questions,
    read_rows,
    snapshot,
    strict_json,
)

HOST = "generativelanguage.googleapis.com"
ENDPOINT = f"https://{HOST}/v1beta/openai/"
RECORD_FILE = "ragas_faithfulness.csv"
META_FILE = "ragas_faithfulness.meta.json"
LOCK_FILE = "ragas_faithfulness.csv.lock"
COLUMNS = ("id", "qid", "content_key", "score", "statements", "faithful")
CALLS_PER_REASON = 2  # 주장 나누기 + 주장별 판정
BATCH = 10  # 이만큼 채점할 때마다 기록에 더한다
STOP_AFTER = 3  # 연달아 이만큼 실패하면 멈춘다(같은 오류로 승인 횟수를 다 쓰지 않게)
REFUSED = frozenset({400, 401, 403, 404})  # 다시 보내도 같은 응답(키·모델·요청 형식)

# (질문, 추천 이유, 작품 카드) → {"score": 0~1 또는 NaN, "statements": [{"statement", "verdict", "reason"}]}
Score = Callable[[str, str, str], Awaitable[dict]]


class Meter:
    """채점 모델로 나가는 HTTP 요청을 센다. 승인한 횟수에 닿은 뒤의 요청과 Google 밖으로 가는 요청은 보내지 않는다."""

    def __init__(self, cap: int):
        self.cap, self.sent, self.blocked, self.refused = cap, 0, "", 0

    async def before(self, request: httpx.Request) -> None:
        if request.url.scheme != "https" or request.url.host != HOST:
            self.blocked = "채점 요청이 정해 둔 주소 밖으로 나가려 했다"
        elif self.sent >= self.cap:
            self.blocked = "승인한 전송 횟수에 닿았다"
        if self.blocked:
            raise httpx.RequestError(self.blocked, request=request)  # 이 요청은 나가지 않는다
        self.sent += 1

    async def after(self, response: httpx.Response) -> None:
        if response.status_code in REFUSED:
            self.refused = response.status_code


def ragas_scorer(key: str, model: str, cap: int, transport: httpx.AsyncBaseTransport | None = None):
    """ragas Faithfulness로 채점하는 함수, 요청 계수기, ragas 버전. 불러오기 전에 사용 통계 전송을 끈다."""
    os.environ[TRACK_ENV] = "true"
    try:
        import ragas
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
    except ImportError:
        raise SystemExit(INSTALL_HINT) from None
    meter = Meter(cap)
    hooks = {"request": [meter.before], "response": [meter.after]}
    http = httpx.AsyncClient(transport=transport, event_hooks=hooks, timeout=60)
    client = AsyncOpenAI(api_key=key, base_url=ENDPOINT, max_retries=0, http_client=http)
    llm = llm_factory(model, provider="openai", client=client, temperature=0)
    metric = Faithfulness(llm=llm)
    answers: list = []
    ask = llm.agenerate

    async def recording(prompt, response_model):
        answer = await ask(prompt, response_model)
        answers.append(answer)
        return answer

    llm.agenerate = recording  # 주장별 판정을 남기려고 ragas가 받은 답을 함께 적어 둔다

    async def score(question: str, reason: str, shown: str) -> dict:
        answers.clear()
        result = await metric.ascore(user_input=question, response=reason, retrieved_contexts=[shown])
        verdicts = getattr(answers[-1], "statements", []) if len(answers) == CALLS_PER_REASON else []
        return {
            "score": float(result.value),
            "statements": [
                {"statement": v.statement, "verdict": int(bool(v.verdict)), "reason": v.reason} for v in verdicts
            ],
        }

    return score, meter, ragas.__version__


def load_record(path: Path, raw: bytes | None = None) -> dict[str, dict]:
    """ragas 채점 기록. id → {score, statements, faithful}. 주장이 없어 점수가 없는 것은 score가 None이다."""
    scored: dict[str, dict] = {}
    for line, row in read_rows(path, path.name, COLUMNS, raw):
        if not row["id"] or row["id"] in scored:
            raise invalid(path.name, line, "id가 비었거나 같은 채점이 두 번 있다")
        try:
            total, faithful = int(row["statements"]), int(row["faithful"])
            value = float(row["score"]) if row["score"] else None
        except ValueError:
            raise invalid(path.name, line, "점수나 주장 수가 숫자가 아니다") from None
        if not 0 <= faithful <= total or (value is None) != (total == 0):
            raise invalid(path.name, line, "주장 수와 점수가 맞지 않는다")
        if value is not None and not (math.isfinite(value) and 0 <= value <= 1):
            raise invalid(path.name, line, "점수가 0~1이 아니다")
        scored[row["id"]] = {"score": value, "statements": total, "faithful": faithful}
    return scored


def as_row(item: tuple, answer: dict) -> tuple | None:
    """채점 결과를 기록 한 줄로. 점수와 주장별 판정이 서로 맞지 않으면 None이다(기록하지 않는다)."""
    value, statements = answer["score"], answer["statements"]
    faithful = sum(s["verdict"] for s in statements)
    if isinstance(value, float) and math.isnan(value):
        return (*item[:3], "", 0, 0) if not statements else None
    if not statements or not isinstance(value, float) or abs(value - faithful / len(statements)) > 1e-9:
        return None
    return (*item[:3], repr(value), len(statements), faithful)


async def run_items(
    items: list[tuple],
    questions: dict[str, dict],
    score: Score,
    meter: Meter,
    save: Callable[[list[tuple]], None],
    log: Callable[[dict], None],
) -> tuple[int, str]:
    """하나씩 채점하고 묶음마다 저장한다. (끝내 채점하지 못한 수, 멈춘 이유)를 돌려준다."""
    waiting: list[tuple] = []
    left, stopped, failures = 0, "", 0
    for index, item in enumerate(items):
        if stopped:
            left += 1
            continue
        key, qid, _, reason, shown = item
        before, row, error = meter.sent, None, ""
        try:
            answer = await score(questions[qid]["question"], reason, shown)
            row = as_row(item, answer)
        except Exception as exc:  # ragas·클라이언트가 감싸 올리는 예외가 여러 가지라 종류만 적고 계속한다
            error, answer = type(exc).__name__, {"statements": []}
        if meter.blocked:
            stopped = meter.blocked
        elif meter.refused:
            stopped = f"모델이 요청을 거절했다(HTTP {meter.refused})"
        # 주장과 판정 사유는 데이터 폴더의 기록에만 남긴다(화면에는 찍지 않는다)
        entry = {"index": index, "id": key, "qid": qid, "scored": row is not None, "sent": meter.sent - before}
        log(entry | {"error": error, "statements": answer["statements"]})
        if row is None:
            left += 1
            failures += 1
            if not stopped and failures >= STOP_AFTER:
                stopped = f"연달아 {STOP_AFTER}번 채점하지 못했다"
        else:
            failures = 0
            waiting.append(row)
        if len(waiting) >= BATCH:
            save(waiting)
            waiting = []
    save(waiting)
    return left, stopped


def compare(items: list[tuple], scored: dict[str, dict], judged: dict[str, dict]) -> tuple[list[dict], dict]:
    """추천별로 ragas 점수와 우리 판정을 나란히 적고, 둘 다 있는 추천의 일치를 센다.

    ragas가 "근거 있음"인 것은 점수가 1.0인 것(주장이 모두 뒷받침됨)이다. 주장이 하나도 없어 점수가 없는 추천과 우리
    판정이 없는 추천은 일치율의 분모에서 빼고 그 수를 따로 적는다.
    """
    rows = []
    for key, qid, content_key, _, _ in items:
        got, ours = scored.get(key), judged.get(key)
        value = got["score"] if got else None
        ragas_ok = None if value is None else value == 1.0
        ours_ok = ours["supported"] if ours else None
        rows.append(
            {
                "id": key,
                "qid": qid,
                "content_key": content_key,
                "ragas 점수": value,
                "주장 수": got["statements"] if got else None,
                "근거 있는 주장": got["faithful"] if got else None,
                "ragas 근거 있음": ragas_ok,
                "우리 판정(supported)": ours_ok,
                "일치": None if ragas_ok is None or ours_ok is None else ragas_ok == ours_ok,
            }
        )
    both = [row for row in rows if row["일치"] is not None]
    values = [row["ragas 점수"] for row in rows if row["ragas 점수"] is not None]

    def cell(ragas_ok: bool, ours_ok: bool) -> int:
        return sum(row["ragas 근거 있음"] is ragas_ok and row["우리 판정(supported)"] is ours_ok for row in both)

    stats = {
        "추천 이유": len(rows),
        "ragas 채점": len(values),
        "채점 안 됨": sum(row["id"] not in scored for row in rows),
        "주장 없음": sum(row["id"] in scored and row["ragas 점수"] is None for row in rows),
        "우리 판정 없음": sum(row["우리 판정(supported)"] is None for row in rows),
        "ragas 평균": round(sum(values) / len(values), 4) if values else None,
        "ragas 1.0 비율": round(sum(value == 1.0 for value in values) / len(values), 4) if values else None,
        "우리 충실도(같은 추천)": round(sum(row["우리 판정(supported)"] for row in both) / len(both), 4)
        if both
        else None,
        "비교한 추천": len(both),
        "일치": sum(row["일치"] for row in both),
        "일치율": round(sum(row["일치"] for row in both) / len(both), 4) if both else None,
        "표": {
            "둘 다 근거 있음": cell(True, True),
            "ragas만 근거 없음": cell(False, True),
            "우리만 근거 없음": cell(True, False),
            "둘 다 근거 없음": cell(False, False),
        },
    }
    return rows, stats


def check_meta(meta: Path, record: Path, now: dict) -> bool:
    """채점 기록이 이번 실행과 같은 기준(모델, ragas 버전, 주소, 문항 파일)인지 본다. 새로 써야 하면 True다."""
    if not meta.is_file():
        if record.is_file():
            raise SystemExit(f"채점 기록은 있는데 기준 파일({META_FILE})이 없어 어떤 기준의 기록인지 알 수 없다")
        return True
    try:
        saved = strict_json(meta.read_text(encoding="utf-8"))
    except ValueError:
        raise invalid(meta.name, None, "JSON이 아니거나 같은 키가 두 번 있다") from None
    if saved != now:
        differs = sorted(key for key in set(saved) | set(now) if saved.get(key) != now.get(key))
        raise SystemExit(f"채점 기록의 기준이 이번 실행과 다르다({differs}). 한 기록에 섞지 않는다")
    return False


def main(argv: list[str] | None = None, *, database: Database | None = None, transport=None, scorer=None) -> int:
    parser = argparse.ArgumentParser(description="추천 이유의 ragas Faithfulness(LLM 호출은 유료, --dry-run은 무료)")
    parser.add_argument("--data", required=True, help="문항·실행 결과·판정 기록이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="이 채점의 이름. 기록은 <data>/out/<run>에 남는다")
    parser.add_argument("--e2e-run", required=True, help="추천 이유를 채점할 실행 이름(eval.e2e_run의 --run)")
    parser.add_argument("--docker", help="DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--model", default="gemini-3.1-flash-lite", help="채점 모델(추천 이유 판정과 같은 모델이 기본)")
    parser.add_argument("--limit", type=int, help="아직 채점하지 않은 추천 중 앞의 N개만(한 건 확인용)")
    parser.add_argument("--approve", help="승인한 전송 횟수 상한. 예: calls420")
    parser.add_argument("--dry-run", action="store_true", help="전송 없이 건수만 센다. 채점 기록을 바꾸지 않는다")
    a = parser.parse_args(argv)

    if not RUN_NAME.fullmatch(a.run) or not RUN_NAME.fullmatch(a.e2e_run):
        raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    if a.limit is not None and a.limit < 1:
        raise SystemExit("--limit은 1 이상")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    record = inside(data, data / RECORD_FILE)
    paths = {"questions": inside(data, data / "questions.csv"), "other": inside(data, data / OTHER_FILE)}
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"입력 파일이 없다({name}): {path}")
    cap = 0
    if not a.dry_run:
        approved = APPROVAL.fullmatch(a.approve or "")
        if not approved:
            raise SystemExit(
                "유료 호출이다. --approve calls<N>으로 승인한 전송 횟수를 주거나 --dry-run으로 건수만 센다"
            )
        cap = int(approved.group(1))
        if scorer is None and not os.environ.get(KEY_ENV):
            raise SystemExit(f"환경 변수 {KEY_ENV}가 없다")

    guard = lock(inside(data, record.with_name(LOCK_FILE)))  # 채점 기록은 한 번에 한 실행만 쓴다
    try:
        return run(a, data, out, record, paths, cap, database, transport, scorer)
    finally:
        os.close(guard)


def run(a, data: Path, out: Path, record: Path, paths: dict, cap: int, database, transport, scorer) -> int:
    hashes: dict[str, str] = {}
    raw, hashes["questions"] = snapshot(paths["questions"])
    questions = {q["qid"]: q for q in load_questions(paths["questions"], raw)}
    raw, hashes["other"] = snapshot(paths["other"])
    others = {q["qid"]: q for q in load_other(paths["other"], raw)}
    sets = {qid: "rec" for qid in questions} | {qid: "other" for qid in others}
    source = load_run(data, a.e2e_run, hashes, sets)

    writable(record, COLUMNS)
    scored, before = {}, None
    if record.is_file():
        raw, before = snapshot(record)
        scored = load_record(record, raw)
    judged, judged_sha = {}, None
    judged_path = inside(data, data / JUDGED_FILE)
    if judged_path.is_file():  # 없어도 채점은 된다. 없으면 맞춰 볼 우리 판정이 없을 뿐이다
        raw, judged_sha = snapshot(judged_path)
        judged = load_judged(judged_path, raw)

    try:
        cards = load_cards(database or Database(a.docker, a.database, "catalog"), reason_ids(source["rows"], questions))
    except SystemExit:
        raise
    except Exception as exc:
        raise refuse(f"DB에서 작품 속성을 읽지 못했다: {type(exc).__name__}") from None
    items, broken = reason_items(source["rows"], questions, cards)
    todo = [item for item in items if item[0] not in scored][: a.limit]
    counts = {
        "추천 이유": len(items),
        "이미 채점": sum(item[0] in scored for item in items),
        "채점할 이유": len(todo),
        "작품 정보를 만들지 못함": len(broken),
        "우리 판정 없음": sum(item[0] not in judged for item in items),
        "LLM 호출(최초 시도)": len(todo) * CALLS_PER_REASON,
    }
    if not a.dry_run and len(todo) * CALLS_PER_REASON > cap:
        raise SystemExit(f"승인한 전송 횟수({cap})가 필요한 최초 시도({len(todo) * CALLS_PER_REASON})보다 적다")

    summary = {
        "run": a.run,
        "dryRun": a.dry_run,
        "e2eRun": a.e2e_run,
        "cap": cap,
        "inputs": hashes | {"e2e": source["sha"], "judged": judged_sha},
        "recordBefore": before,
        "script": digest(Path(__file__)),
        "counts": counts,
        "broken": broken,  # 문항 번호·작품 키·오류 종류만(질문과 추천 이유는 싣지 않는다)
    }
    left, stopped = len(todo), ""
    if a.dry_run:
        out.mkdir(parents=True)
        inside(data, out)
    else:
        if scorer is None:
            scorer = ragas_scorer(os.environ[KEY_ENV], a.model, cap, transport)
        score, meter, version = scorer
        now = {"model": a.model, "ragas": version, "endpoint": ENDPOINT, "questions": hashes["questions"]}
        meta = inside(data, record.with_name(META_FILE))
        fresh = check_meta(meta, record, now)
        out.mkdir(parents=True)
        inside(data, out)
        if fresh and todo:
            meta.write_text(json.dumps(now, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with open(out / "calls.jsonl", "a", encoding="utf-8") as handle:

            def log(entry: dict) -> None:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                handle.flush()

            def save(rows: list[tuple]) -> None:
                append(record, rows, COLUMNS)

            left, stopped = asyncio.run(run_items(todo, questions, score, meter, save, log))
        scored = load_record(record) if record.is_file() else {}
        summary |= {"standard": now, "sent": meter.sent}
        summary["recordAfter"] = snapshot(record)[1] if record.is_file() else None

    rows, stats = compare(items, scored, judged)
    with open(out / "comparison.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)
    summary |= {"left": left, "stopped": stopped, "comparison": stats}
    summary["note"] = "ragas 1.0을 근거 있음으로 보고 우리 판정(supported)과 맞춘 대조 자료다. 판단 지표가 아니다"
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 질문·추천 이유·점수는 화면에 찍지 않는다. 건수만 찍는다
    shown = {"run": a.run, "dryRun": a.dry_run, **counts}
    if not a.dry_run:
        shown |= {"전송": summary["sent"], "남은 이유": left}
    print(json.dumps(shown, ensure_ascii=False))
    if stopped:
        print(f"멈춤: {stopped}")
    print(f"기록: {out}")
    return 0 if a.dry_run or (not stopped and not left and not broken) else 1


if __name__ == "__main__":
    raise SystemExit(main())
