"""추천 이유 판정. 끝까지 실행한 결과(`eval.e2e_run`)의 추천 이유를 LLM에 물어 판정 기록에 더한다.

추천 하나마다 한 번 묻는다(평가 v4의 이유 검수와 같음). 묻는 것은 네 가지다.

- supported: 추천 이유의 사실 주장이 모두 작품 정보로 뒷받침되는가 → 충실도
- spoiler: 결말·반전 등을 드러내는가 → 스포일러
- evidence_ok: 근거로 적은 항목이 추천 이유에 실제로 쓰였는가 → 출처 근거율
- connects_to_request: 사용자 요청과 작품의 특징을 연결해 설명하는가(참고)

대상은 추천 문항에서 AI가 쓴 추천 이유다. 대체 추천의 고정 문구는 뺀다(평가 v4와 같음).
검수 기준과 프롬프트 틀은 저장소에 두지 않고 데이터 폴더의 `reason_rubric.json`에서 읽는다.
채점은 하지 않는다. 판정 기록을 읽어 세 지표를 내는 것은 채점 도구(`eval.e2e_score`)다.
"""

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from app.candidates import Candidate
from app.generate import card
from eval.e2e_run import OTHER_FILE, load_other
from eval.e2e_score import load_run, recommended, refuse
from eval.judge import (
    APPROVAL,
    CURRENT_DOCUMENT,
    KEY_ENV,
    PLACEHOLDER,
    CapReached,
    Gemini,
    Refused,
    append,
    check_standard,
    lock,
    standard,
    writable,
)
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

RUBRIC_FILE = "reason_rubric.json"
RECORD_FILE = "reason_judgments.csv"
META_FILE = "reason_judgments.meta.json"
LOCK_FILE = "reason_judgments.csv.lock"
COLUMNS = ("id", "qid", "content_key", "supported", "spoiler", "connects_to_request", "evidence_ok", "note")
VERDICTS = ("supported", "spoiler", "connects_to_request", "evidence_ok")
PLACEHOLDERS = frozenset({"question", "card", "reason", "evidence"})
MAX_OUTPUT = 250  # 평가 v4의 이유 검수와 같은 출력 상한
BATCH = 10  # 이만큼 판정할 때마다 기록에 더한다
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "supported": {"type": "BOOLEAN"},
        "unsupported_part": {"type": "STRING"},
        "spoiler": {"type": "BOOLEAN"},
        "connects_to_request": {"type": "BOOLEAN"},
        "evidence_ok": {"type": "BOOLEAN"},
    },
    # 평가 v4는 evidence_ok를 요구하지 않고 빠지면 참으로 봤다. 여기서는 출처 근거율을 실제로 재야 하므로
    # 반드시 받고, 빠진 응답은 판정하지 않은 것으로 남긴다(Codex F-RJ002)
    "required": ["supported", "spoiler", "connects_to_request", "evidence_ok"],
}
# 판정자에게 보여 줄 작품 정보. 서비스의 검색 함수(content V19 `rag.search_contents_v2`)가 후보마다 돌려주는 칸을
# 같은 규칙으로 읽는다: 제목·연도·장르 이름·TV 종류·줄거리·태그·추천 상황·러닝타임·시즌·회차·등급·OTT 이름·출연(전부,
# 출연 순서)·감독(영화)이나 제작자(TV) 한 명. 서비스는 이것으로 후보 카드를 만들어 생성 모델에 보여 준다(Codex F-RJ001).
# 검색 문서는 서비스가 쓰는 것만 붙인다(`judge.CURRENT_DOCUMENT`, Codex F-RJ004)
CARDS = """
select c.content_id::text, jsonb_build_object(
  'content_id', c.content_id::text,
  'content_key', (select x.media_type || ':' || x.external_id::text from catalog.content_external_ids x
                  where x.content_id = c.content_id and x.source = 'tmdb'),
  'media_type', c.media_type,
  'tv_kind', case
      when c.media_type <> 'tv' then null
      when coalesce(t.tv_type in ('Reality', 'Talk Show'), false) or c.content_type = 'VARIETY'
           or g.genre_ids && array[10764, 10767] then 'variety'
      when coalesce(t.tv_type in ('Documentary', 'News'), false) or c.content_type in ('FACTUAL', 'ANIMATION')
           or g.genre_ids && array[99, 10763, 16] then 'other'
      else 'series' end,
  'title', c.title,
  'year', coalesce(extract(year from c.initial_release_date)::integer, c.release_year),
  'genres', to_jsonb(array(select gn.name from catalog.genres gn
                           where gn.genre_id = any (g.genre_ids) order by gn.genre_id)),
  'overview', c.overview,
  'tags', to_jsonb(d.tags),
  'situations', to_jsonb(d.situations),
  'runtime_minutes', m.runtime_minutes,
  'seasons', t.number_of_seasons,
  'episodes', t.number_of_episodes,
  'rating', case c.media_type when 'movie' then m.certification_kr_normalized else t.certification_normalized end,
  'otts', to_jsonb(array(
      select p.name from catalog.content_ott_availability a
      join catalog.ott_providers p on p.ott_provider_id = a.ott_provider_id
      where a.content_id = c.content_id and a.is_available and p.is_active
        and a.region = 'KR' and a.offer_type = 'flatrate'
      order by p.name, p.ott_provider_id)),
  'cast', to_jsonb(array(
      select coalesce(pe.name, pe.original_name) from catalog.content_credits cr
      join catalog.people pe on pe.person_id = cr.person_id
      where cr.content_id = c.content_id and cr.role = 'cast'
      order by cr.billing_order, cr.person_id)),
  'crew', (
      select coalesce(pe.name, pe.original_name) from catalog.content_credits cr
      join catalog.people pe on pe.person_id = cr.person_id
      where cr.content_id = c.content_id
        and cr.role = case c.media_type when 'movie' then 'director' else 'creator' end
      order by cr.person_id limit 1)
)::text
from catalog.contents c
left join catalog.movie_details m on m.content_id = c.content_id
left join catalog.tv_series_details t on t.content_id = c.content_id
cross join lateral (
  select coalesce(array_agg(cg.genre_id order by cg.genre_id), '{}'::integer[]) as genre_ids
  from catalog.content_genres cg where cg.content_id = c.content_id
) g
CURRENT_DOCUMENT
where c.content_id in ({ids});
""".replace("CURRENT_DOCUMENT", CURRENT_DOCUMENT)


def load_rubric(path: Path) -> tuple[dict, str]:
    """검수 기준 파일과 그 SHA-256. 시스템 지시(`system`)와 프롬프트 틀(`template`)이 있어야 한다."""
    raw, sha = snapshot(path)
    try:
        rubric = strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise invalid(path.name, None, "JSON이 아니거나 같은 키가 두 번 있다") from None
    if not isinstance(rubric, dict) or not all(
        isinstance(rubric.get(key), str) and rubric[key].strip() for key in ("system", "template")
    ):
        raise invalid(path.name, None, "system·template이 없거나 비었다")
    found = PLACEHOLDER.findall(rubric["template"])
    if set(found) != PLACEHOLDERS or len(found) != len(PLACEHOLDERS):
        raise invalid(path.name, None, "프롬프트 틀의 자리 표시가 정해진 네 개와 다르다")
    return rubric, sha


def load_cards(db, content_ids: list[str]) -> dict[str, dict]:
    """작품 ID → 검색 함수와 같은 규칙으로 읽은 후보 칸. DB에 없는 작품은 결과에 없다."""
    ids = sorted(set(content_ids))
    if not ids:
        return {}
    if not all(UUID.fullmatch(value) for value in ids):
        raise ValueError("작품 ID 형식이 아니다")
    # 조회문에 중괄호('{}')가 있어 format이 아니라 자리 표시만 바꾼다
    rows = db.rows(CARDS.replace("{ids}", ", ".join(f"'{value}'" for value in ids)))
    if len({row[0] for row in rows}) != len(rows):
        raise SystemExit("한 작품의 작품 정보가 두 줄 이상이라 시작하지 않는다(검색 문서가 겹친다)")
    return {row[0]: json.loads(row[1]) for row in rows}


def work_card(key: str, raw: dict) -> str:
    """판정자에게 보여 줄 작품 정보. 서비스가 생성 모델에 보여 주는 후보 카드와 같은 값·같은 형식이다.

    실행 결과에는 생성 모델이 본 카드가 남지 않는다. 그래서 검색 함수와 같은 규칙으로 DB에서 다시 읽고
    서비스처럼 검사(`Candidate`)한 뒤 출연을 앞의 3명으로 줄여(`app.search_v2`와 같음) 서비스의 카드 함수로
    그린다. 칸의 위치(관련도·유명작)는 판정과 무관해 평가 v4처럼 비워 보여 준다.
    """
    if raw.get("content_key") != key:
        raise ValueError("실행 결과의 작품 키와 DB의 작품 키가 다르다")
    candidate = Candidate(**raw, slot="relevance", score=0.0)
    candidate = candidate.model_copy(update={"cast": candidate.cast[:3]})
    return card(candidate).replace(" | slot: relevance\n", " | slot: -\n", 1)


def identity(qid: str, key: str, reason: str, evidence: list[str], shown: str) -> str:
    """판정 하나를 가리키는 값. 추천 이유·근거 항목·보여 준 작품 정보 중 하나라도 달라지면 다른 판정이다."""
    text = json.dumps([qid, key, reason, evidence, shown], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def reason_ids(rows: dict[str, dict], questions: dict[str, dict]) -> list[str]:
    """판정 대상 추천의 작품 ID(작품 정보를 읽을 목록)."""
    return [
        entry["contentId"]
        for qid, row in rows.items()
        if qid in questions and recommended(row) and row["response"]["aiGenerated"]
        for entry in row["response"]["recommendations"]
    ]


def reason_items(rows: dict[str, dict], questions: dict[str, dict], cards: dict[str, dict]) -> tuple[list, list]:
    """판정할 추천 이유와, 작품 정보를 만들 수 없어 판정하지 못하는 것.

    추천 문항에서 AI가 쓴 추천만 본다. 판정할 것은 (id, qid, 작품 키, 추천 이유, 근거 항목, 작품 카드)다.
    `cards`는 작품 ID → `load_cards`가 읽은 칸이다.
    """
    items, broken = [], []
    for qid, row in rows.items():
        if qid not in questions or not recommended(row) or not row["response"]["aiGenerated"]:
            continue
        for key, entry in zip(row["picks"], row["response"]["recommendations"], strict=True):
            reason, evidence = entry["reason"], list(entry.get("evidence") or [])
            try:
                shown = work_card(key, cards[entry["contentId"]])
            except (KeyError, ValueError, TypeError, ValidationError) as exc:
                broken.append({"qid": qid, "content_key": key, "reason": type(exc).__name__})
                continue
            items.append((identity(qid, key, reason, evidence, shown), qid, key, reason, evidence, shown))
    return items, broken


def build_prompt(rubric: dict, question: str, item: tuple) -> str:
    _, _, _, reason, evidence, shown = item
    values = {"question": question, "card": shown, "reason": reason, "evidence": ", ".join(evidence) or "없음"}
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], rubric["template"])


def verdict(answer: object) -> tuple | None:
    """응답에서 판정 네 개와 메모를 꺼낸다. 형식이 틀리거나 판정이 하나라도 빠지면 None이다(기록하지 않는다).

    평가 v4는 evidence_ok가 빠지면 참으로 봤다. 여기서는 판정하지 않은 것으로 남긴다(SCHEMA의 설명 참고).
    """
    if not isinstance(answer, dict):
        return None
    values = [answer.get(name) for name in VERDICTS]
    note = answer.get("unsupported_part", "")
    if not all(type(value) is bool for value in values) or not isinstance(note, str):
        return None
    return (*(str(value).lower() for value in values), " ".join(note.split())[:300])


def missing_reasons(items: list[tuple], broken: list[dict], record: dict[str, dict]) -> list[dict]:
    """판정이 없는 추천 이유의 목록. 문항 번호·작품 키·판정 id(작품 정보를 만들지 못했으면 빈 값)·까닭."""
    rows = [
        {"qid": item[1], "content_key": item[2], "id": item[0], "why": "판정 없음"}
        for item in items
        if item[0] not in record
    ]
    rows += [
        {"qid": b["qid"], "content_key": b["content_key"], "id": "", "why": f"작품 정보를 만들지 못함({b['reason']})"}
        for b in broken
    ]
    return rows


def load_record(path: Path, raw: bytes | None = None) -> dict[str, dict]:
    """추천 이유 판정 기록. id → 판정. 같은 id가 두 번 있거나 값이 true·false가 아니면 받지 않는다."""
    judged: dict[str, dict] = {}
    for line, row in read_rows(path, path.name, COLUMNS, raw):
        if not row["id"] or row["id"] in judged:
            raise invalid(path.name, line, "id가 비었거나 같은 판정이 두 번 있다")
        if any(row[name] not in ("true", "false") for name in VERDICTS):
            raise invalid(path.name, line, "판정 값이 true·false가 아니다")
        judged[row["id"]] = {name: row[name] == "true" for name in VERDICTS}
    return judged


def run_items(
    items: list[tuple],
    questions: dict[str, dict],
    rubric: dict,
    model: Gemini,
    save: Callable[[list[tuple]], None],
    log: Callable[[dict], None],
) -> tuple[int, str]:
    """하나씩 묻고 묶음마다 저장한다. (끝내 판정하지 못한 수, 멈춘 이유)를 돌려준다."""
    waiting: list[tuple] = []
    left, stopped = 0, ""
    for index, item in enumerate(items):
        if stopped:
            left += 1
            continue
        key, qid, content_key = item[:3]
        try:
            answer, record = model.ask(build_prompt(rubric, questions[qid]["question"], item))
        except CapReached:
            stopped = "승인한 전송 횟수에 닿았다"
        except Refused as exc:
            stopped = f"모델이 요청을 거절했다(HTTP {exc.args[0]})"
        if stopped:
            log({"index": index, "id": key, "stopped": stopped})
            left += 1
            continue
        got = verdict(answer)
        log({"index": index, "id": key, "qid": qid, "judged": got is not None, **record})
        if got is None:
            left += 1
        else:
            waiting.append((key, qid, content_key, *got))
        if len(waiting) >= BATCH:
            save(waiting)
            waiting = []
    save(waiting)
    return left, stopped


def main(argv: list[str] | None = None, *, database: Database | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(description="추천 이유 판정(LLM 호출은 유료, --dry-run은 무료)")
    parser.add_argument("--data", required=True, help="문항·실행 결과·판정 기록·검수 기준이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="이 판정의 이름. 기록은 <data>/out/<run>에 남는다")
    parser.add_argument("--e2e-run", required=True, help="추천 이유를 판정할 실행 이름(eval.e2e_run의 --run)")
    parser.add_argument("--docker", help="DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--thinking", choices=("budget0", "minimal"), default="budget0", help="평가 v4는 budget0")
    parser.add_argument("--approve", help="승인한 전송 횟수 상한. 예: calls210")
    parser.add_argument("--dry-run", action="store_true", help="전송 없이 건수만 센다. 판정 기록을 바꾸지 않는다")
    a = parser.parse_args(argv)

    if not RUN_NAME.fullmatch(a.run) or not RUN_NAME.fullmatch(a.e2e_run):
        raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    record = inside(data, data / RECORD_FILE)
    meta = inside(data, record.with_name(META_FILE))
    paths = {
        "questions": inside(data, data / "questions.csv"),
        "other": inside(data, data / OTHER_FILE),
        "rubric": inside(data, data / RUBRIC_FILE),
    }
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
        if not os.environ.get(KEY_ENV):
            raise SystemExit(f"환경 변수 {KEY_ENV}가 없다")

    guard = lock(inside(data, record.with_name(LOCK_FILE)))  # 판정 기록은 한 번에 한 실행만 쓴다
    try:
        return run(a, data, out, record, meta, paths, cap, database, transport)
    finally:
        os.close(guard)


def run(a, data: Path, out: Path, record: Path, meta: Path, paths: dict, cap: int, database, transport) -> int:
    # 입력 파일은 한 번씩만 읽는다. 판정에 쓰는 내용과 요약에 남기는 해시가 같은 바이트에서 나온다
    hashes: dict[str, str] = {}
    raw, hashes["questions"] = snapshot(paths["questions"])
    questions = {q["qid"]: q for q in load_questions(paths["questions"], raw)}
    raw, hashes["other"] = snapshot(paths["other"])
    others = {q["qid"]: q for q in load_other(paths["other"], raw)}
    rubric, rubric_sha = load_rubric(paths["rubric"])
    sets = {qid: "rec" for qid in questions} | {qid: "other" for qid in others}
    source = load_run(data, a.e2e_run, hashes, sets)

    writable(record, COLUMNS)
    now = standard(a.model, a.thinking, rubric_sha, hashes["questions"])
    new_meta = check_standard(meta, record, now)
    judged, before = {}, None
    if record.is_file():
        raw, before = snapshot(record)
        judged = load_record(record, raw)

    try:
        cards = load_cards(database or Database(a.docker, a.database, "catalog"), reason_ids(source["rows"], questions))
    except SystemExit:
        raise
    except Exception as exc:
        raise refuse(f"DB에서 작품 속성을 읽지 못했다: {type(exc).__name__}") from None
    items, broken = reason_items(source["rows"], questions, cards)
    todo = [item for item in items if item[0] not in judged]
    prompts = [build_prompt(rubric, questions[item[1]]["question"], item) for item in todo]
    counts = {
        "추천 이유": len(items),
        "이미 판정": len(items) - len(todo),
        "판정할 이유": len(todo),
        "작품 정보를 만들지 못함": len(broken),
        "LLM 호출(최초 시도)": len(todo),
        "프롬프트 글자 수(최초 시도)": sum(len(prompt) for prompt in prompts) + len(rubric["system"]) * len(todo),
    }
    if not a.dry_run and len(todo) > cap:
        raise SystemExit(f"승인한 전송 횟수({cap})가 필요한 최초 시도({len(todo)})보다 적다")

    out.mkdir(parents=True)
    inside(data, out)
    summary = {
        "run": a.run,
        "dryRun": a.dry_run,
        "e2eRun": a.e2e_run,
        "standard": now,
        "cap": cap,
        "inputs": hashes | {"rubric": rubric_sha, "e2e": source["sha"]},
        "recordBefore": before,
        "script": digest(Path(__file__)),
        "counts": counts,
        "broken": broken,  # 문항 번호·작품 키·오류 종류만(질문과 추천 이유는 싣지 않는다)
    }
    left, stopped = len(todo), ""
    if not a.dry_run:
        if new_meta and todo:
            meta.write_text(json.dumps(now, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model = Gemini(
            os.environ[KEY_ENV],
            a.model,
            a.thinking,
            cap,
            transport,
            schema=SCHEMA,
            system=rubric["system"],
            max_output=MAX_OUTPUT,
        )
        with open(out / "calls.jsonl", "a", encoding="utf-8") as handle:

            def log(entry: dict) -> None:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                handle.flush()

            left, stopped = run_items(todo, questions, rubric, model, lambda rows: append(record, rows, COLUMNS), log)
        summary |= {"sent": model.sent, "tokens": model.tokens}
        summary["recordAfter"] = snapshot(record)[1] if record.is_file() else None
    summary |= {"left": left, "stopped": stopped}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 질문·추천 이유·판정 결과는 화면에 찍지 않는다. 건수만 찍는다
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
