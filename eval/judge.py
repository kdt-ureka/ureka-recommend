"""판정 도구: 문항·작품 쌍의 관련도(0~3점)를 매겨 판정 기록에 더한다.

정답표에 없는 작품이 맞는 추천인지는 판정이 있어야 알 수 있다. 쌍마다 다음 순서로 정한다(평가 v4와 같은 규칙).

1. 정답 조건을 통과하지 못한 작품은 코드로 0점
2. 문항에 의미 요소(semantic_elements)가 없으면 코드로 3점
3. 나머지는 문항별로 묶어 LLM이 판정한다(한 번에 최대 15편, 못 받은 작품은 한 번 더 묻는다)

LLM 판정은 유료다. `--approve calls<N>`으로 승인한 전송 횟수를 넘기 전에 멈추고, `--dry-run`은 전송 없이 건수만 센다.
판정 기준과 프롬프트 틀은 저장소에 두지 않고 데이터 폴더의 judge_rubric.json에서 읽는다. 판정 기록은 추가만 한다.
사용법과 준비물은 eval/README.md.
"""

import argparse
import csv
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from app.candidates import CONTENT_KEY
from app.retrieval import GENRE_NAMES
from app.search_v2 import parse_result
from eval.search_eval import (
    OTT_CODES,
    RUN_NAME,
    Database,
    build_spec,
    convert,
    data_folder,
    digest,
    inside,
    invalid,
    load_judgments,
    load_questions,
    read_rows,
    strict_json,
)

KEY_ENV = "GEMINI_API_KEY"
RUBRIC_FILE = "judge_rubric.json"
JUDGMENT_COLUMNS = ("qid", "content_key", "score", "source")
GROUP_SIZE = 15  # 한 번에 묻는 작품 수(평가 v4와 같음)
ROUNDS = 2  # 응답에서 빠진 작품은 한 번 더 묻는다(평가 v4와 같음)
ATTEMPTS = 3  # 일시 오류(429·5xx·시간 초과·연결 오류)만 다시 보낸다
RETRYABLE = frozenset({429, 500, 502, 503, 504})
TOP = 10  # 검색 실행에서 판정할 순위
MEMBER_LIMIT = 100  # 조건 통과 확인에 쓰는 relevance_limit
APPROVAL = re.compile(r"calls([1-9][0-9]{0,4})")
PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")
PLACEHOLDERS = frozenset({"question", "type", "structured", "common", "type_rubric", "external", "candidates"})
THINKING = {"budget0": {"thinkingBudget": 0}, "minimal": {"thinkingLevel": "minimal"}}
TEXT_LIMITS = {"overview": 1500, "situations": 700, "tags": 700, "keywords": 700}
TEXT_LIMITS |= {"major_cast_names": 700, "major_cast_original_names": 700}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "judgments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "content_key": {"type": "STRING"},
                    "relevance_score": {"type": "INTEGER"},
                    "hard_filter_passed": {"type": "BOOLEAN"},
                    "excluded_element_violated": {"type": "BOOLEAN"},
                },
                "required": ["content_key", "relevance_score", "hard_filter_passed", "excluded_element_violated"],
            },
        }
    },
    "required": ["judgments"],
}
# 작품 자신의 임베딩. 이것을 질문 벡터로 넣으면 조건을 통과한 작품은 자기 자신과의 거리가 0이라 결과에 반드시 든다
SELF_VECTOR = (
    "(select e.embedding from rag.content_embeddings e join rag.content_search_documents d using (document_id) "
    "join catalog.content_external_ids x on x.content_id = d.content_id "
    "where x.source = 'tmdb' and x.media_type || ':' || x.external_id = '{key}' and e.is_active limit 1)"
)
PACKETS = """
select x.media_type || ':' || x.external_id, json_build_object(
  'media_type', x.media_type,
  'tv_type', coalesce(t.tv_type, ''),
  'title', c.title,
  'original_title', coalesce(c.original_title, ''),
  'overview', coalesce(c.overview, ''),
  'situations', coalesce(array_to_string(d.situations, ', '), ''),
  'tags', coalesce(array_to_string(d.tags, ', '), ''),
  'keywords', coalesce(array_to_string(d.keywords, ', '), ''),
  'tagline', coalesce(c.tagline, ''),
  'genre_ids', (select coalesce(json_agg(g.genre_id order by g.genre_id), '[]'::json)
                from catalog.content_genres g where g.content_id = c.content_id),
  'major_cast_names', (select coalesce(string_agg(p.name, ', ' order by r.billing_order), '')
                       from catalog.content_credits r join catalog.people p using (person_id)
                       where r.content_id = c.content_id and r.role = 'cast' and r.is_major_cast),
  'major_cast_original_names', (select coalesce(string_agg(p.original_name, ', ' order by r.billing_order), '')
                                from catalog.content_credits r join catalog.people p using (person_id)
                                where r.content_id = c.content_id and r.role = 'cast' and r.is_major_cast),
  'origin_country', (select coalesce(string_agg(n.country_code, ', ' order by n.country_code), '')
                     from catalog.content_countries n where n.content_id = c.content_id),
  'original_language', coalesce(c.original_language, ''),
  'release_date', coalesce(c.initial_release_date::text, ''),
  'runtime', m.runtime_minutes,
  'seasons', t.number_of_seasons,
  'episodes', t.number_of_episodes,
  'certification', coalesce(case when x.media_type = 'movie' then m.certification_kr_normalized
                                 else t.certification_normalized end, ''),
  'otts', (select coalesce(json_agg(o.code order by o.code), '[]'::json)
           from catalog.content_ott_availability a join catalog.ott_providers o using (ott_provider_id)
           where a.content_id = c.content_id and a.is_available and a.region = 'KR' and a.offer_type = 'flatrate')
)::text
from catalog.content_external_ids x
join catalog.contents c on c.content_id = x.content_id
left join catalog.movie_details m on m.content_id = c.content_id
left join catalog.tv_series_details t on t.content_id = c.content_id
left join rag.content_search_documents d on d.content_id = c.content_id
where x.source = 'tmdb' and x.media_type || ':' || x.external_id in ({keys});
"""

Pair = tuple[str, str]


class CapReached(Exception):
    """승인한 전송 횟수에 닿았다. 이 요청은 보내지 않았다."""


class Refused(Exception):
    """다시 보내도 같은 응답(설정·인증·요청 오류). 실행을 멈춘다."""


# ---------------------------------------------------------------- 입력


def load_rubric(path: Path) -> dict:
    """판정 기준 파일. 공통 기준·외부 지식 규칙·유형별 기준·프롬프트 틀이 모두 글자여야 한다."""
    name = path.name
    try:
        rubric = strict_json(path.read_text(encoding="utf-8"))
    except ValueError:
        raise invalid(name, None, "JSON이 아니거나 같은 키가 두 번 있다") from None
    texts = isinstance(rubric, dict) and all(
        isinstance(rubric.get(key), str) and rubric[key].strip() for key in ("common", "external", "template")
    )
    types = texts and isinstance(rubric.get("types"), dict) and rubric["types"]
    if not types or not all(isinstance(value, str) and value.strip() for value in rubric["types"].values()):
        raise invalid(name, None, "common·external·template·types가 없거나 비었다")
    found = PLACEHOLDER.findall(rubric["template"])
    if set(found) != PLACEHOLDERS or len(found) != len(PLACEHOLDERS):
        raise invalid(name, None, "프롬프트 틀의 자리 표시가 정해진 일곱 개와 다르다")
    return rubric


def load_pairs(path: Path) -> list[Pair]:
    """판정할 쌍 목록(qid, content_key). 같은 쌍이 두 번 있으면 받지 않는다."""
    name, pairs = path.name, []
    for line, row in read_rows(path, name, ("qid", "content_key")):
        if not row["qid"].strip() or not CONTENT_KEY.fullmatch(row["content_key"]):
            raise invalid(name, line, "문항 번호가 비었거나 작품 키 형식이 아니다")
        pairs.append((row["qid"], row["content_key"]))
    if len(set(pairs)) != len(pairs):
        raise invalid(name, None, "같은 문항·작품이 두 번 있다")
    return pairs


def search_pairs(path: Path, top: int = TOP) -> list[Pair]:
    """검색 실행(search_eval)의 results.jsonl에서 문항별 상위 `top`편을 쌍으로 꺼낸다."""
    name, pairs = path.name, []
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            row = strict_json(text)
            qid, ranked = row["qid"], row["relevance"]
            good = isinstance(qid, str) and isinstance(ranked, list)
            good = good and all(isinstance(key, str) and CONTENT_KEY.fullmatch(key) for key in ranked)
        except (ValueError, KeyError, TypeError):
            good = False
        if not good:
            raise invalid(name, line, "검색 결과 행의 모양이 다르다")
        pairs += [(qid, key) for key in ranked[:top]]
    if len(set(pairs)) != len(pairs):
        raise invalid(name, None, "같은 문항·작품이 두 번 있다")
    return pairs


def remaining(pairs: list[Pair], questions: dict[str, dict], judged: dict[Pair, int]) -> list[Pair]:
    """정답표에 있거나 이미 판정한 쌍을 뺀다. 문항 파일에 없는 문항 번호가 있으면 멈춘다."""
    unknown = sorted({qid for qid, _ in pairs if qid not in questions})
    if unknown:
        raise SystemExit(f"문항 파일에 없는 문항 번호: {unknown}")
    gold = {qid: set(q["relevant_content_keys"].split("|")) for qid, q in questions.items()}
    return [pair for pair in pairs if pair[1] not in gold[pair[0]] and pair not in judged]


# ---------------------------------------------------------------- DB에서 읽는 것


class Catalog:
    """복원한 content DB에서 조건 통과 여부와 판정에 보여 줄 작품 정보를 읽는다."""

    def __init__(self, db: Database):
        self.db = db
        self.providers = dict(db.rows("select code, ott_provider_id::text from catalog.ott_providers where is_active"))

    def passes(self, hard: dict, key: str) -> bool | None:
        """작품이 정답 조건을 통과하는지. DB에 없거나 임베딩이 없으면 None(판정하지 않는다).

        조건 판정을 따로 구현하지 않고 검색 함수에 맡긴다. 작품 자신의 임베딩을 질문 벡터로 넣으면, 조건을 통과한
        작품은 자기 자신과의 거리가 0이어서 결과에 든다. 결과에 없으면 조건에서 걸린 것이다.
        """
        if not CONTENT_KEY.fullmatch(key):
            raise ValueError("작품 키 형식이 아니다")
        filters, otts, _ = convert(hard, self.providers)
        spec = build_spec(filters, otts, MEMBER_LIMIT)
        text = json.dumps(spec, ensure_ascii=False)
        if "$spec$" in text:
            raise ValueError("조건에 구분자와 같은 글자가 있다")
        vector = SELF_VECTOR.format(key=key)
        rows = self.db.rows(f"select rag.search_contents_v2({vector}, $spec${text}$spec$::jsonb)::text;")
        if not rows or not rows[0] or rows[0][0] in ("", "None"):
            return None
        found = parse_result(json.loads(rows[0][0]), spec)
        return key in {candidate.content_key for candidate in found.relevance}

    def packets(self, keys: list[str]) -> dict[str, dict]:
        """판정자에게 보여 줄 작품 정보. DB에 없는 작품은 결과에 없다."""
        if not keys:
            return {}
        if not all(CONTENT_KEY.fullmatch(key) for key in keys):
            raise ValueError("작품 키 형식이 아니다")
        listed = ", ".join(f"'{key}'" for key in keys)
        rows = self.db.rows(PACKETS.format(keys=listed))
        return {row[0]: packet(row[0], json.loads(row[1])) for row in rows}


def packet(key: str, raw: dict) -> dict:
    """DB에서 읽은 값을 평가 v4의 작품 정보와 같은 칸 이름·순서·글자 수 제한으로 바꾼다."""
    names = sorted({name for genre_id in raw["genre_ids"] for name in GENRE_NAMES.get(genre_id, ())})

    def cut(field: str) -> str:
        return raw[field][: TEXT_LIMITS[field]]

    def number(field: str) -> int | str:
        return "" if raw[field] is None else raw[field]

    return {
        "content_key": key,
        "media_type": raw["media_type"],
        "tv_type": raw["tv_type"],
        "title": raw["title"],
        "original_title": raw["original_title"],
        "overview": cut("overview"),
        "situations": cut("situations"),
        "tags": cut("tags"),
        "keywords": cut("keywords"),
        "tagline": raw["tagline"],
        "genres": ", ".join(names),
        "major_cast_names": cut("major_cast_names"),
        "major_cast_original_names": cut("major_cast_original_names"),
        "origin_country": raw["origin_country"],
        "original_language": raw["original_language"],
        "release_date": raw["release_date"],
        "runtime": number("runtime"),
        "seasons": number("seasons"),
        "episodes": number("episodes"),
        "certification": raw["certification"],
        **{flag: code in raw["otts"] for flag, code in OTT_CODES.items()},
    }


# ---------------------------------------------------------------- 나누기와 프롬프트


def split(todo: list[Pair], questions: dict[str, dict], passes: Callable[[dict, str], bool | None]) -> dict:
    """쌍을 코드 판정·LLM 판정·판정 불가로 나눈다.

    문항의 조건을 읽을 수 없으면 그 문항의 쌍은 모두 판정 불가다(조건을 모르는 채로 LLM에 넘기지 않는다).
    """
    code, llm, skipped = [], {}, []
    parsed: dict[str, dict | None] = {}
    for qid, key in todo:
        if qid not in parsed:
            try:
                query = strict_json(questions[qid]["structured_query"])
                parsed[qid] = query if isinstance(query["hard_filters"], dict) else None
            except (ValueError, KeyError, TypeError):
                parsed[qid] = None
        query = parsed[qid]
        if query is None:
            skipped.append((qid, key, "문항의 조건을 읽을 수 없다"))
            continue
        try:
            passed = passes(query["hard_filters"], key)
        except Exception as exc:  # 조건 변환·검색·결과 검사 중 어디서 실패하든 그 쌍만 남긴다
            skipped.append((qid, key, f"조건 통과 확인 실패: {type(exc).__name__}"))
            continue
        if passed is None:
            skipped.append((qid, key, "DB에 없거나 임베딩이 없다"))
        elif not passed:
            code.append((qid, key, 0))
        elif not query.get("semantic_elements"):
            code.append((qid, key, 3))
        else:
            llm.setdefault(qid, []).append(key)
    groups = [(qid, keys[i : i + GROUP_SIZE]) for qid, keys in llm.items() for i in range(0, len(keys), GROUP_SIZE)]
    return {"code": code, "groups": groups, "skipped": skipped}


def build_prompt(rubric: dict, question: dict, packets: list[dict]) -> str:
    """평가 v4의 판정 프롬프트. 검색용 문장(retrieval_query)은 구조화된 질문에서 뺀다."""
    kind = question.get("question_type", "")
    if kind not in rubric["types"]:
        raise ValueError(f"판정 기준에 없는 질문 유형: {kind}")
    query = {k: v for k, v in strict_json(question["structured_query"]).items() if k != "retrieval_query"}
    values = {
        "question": question["question"],
        "type": kind,
        "structured": json.dumps(query, ensure_ascii=False),
        "common": rubric["common"],
        "type_rubric": rubric["types"][kind],
        "external": rubric["external"],
        "candidates": json.dumps(packets, ensure_ascii=False),
    }
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], rubric["template"])


def scores(answer: object, asked: list[str]) -> dict[str, int]:
    """응답에서 물어본 작품의 점수만 받는다. 조건 위반·제외 요소 위반은 0점이다(평가 v4와 같음).

    물어보지 않은 작품, 0~3 밖의 점수, 모양이 다른 항목은 버린다. 같은 작품이 두 번 나오면 그 작품은 받지 않는다.
    """
    items = answer.get("judgments") if isinstance(answer, dict) else None
    if not isinstance(items, list):
        return {}
    found: dict[str, int] = {}
    twice: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key, score = item.get("content_key"), item.get("relevance_score")
        passed, violated = item.get("hard_filter_passed"), item.get("excluded_element_violated")
        if key not in asked or type(score) is not int or not 0 <= score <= 3:
            continue
        if type(passed) is not bool or type(violated) is not bool:
            continue
        if key in found:
            twice.add(key)
        found[key] = 0 if (not passed or violated) else score
    return {key: value for key, value in found.items() if key not in twice}


# ---------------------------------------------------------------- 모델 호출


class Gemini:
    """판정 모델 호출. 실제로 보내기 직전에 횟수를 세고, 승인한 횟수에 닿으면 보내지 않는다."""

    def __init__(self, key: str, model: str, thinking: str, cap: int, transport=None, sleep=time.sleep):
        self.model, self.cap, self.sent, self.sleep = model, cap, 0, sleep
        self.tokens = {"input": 0, "output": 0, "unknown": 0}
        self.config = {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
            "thinkingConfig": THINKING[thinking],
        }
        self.client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com",
            headers={"x-goog-api-key": key},
            transport=transport,
            timeout=60,
        )

    def ask(self, prompt: str) -> tuple[object, dict]:
        """(응답 JSON 또는 None, 호출 기록). 형식이 틀린 응답은 None이다(다시 보내지 않는다)."""
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": self.config}
        record = {"attempts": 0, "status": None, "inputTokens": None, "outputTokens": None}
        for attempt in range(1, ATTEMPTS + 1):
            if self.sent >= self.cap:
                raise CapReached
            self.sent += 1
            record["attempts"] = attempt
            try:
                response = self.client.post(f"/v1beta/models/{self.model}:generateContent", json=body)
            except httpx.HTTPError:
                record["status"] = "transport"
            else:
                record["status"] = response.status_code
                if response.status_code == 200:
                    return self.read(response, record), record
                if response.status_code not in RETRYABLE:
                    raise Refused(response.status_code)
            if attempt < ATTEMPTS:
                self.sleep(attempt)
        return None, record

    def read(self, response: httpx.Response, record: dict) -> object:
        try:
            payload = response.json()
            usage = payload.get("usageMetadata") or {}
            for name, field in (("input", "promptTokenCount"), ("output", "candidatesTokenCount")):
                value = usage.get(field)
                if type(value) is int and value >= 0:
                    record[f"{name}Tokens"] = value
                    self.tokens[name] += value
                else:
                    self.tokens["unknown"] += 1
            candidate = payload["candidates"][0]
            if candidate.get("finishReason") not in (None, "STOP"):
                return None
            return strict_json("".join(part.get("text", "") for part in candidate["content"]["parts"]))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None


# ---------------------------------------------------------------- 판정 기록에 더하기


def append(path: Path, rows: list[tuple[str, str, int, str]]) -> None:
    """판정 기록 끝에 더한다. 있는 줄은 건드리지 않는다. 파일이 없으면 열 이름부터 쓴다."""
    if not rows:
        return
    fresh = not path.exists()
    if not fresh:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        if tuple(header) != JUDGMENT_COLUMNS:
            raise SystemExit(f"판정 기록의 열이 {list(JUDGMENT_COLUMNS)}와 달라 더하지 않는다: {path.name}")
        if path.read_bytes()[-1:] != b"\n":
            raise SystemExit(f"판정 기록이 줄바꿈으로 끝나지 않아 더하지 않는다: {path.name}")
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if fresh:
            writer.writerow(JUDGMENT_COLUMNS)
        writer.writerows(rows)


def run_groups(
    groups: list[tuple[str, list[str]]],
    questions: dict[str, dict],
    rubric: dict,
    packets: dict[str, dict],
    model: Gemini,
    save: Callable[[list[tuple[str, str, int, str]]], None],
    log: Callable[[dict], None],
) -> tuple[list[Pair], str]:
    """묶음마다 판정하고 바로 저장한다. (끝내 판정하지 못한 쌍, 멈춘 이유)를 돌려준다."""
    left: list[Pair] = []
    stopped = ""
    for index, (qid, keys) in enumerate(groups):
        waiting = list(keys)
        if not stopped:
            for round_number in range(1, ROUNDS + 1):
                if not waiting:
                    break
                try:
                    prompt = build_prompt(rubric, questions[qid], [packets[key] for key in waiting])
                    answer, record = model.ask(prompt)
                except CapReached:
                    stopped = "승인한 전송 횟수에 닿았다"
                    break
                except Refused as exc:
                    stopped = f"모델이 요청을 거절했다(HTTP {exc.args[0]})"
                    break
                except ValueError as exc:  # 판정 기준에 없는 유형 등 이 문항의 문제
                    log({"group": index, "qid": qid, "round": round_number, "asked": waiting, "error": str(exc)})
                    break
                got = scores(answer, waiting)
                save([(qid, key, got[key], "llm") for key in waiting if key in got])
                log({"group": index, "qid": qid, "round": round_number, "asked": waiting, "scored": len(got), **record})
                waiting = [key for key in waiting if key not in got]
        left += [(qid, key) for key in waiting]
    return left, stopped


# ---------------------------------------------------------------- 실행


def main(argv: list[str] | None = None, *, database: Database | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(description="관련도 판정(LLM 호출은 유료, --dry-run은 무료)")
    parser.add_argument("--data", required=True, help="문항·판정 기록·판정 기준이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="실행 이름. 기록은 <data>/out/<run>에 남는다")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--search-run", help=f"검색 실행 이름. 그 결과의 문항별 상위 {TOP}편을 판정한다")
    source.add_argument("--pairs", help="데이터 폴더 안의 쌍 목록 CSV(qid, content_key)")
    parser.add_argument("--docker", help="DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--vector-schema", default="catalog")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--thinking", choices=sorted(THINKING), default="budget0", help="평가 v4는 budget0")
    parser.add_argument("--approve", help="승인한 전송 횟수 상한. 예: calls60")
    parser.add_argument("--dry-run", action="store_true", help="전송 없이 건수만 센다. 판정 기록을 바꾸지 않는다")
    a = parser.parse_args(argv)

    if not RUN_NAME.fullmatch(a.run) or (a.search_run and not RUN_NAME.fullmatch(a.search_run)):
        raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    judgments = inside(data, data / "judgments.csv")
    inputs = {"questions": inside(data, data / "questions.csv"), "rubric": inside(data, data / RUBRIC_FILE)}
    if a.search_run:
        inputs["pairs"] = inside(data, data / "out" / a.search_run / "results.jsonl")
    else:
        inputs["pairs"] = inside(data, data / a.pairs)
    for name, path in inputs.items():
        if not path.is_file():
            raise SystemExit(f"입력 파일이 없다({name}): {path}")
    questions = {q["qid"]: q for q in load_questions(inputs["questions"])}
    rubric = load_rubric(inputs["rubric"])
    pairs = search_pairs(inputs["pairs"]) if a.search_run else load_pairs(inputs["pairs"])
    judged = load_judgments(judgments) if judgments.is_file() else {}
    todo = remaining(pairs, questions, judged)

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

    catalog = Catalog(database or Database(a.docker, a.database, a.vector_schema))
    plan = split(todo, questions, catalog.passes)
    counts = {
        "받은 쌍": len(pairs),
        "판정할 쌍": len(todo),
        "코드 판정": len(plan["code"]),
        "LLM 판정 쌍": sum(len(keys) for _, keys in plan["groups"]),
        "LLM 호출(최초 시도)": len(plan["groups"]),
        "판정 불가": len(plan["skipped"]),
    }
    if not a.dry_run and counts["LLM 호출(최초 시도)"] > cap:
        raise SystemExit(f"승인한 전송 횟수({cap})가 필요한 최초 시도({counts['LLM 호출(최초 시도)']})보다 적다")
    packets = catalog.packets(sorted({key for _, keys in plan["groups"] for key in keys}))
    missing = [(qid, key) for qid, keys in plan["groups"] for key in keys if key not in packets]
    if missing:
        raise SystemExit(f"작품 정보를 읽지 못한 쌍이 {len(missing)}개 있어 시작하지 않는다")

    try:  # 유형별 기준이 없는 문항은 보내기 전에 알린다. 글자 수는 비용을 어림하는 데 쓴다
        prompts = [build_prompt(rubric, questions[qid], [packets[key] for key in keys]) for qid, keys in plan["groups"]]
    except ValueError as exc:
        raise SystemExit(f"프롬프트를 만들 수 없어 시작하지 않는다: {exc}") from None
    counts["프롬프트 글자 수(최초 시도)"] = sum(len(prompt) for prompt in prompts)

    out.mkdir(parents=True)
    inside(data, out)
    summary = {
        "run": a.run,
        "dryRun": a.dry_run,
        "model": a.model,
        "thinking": a.thinking,
        "cap": cap,
        "inputs": {name: digest(path) for name, path in inputs.items()},
        "judgmentsBefore": digest(judgments) if judgments.is_file() else None,
        "script": digest(Path(__file__)),
        "counts": counts,
        "skipped": [{"qid": qid, "content_key": key, "reason": reason} for qid, key, reason in plan["skipped"]],
        "groups": [{"qid": qid, "pairs": len(keys)} for qid, keys in plan["groups"]],
    }
    left, stopped = [(qid, key) for qid, keys in plan["groups"] for key in keys], ""
    if not a.dry_run:
        append(judgments, [(qid, key, score, "code") for qid, key, score in plan["code"]])
        model = Gemini(os.environ[KEY_ENV], a.model, a.thinking, cap, transport)
        with open(out / "calls.jsonl", "a", encoding="utf-8") as handle:

            def log(record: dict) -> None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

            left, stopped = run_groups(
                plan["groups"], questions, rubric, packets, model, lambda rows: append(judgments, rows), log
            )
        load_judgments(judgments)  # 더한 뒤에도 판정 기록이 형식에 맞는지 본다
        summary |= {"sent": model.sent, "tokens": model.tokens, "judgmentsAfter": digest(judgments)}
    summary |= {"stopped": stopped, "left": [{"qid": qid, "content_key": key} for qid, key in left]}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 작품 키와 점수는 화면에 찍지 않는다. 파일에만 남긴다
    shown = dict(counts)
    if not a.dry_run:
        shown |= {"전송": summary["sent"], "남은 쌍": len(left)}
    print(json.dumps({"run": a.run, "dryRun": a.dry_run, **shown}, ensure_ascii=False))
    if stopped:
        print(f"멈춤: {stopped}")
    print(f"기록: {out}")
    # 판정 불가가 있으면 모의 실행도 실패로 끝낸다(DB 문제로 전부 판정 불가가 된 것을 정상으로 읽지 않게)
    return 0 if not plan["skipped"] and (a.dry_run or (not left and not stopped)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
