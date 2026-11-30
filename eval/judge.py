"""판정 도구: 문항·작품 쌍의 관련도(0~3점)를 매겨 판정 기록에 더한다.

정답표에 없는 작품이 맞는 추천인지는 판정이 있어야 알 수 있다. 쌍마다 다음 순서로 정한다(평가 v4와 같은 규칙).

1. 작품의 DB 속성이 정답 조건을 어긴 것이 확인되면 코드로 0점
2. 조건을 모두 통과했고 문항에 의미 요소(semantic_elements)가 없으면 코드로 3점
3. 조건을 모두 통과한 나머지는 문항별로 묶어 LLM이 판정한다(한 번에 최대 15편, 못 받은 작품은 한 번 더 묻는다)

조건 가운데 하나라도 확인할 수 없으면(값이 DB에 없음, 이 코드가 모르는 조건) 그 쌍은 판정하지 않고 남긴다.

LLM 판정은 유료다. `--approve calls<N>`으로 승인한 전송 횟수를 넘기 전에 멈추고, `--dry-run`은 전송 없이 건수만 센다.
판정 기준과 프롬프트 틀은 저장소에 두지 않고 데이터 폴더의 judge_rubric.json에서 읽는다. 판정 기록은 추가만 하고,
어떤 모델·설정·기준으로 판정했는지를 판정 기록 옆의 judgments.meta.json과 맞춰 본다(다르면 시작하지 않는다).
사용법과 준비물은 eval/README.md.
"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from app.candidates import CONTENT_KEY
from app.mapping import PROFILE
from app.retrieval import GENRE_NAMES
from app.search_v2 import RATING_RANK
from eval.search_eval import (
    GENRE_ALIAS,
    INT_KEYS,
    KNOWN_KEYS,
    OTT_CODES,
    RATING,
    RUN_NAME,
    Database,
    data_folder,
    digest,
    flag,
    inside,
    invalid,
    load_judgments,
    load_questions,
    read_rows,
    snapshot,
    strict_json,
    text,
    texts,
    whole,
)

KEY_ENV = "GEMINI_API_KEY"
RUBRIC_FILE = "judge_rubric.json"
JUDGMENT_COLUMNS = ("qid", "content_key", "score", "source")
GROUP_SIZE = 15  # 한 번에 묻는 작품 수(평가 v4와 같음)
ROUNDS = 2  # 응답에서 빠진 작품은 한 번 더 묻는다(평가 v4와 같음)
ATTEMPTS = 3  # 일시 오류(429·5xx·시간 초과·연결 오류)만 다시 보낸다
RETRYABLE = frozenset({429, 500, 502, 503, 504})
TOP = 10  # 검색 실행에서 판정할 순위
META_FILE = "judgments.meta.json"
LOCK_FILE = "judgments.csv.lock"
YEAR_CEILING = 2026  # 평가 v4: 이보다 큰 연도 상한은 "상한 없음"으로 읽는다("2020년대")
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
# 서비스 검색 함수(content V19)가 쓰는 검색 문서만 붙이는 조건. 완료된 문서 가운데 서비스의 임베딩 설정(PROFILE)으로
# 만든 활성·완료 임베딩이 있는 것이다. 다시 적재하면 옛 문서도 완료 상태로 남으므로(V6·V12) 이 조건이 없으면 한 작품이
# 여러 줄이 된다(Codex F-RJ004). 값은 코드의 상수이고 따옴표가 없음을 시험이 확인한다
CURRENT_DOCUMENT = f"""left join (rag.content_search_documents d
  join rag.content_embeddings e on e.document_id = d.document_id and e.is_active and e.status = 'completed'
    and e.embedding_model = '{PROFILE["model"]}' and e.document_format = '{PROFILE["document_format"]}'
    and e.task_type = '{PROFILE["document_task"]}'
) on d.content_id = c.content_id and d.generation_status = 'completed'"""
# 작품마다 한 줄. 조건 확인과 판정자에게 보여 줄 작품 정보를 한 번에 읽는다
WORKS = """
select x.media_type || ':' || x.external_id, json_build_object(
  'media_type', x.media_type,
  'tv_type', coalesce(t.tv_type, ''),
  'is_adult', c.is_adult,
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
  'people', (select coalesce(json_agg(q.name), '[]'::json) from (
               select p.name from catalog.content_credits r join catalog.people p using (person_id)
               where r.content_id = c.content_id and (r.role = 'director' or (r.role = 'cast' and r.is_major_cast))
               union
               select p.original_name from catalog.content_credits r join catalog.people p using (person_id)
               where r.content_id = c.content_id and (r.role = 'director' or (r.role = 'cast' and r.is_major_cast))
             ) q where q.name is not null),
  'countries', (select coalesce(json_agg(n.country_code order by n.country_code), '[]'::json)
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
CURRENT_DOCUMENT
where x.source = 'tmdb' and x.media_type || ':' || x.external_id in ({keys});
""".replace("CURRENT_DOCUMENT", CURRENT_DOCUMENT)

Pair = tuple[str, str]


class CapReached(Exception):
    """승인한 전송 횟수에 닿았다. 이 요청은 보내지 않았다."""


class Refused(Exception):
    """다시 보내도 같은 응답(설정·인증·요청 오류). 실행을 멈춘다."""


# ---------------------------------------------------------------- 입력


def load_rubric(path: Path) -> tuple[dict, str]:
    """판정 기준 파일과 그 SHA-256. 공통 기준·외부 지식 규칙·유형별 기준·프롬프트 틀이 모두 글자여야 한다.

    파일을 한 번만 읽는다. 검사한 내용, 프롬프트에 쓰는 내용, 기준 파일과 맞춰 보는 해시가 같은 바이트에서 나온다.
    """
    name = path.name
    raw = path.read_bytes()
    try:
        rubric = strict_json(raw.decode("utf-8"))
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
    return rubric, hashlib.sha256(raw).hexdigest()


def load_pairs(path: Path, raw: bytes | None = None) -> list[Pair]:
    """판정할 쌍 목록(qid, content_key). 같은 쌍이 두 번 있으면 받지 않는다."""
    name, pairs = path.name, []
    for line, row in read_rows(path, name, ("qid", "content_key"), raw):
        if not row["qid"].strip() or not CONTENT_KEY.fullmatch(row["content_key"]):
            raise invalid(name, line, "문항 번호가 비었거나 작품 키 형식이 아니다")
        pairs.append((row["qid"], row["content_key"]))
    if len(set(pairs)) != len(pairs):
        raise invalid(name, None, "같은 문항·작품이 두 번 있다")
    return pairs


def search_rows(path: Path, raw: bytes | None = None) -> list[tuple[str, list[str]]]:
    """검색 실행(search_eval)의 results.jsonl을 (문항, 순위 목록)으로 읽는다. 같은 문항이 두 번 있으면 받지 않는다."""
    name, rows = path.name, []
    try:
        lines = (path.read_bytes() if raw is None else raw).decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise invalid(name, None, "UTF-8이 아니다") from None
    for line, written in enumerate(lines, start=1):
        try:
            row = strict_json(written)
            qid, ranked = row["qid"], row["relevance"]
            good = isinstance(qid, str) and isinstance(ranked, list)
            good = good and all(isinstance(key, str) and CONTENT_KEY.fullmatch(key) for key in ranked)
            good = good and len(set(ranked)) == len(ranked)
        except (ValueError, KeyError, TypeError):
            good = False
        if not good:
            raise invalid(name, line, "검색 결과 행의 모양이 다르다")
        rows.append((qid, ranked))
    if len({qid for qid, _ in rows}) != len(rows):
        raise invalid(name, None, "같은 문항이 두 번 있다")
    return rows


def search_pairs(rows: list[tuple[str, list[str]]], top: int = TOP) -> list[Pair]:
    """문항별 상위 `top`편을 쌍으로 꺼낸다."""
    return [(qid, key) for qid, ranked in rows for key in ranked[:top]]


def finished(path: Path, rows: list[tuple[str, list[str]]], questions_sha: str, raw: bytes | None = None) -> None:
    """검색 실행의 summary.json을 보고, 오류 없이 끝났고 결과 파일·지금의 문항 파일과 맞는 실행만 입력으로 받는다.

    검색 도구는 오류 문항과 결과가 없는 문항을 둘 다 빈 목록으로 남기고 요약에서 구분한다. 결과가 없는 문항은 정상이다.
    요약의 문항 수·빈 결과 목록이 결과 파일과 다르면 두 파일이 같은 실행의 것이 아니거나 결과가 잘린 것이다.
    문항 파일이 그때와 다르면 같은 문항 번호가 다른 질문을 가리킬 수 있다. 부분 실행(--only)은 그대로 받는다.
    """
    try:
        summary = strict_json((path.read_bytes() if raw is None else raw).decode("utf-8"))
        errors, empty = summary["errors"], summary["empty"]
        count, used = summary["전체"]["문항"], summary["inputs"]["questions"]
    except (ValueError, KeyError, TypeError):
        raise invalid(path.name, None, "검색 실행의 요약을 읽을 수 없다") from None
    if not isinstance(errors, list) or errors:
        raise SystemExit("오류 문항이 있는 검색 실행은 판정 입력으로 쓰지 않는다(다시 실행한다)")
    if type(count) is not int or count != len(rows):
        raise SystemExit("검색 실행의 요약과 결과 파일의 문항 수가 다르다")
    if not isinstance(empty, list) or sorted(empty) != sorted(qid for qid, ranked in rows if not ranked):
        raise SystemExit("검색 실행의 요약과 결과 파일의 빈 결과 문항이 다르다")
    if used != questions_sha:
        raise SystemExit("검색 실행 때의 문항 파일이 지금과 다르다(검색을 다시 실행한다)")


def remaining(pairs: list[Pair], questions: dict[str, dict], judged: dict[Pair, int]) -> list[Pair]:
    """정답표에 있거나 이미 판정한 쌍을 뺀다. 문항 파일에 없는 문항 번호가 있으면 멈춘다."""
    unknown = sorted({qid for qid, _ in pairs if qid not in questions})
    if unknown:
        raise SystemExit(f"문항 파일에 없는 문항 번호: {unknown}")
    gold = {qid: set(q["relevant_content_keys"].split("|")) for qid, q in questions.items()}
    return [pair for pair in pairs if pair[1] not in gold[pair[0]] and pair not in judged]


# ---------------------------------------------------------------- DB에서 읽는 것


class Catalog:
    """복원한 content DB에서 작품 속성을 읽는다. 조건 확인과 판정자에게 보여 줄 작품 정보에 같이 쓴다."""

    def __init__(self, db: Database):
        self.db = db

    def works(self, keys: list[str]) -> dict[str, dict]:
        """작품 키 → DB 속성. DB에 없는 작품은 결과에 없다.

        한 작품이 두 줄로 나오면(검색 문서가 여러 개 등) 어느 줄을 보여 줄지 정할 수 없어 멈춘다.
        """
        if not keys:
            return {}
        if not all(CONTENT_KEY.fullmatch(key) for key in keys):
            raise ValueError("작품 키 형식이 아니다")
        listed = ", ".join(f"'{key}'" for key in sorted(set(keys)))
        rows = self.db.rows(WORKS.format(keys=listed))
        if len({row[0] for row in rows}) != len(rows):
            raise SystemExit("한 작품의 DB 속성이 두 줄 이상이라 시작하지 않는다(검색 문서나 외부 ID가 겹친다)")
        return {row[0]: json.loads(row[1]) for row in rows}


def compact(name: str) -> str:
    return name.replace(" ", "").lower()


def check(hard: dict, work: dict) -> tuple[str, str]:
    """작품의 DB 속성이 정답 조건을 통과하는지. ("pass"|"fail"|"unknown", 사유)를 돌려준다.

    평가 v4의 조건 변환(`conv_hard`)과 통과 판정(`apply_filters`)을 작품 하나에 적용한 것이다. 다른 점은 둘이다.
    v4는 조건이 걸린 값이 없으면 탈락으로 봤지만 여기서는 "unknown"이다(없는 값은 위반이 확인된 것이 아니다).
    v4가 조용히 버리던 값(모르는 장르 이름, 모르는 등급, 모르는 작품 묶음)도 뜻이 달라질 때는 "unknown"이다.
    위반이 하나라도 확인되면 다른 조건을 확인할 수 없어도 "fail"이다. 사유에는 조건 이름만 넣는다.
    """
    failed: list[str] = []
    unknown: list[str] = []

    def judge(name: str, verdict: bool | None) -> None:
        if verdict is None:
            unknown.append(name)
        elif not verdict:
            failed.append(name)

    def bounded(name: str, value: int | None, low: int | None, high: int | None) -> None:
        if low is None and high is None:
            return
        if value is None:
            unknown.append(name)
        elif (low is not None and value < low) or (high is not None and value > high):
            failed.append(name)

    try:
        extra = sorted(set(hard) - KNOWN_KEYS)
        if any(
            hard[key] is not None and hard[key] is not False and hard[key] != "" and hard[key] != [] for key in extra
        ):
            unknown.append("모르는 조건")
        media, tv_types, group = text(hard, "media_type"), set(texts(hard, "tv_type_any")), text(hard, "content_group")
        numbers = {key: whole(hard, key) for key in INT_KEYS}
        genre_keys = {key: [GENRE_ALIAS.get(n, n) for n in texts(hard, key)] for key in ("genres_any", "genres_all")}
        genre_keys["genres_none"] = [GENRE_ALIAS.get(n, n) for n in texts(hard, "genres_none")]
        countries = [code.upper() for code in texts(hard, "origin_country_any")]
        language = hard.get("original_language")  # 문자열 하나 또는 목록. 빈 문자열은 조건 없음이다
        languages = (
            [] if language == "" else [language] if isinstance(language, str) else texts(hard, "original_language")
        )
        ratings = texts(hard, "certification_any", numbers=True)
        people = {compact(name) for name in texts(hard, "cast_names_any")}
        otts = [code for key, code in OTT_CODES.items() if flag(hard, key)]
    except ValueError:
        return "unknown", "조건 값의 자료형이 다르다"

    names = {name for genre_id in work["genre_ids"] for name in GENRE_NAMES.get(genre_id, ())}
    known = {name for values in GENRE_NAMES.values() for name in values}
    is_tv = work["media_type"] == "tv"
    # TV 종류. tv_type이 DB에 없으면 장르로 예능이 확인될 때만 정해지고, 그 밖에는 알 수 없다(None)
    typed = work["tv_type"]
    variety: bool | None = False
    series: bool | None = False
    if is_tv:
        if typed in ("Reality", "Talk Show") or names & {"리얼리티", "토크쇼"}:
            variety = True
        elif typed:
            series = typed in ("Scripted", "Miniseries")
        else:
            variety = series = None

    judge("성인물", not work["is_adult"])
    kind = media
    if media == "tv" and tv_types:
        kind = (
            "variety"
            if tv_types <= {"Reality", "Talk Show"}
            else "series"
            if tv_types <= {"Scripted", "Miniseries"}
            else "tv"
        )
    if media == "movie":
        judge("media_type", work["media_type"] == "movie")
    elif media == "tv":
        judge("media_type", variety if kind == "variety" else series if kind == "series" else is_tv)
    elif media is not None:
        unknown.append("media_type")

    any_names = set(genre_keys["genres_any"])
    if group in ("documentary", "다큐멘터리"):
        any_names |= {"다큐멘터리"}
    elif group is not None:
        unknown.append("content_group")
    if any_names:
        # 모르는 이름은 어떤 작품에도 붙지 않는다. 아는 이름으로 통과가 확인되면 통과이고, 아니면 확인할 수 없다
        judge("genres_any", True if names & any_names else None if any_names - known else False)
    if genre_keys["genres_all"]:
        wanted = set(genre_keys["genres_all"])
        judge("genres_all", False if (wanted & known) - names else None if wanted - known else True)
    if genre_keys["genres_none"]:
        banned = set(genre_keys["genres_none"])  # 모르는 이름은 작품에 있는지 확인할 수 없다
        judge("genres_none", False if names & banned else None if banned - known else True)

    if kind not in ("series", "variety"):  # 평가 v4 규칙 13: TV 시리즈·예능에는 러닝타임 조건을 걸지 않는다
        runtime = work["runtime"] if work["runtime"] else None  # 0은 값이 없는 것으로 본다
        bounded("runtime", runtime, numbers["runtime_min"], numbers["runtime_max"])
    bounded("seasons", work["seasons"], numbers["seasons_min"], numbers["seasons_max"])
    bounded("episodes", work["episodes"], numbers["episodes_min"], numbers["episodes_max"])
    year_max = numbers["release_year_max"]
    year = int(work["release_date"][:4]) if re.fullmatch(r"[0-9]{4}-.*", work["release_date"]) else None
    bounded("release_year", year, numbers["release_year_min"], None if (year_max or 0) > YEAR_CEILING else year_max)

    if ratings:
        mapped = [RATING.get(value.replace(" ", "")) for value in ratings]
        rank = RATING_RANK.get(work["certification"])
        if None in mapped or rank is None:
            unknown.append("certification_any")
        else:  # 평가 v4: 등급 목록은 "가장 높은 등급 이하"로 읽는다
            judge("certification_any", rank <= max(RATING_RANK[value] for value in mapped))
    if countries:
        judge("origin_country_any", bool(set(work["countries"]) & set(countries)) if work["countries"] else None)
    if languages:
        own = work["original_language"]
        judge("original_language", own in [value.lower() for value in languages] if own else None)
    if people:
        matched = bool({compact(name) for name in work["people"]} & people)
        # TV 제작자는 DB에 없다. TV 작품은 일치하지 않아도 위반으로 확정하지 않는다
        judge("cast_names_any", True if matched else None if is_tv else False)
    if otts:
        judge("ott", bool(set(work["otts"]) & set(otts)))

    if failed:
        return "fail", "|".join(failed)
    if unknown:
        return "unknown", "|".join(unknown)
    return "pass", ""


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
        "origin_country": ", ".join(raw["countries"]),
        "original_language": raw["original_language"],
        "release_date": raw["release_date"],
        "runtime": number("runtime"),
        "seasons": number("seasons"),
        "episodes": number("episodes"),
        "certification": raw["certification"],
        **{flag: code in raw["otts"] for flag, code in OTT_CODES.items()},
    }


# ---------------------------------------------------------------- 나누기와 프롬프트


def split(todo: list[Pair], questions: dict[str, dict], works: dict[str, dict]) -> dict:
    """쌍을 코드 판정·LLM 판정·판정 불가로 나눈다.

    조건을 확인할 수 없는 쌍은 판정 불가다(조건을 모르는 채로 3점을 주거나 LLM에 넘기지 않는다).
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
        elif key not in works:
            skipped.append((qid, key, "DB에 없는 작품"))
        else:
            verdict, reason = check(query["hard_filters"], works[key])
            if verdict == "fail":
                code.append((qid, key, 0))
            elif verdict == "unknown":
                skipped.append((qid, key, f"조건을 확인할 수 없다: {reason}"))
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

    물어보지 않은 작품, 0~3 밖의 점수, 모양이 다른 항목은 버린다. 물어본 작품이 응답에 두 번 나오면, 한쪽의 모양이
    틀렸더라도 그 작품은 받지 않는다(어느 쪽이 답인지 정할 수 없다).
    """
    items = answer.get("judgments") if isinstance(answer, dict) else None
    if not isinstance(items, list):
        return {}
    named = [item.get("content_key") for item in items if isinstance(item, dict)]
    twice = {key for key in named if isinstance(key, str) and named.count(key) > 1}
    found: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        key, score = item.get("content_key"), item.get("relevance_score")
        passed, violated = item.get("hard_filter_passed"), item.get("excluded_element_violated")
        if key not in asked or key in twice or type(score) is not int or not 0 <= score <= 3:
            continue
        if type(passed) is not bool or type(violated) is not bool:
            continue
        found[key] = 0 if (not passed or violated) else score
    return found


# ---------------------------------------------------------------- 모델 호출


class Gemini:
    """판정 모델 호출. 실제로 보내기 직전에 횟수를 세고, 승인한 횟수에 닿으면 보내지 않는다."""

    def __init__(
        self,
        key: str,
        model: str,
        thinking: str,
        cap: int,
        transport=None,
        sleep=time.sleep,
        *,
        schema: dict | None = None,
        system: str | None = None,
        max_output: int | None = None,
    ):
        """`schema`·`system`·`max_output`은 다른 판정(추천 이유)이 같은 호출부를 쓸 때 준다."""
        self.model, self.cap, self.sent, self.sleep = model, cap, 0, sleep
        self.tokens = {"input": 0, "output": 0, "unknown": 0}
        self.system = system
        self.config = {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": schema or SCHEMA,
            "thinkingConfig": THINKING[thinking],
        }
        if max_output:
            self.config["maxOutputTokens"] = max_output
        self.client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com",
            headers={"x-goog-api-key": key},
            transport=transport,
            timeout=60,
        )

    def ask(self, prompt: str) -> tuple[object, dict]:
        """(응답 JSON 또는 None, 호출 기록). 형식이 틀린 응답은 None이다(다시 보내지 않는다)."""
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": self.config}
        if self.system:
            body["systemInstruction"] = {"parts": [{"text": self.system}]}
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


def writable(path: Path, columns: tuple[str, ...] = JUDGMENT_COLUMNS) -> None:
    """판정 기록에 더할 수 있는 상태인지. 모의 실행과 본 실행 모두 모델에 보내기 전에 본다.

    형식(열 네 개, 마지막 줄바꿈)과 실제 쓰기 권한을 본다. 파일이 없으면 그 폴더에 만들 수 있는지를 본다.
    """
    if not path.exists():
        if not os.access(path.parent, os.W_OK | os.X_OK):
            raise SystemExit(f"판정 기록을 만들 수 없는 폴더라 더할 수 없다: {path.parent.name}")
        return
    with open(path, encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if tuple(header) != columns:
        raise SystemExit(f"판정 기록의 열이 {list(columns)}와 달라 더할 수 없다: {path.name}")
    if path.read_bytes()[-1:] != b"\n":
        raise SystemExit(f"판정 기록이 줄바꿈으로 끝나지 않아 더할 수 없다: {path.name}")
    try:  # 쓰기로 열어 본다(아무것도 쓰지 않는다)
        os.close(os.open(path, os.O_WRONLY | os.O_APPEND))
    except OSError:
        raise SystemExit(f"판정 기록에 쓸 권한이 없어 더할 수 없다: {path.name}") from None


def append(path: Path, rows: list[tuple], columns: tuple[str, ...] = JUDGMENT_COLUMNS) -> None:
    """판정 기록 끝에 한 번에 더한다. 있는 줄은 건드리지 않는다. 파일이 없으면 열 이름부터 쓴다.

    묶음 전체를 한 번의 쓰기로 넣는다. 다 쓰지 못했거나 쓰는 중에 오류·Ctrl+C로 멈추면 쓰기 전 상태로 되돌린다:
    있던 파일은 쓰기 전 길이로, 이번에 만든 파일은 지운다. 되돌릴 수 있는 것은 파이썬 예외로 돌아오는 중단까지다.
    프로세스가 강제로 종료되면(SIGTERM·SIGKILL, 전원) 끊긴 줄이 남을 수 있고, 그때는 다음 실행이 시작 전
    검사에서 멈춘다.
    """
    if not rows:
        return
    writable(path, columns)
    fresh = not path.exists()
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    if fresh:
        writer.writerow(columns)
    writer.writerows(rows)
    payload = buffer.getvalue().encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        before = os.fstat(descriptor).st_size
        try:
            written = os.write(descriptor, payload)
            if written != len(payload):
                raise OSError("판정 기록을 끝까지 쓰지 못했다")
            os.fsync(descriptor)
        except BaseException:
            os.ftruncate(descriptor, before)
            if fresh:
                os.unlink(path)
            raise
    finally:
        os.close(descriptor)


def lock(path: Path) -> int:
    """판정 기록을 이 실행이 혼자 쓰도록 잠근다. 다른 실행이 쓰는 중이면 시작하지 않는다. 프로세스가 끝나면 풀린다."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        raise SystemExit("다른 판정 실행이 같은 판정 기록을 쓰는 중이다") from None
    return descriptor


def standard(model: str, thinking: str, rubric_sha: str, questions_sha: str) -> dict:
    """판정 기록 하나가 지켜야 하는 기준. 문항 파일도 기준이다: 판정은 문항 번호로 찾으므로, 문항 파일이 바뀌면
    같은 번호의 옛 판정이 다른 질문에 쓰일 수 있다."""
    return {"model": model, "thinking": thinking, "rubric": rubric_sha, "questions": questions_sha}


def check_standard(meta: Path, judgments: Path, now: dict) -> bool:
    """판정 기록이 이번 실행과 같은 기준으로 만든 것인지 본다. 기준 파일을 새로 써야 하면 True를 돌려준다.

    한 판정 기록에 다른 모델·설정·기준의 점수를 섞지 않는다. 판정 기록은 있는데 기준 파일이 없으면 어떤 기준으로
    만든 기록인지 알 수 없으므로 시작하지 않는다(이어 쓰려면 기준 파일을 직접 만들어 둔다. eval/README.md).
    """
    if not meta.is_file():
        if judgments.is_file():
            raise SystemExit(f"판정 기록은 있는데 기준 파일({META_FILE})이 없어 어떤 기준의 기록인지 알 수 없다")
        return True
    try:
        saved = strict_json(meta.read_text(encoding="utf-8"))
    except ValueError:
        raise invalid(meta.name, None, "JSON이 아니거나 같은 키가 두 번 있다") from None
    different = [key for key in now if not isinstance(saved, dict) or saved.get(key) != now[key]]
    if different:
        raise SystemExit(f"판정 기록의 기준이 이번 실행과 달라 섞지 않는다: {different}")
    return False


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
                except Refused as exc:
                    stopped = f"모델이 요청을 거절했다(HTTP {exc.args[0]})"
                except ValueError as exc:  # 판정 기준에 없는 유형 등 이 문항의 문제
                    log({"group": index, "qid": qid, "round": round_number, "asked": waiting, "error": str(exc)})
                    break
                if stopped:  # 보내지 못했거나 거절된 요청도 기록에 남긴다
                    log({"group": index, "qid": qid, "round": round_number, "asked": waiting, "stopped": stopped})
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
    # 잠금 파일과 기준 파일은 판정 기록의 실제 위치(링크를 따라간 곳) 옆에 둔다. 다른 폴더에서 링크로 같은 기록을
    # 가리켜도 같은 잠금과 같은 기준을 쓰게 된다
    judgments = inside(data, data / "judgments.csv")
    meta = inside(data, judgments.with_name(META_FILE))
    inputs = {"questions": inside(data, data / "questions.csv"), "rubric": inside(data, data / RUBRIC_FILE)}
    if a.search_run:
        inputs["pairs"] = inside(data, data / "out" / a.search_run / "results.jsonl")
        inputs["searchSummary"] = inside(data, data / "out" / a.search_run / "summary.json")
    else:
        inputs["pairs"] = inside(data, data / a.pairs)
    for name, path in inputs.items():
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

    # 여기서부터 끝까지 판정 기록을 혼자 쓴다. 기록을 읽는 것도 잠근 뒤에 한다(두 실행이 같은 쌍을 두 번 판정하지 않게)
    guard = lock(inside(data, judgments.with_name(LOCK_FILE)))
    try:
        return run(a, data, out, judgments, meta, inputs, cap, database, transport)
    finally:
        os.close(guard)


def run(a, data: Path, out: Path, judgments: Path, meta: Path, inputs: dict, cap: int, database, transport) -> int:
    # 입력 파일은 한 번씩만 읽는다. 검사한 내용, 판정에 쓰는 내용, 요약에 남기는 해시가 같은 바이트에서 나온다
    hashes: dict[str, str] = {}
    raw, hashes["questions"] = snapshot(inputs["questions"])
    questions = {q["qid"]: q for q in load_questions(inputs["questions"], raw)}
    rubric, hashes["rubric"] = load_rubric(inputs["rubric"])
    rubric_sha = hashes["rubric"]
    raw, hashes["pairs"] = snapshot(inputs["pairs"])
    if a.search_run:
        rows = search_rows(inputs["pairs"], raw)
        raw, hashes["searchSummary"] = snapshot(inputs["searchSummary"])
        finished(inputs["searchSummary"], rows, hashes["questions"], raw)
        pairs = search_pairs(rows)
    else:
        pairs = load_pairs(inputs["pairs"], raw)
    writable(judgments)
    now = standard(a.model, a.thinking, rubric_sha, hashes["questions"])
    new_meta = check_standard(meta, judgments, now)
    judged, before = {}, None
    if judgments.is_file():
        raw, before = snapshot(judgments)
        judged = load_judgments(judgments, raw)
    todo = remaining(pairs, questions, judged)

    catalog = Catalog(database or Database(a.docker, a.database, a.vector_schema))
    works = catalog.works([key for _, key in todo])
    plan = split(todo, questions, works)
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
    packets = {key: packet(key, works[key]) for _, keys in plan["groups"] for key in keys}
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
        "standard": now,
        "cap": cap,
        "inputs": hashes,
        "judgmentsBefore": before,
        "script": digest(Path(__file__)),
        "counts": counts,
        "skipped": [{"qid": qid, "content_key": key, "reason": reason} for qid, key, reason in plan["skipped"]],
        "groups": [{"qid": qid, "pairs": len(keys)} for qid, keys in plan["groups"]],
    }
    left: list[Pair] = []
    stopped = ""
    if not a.dry_run:
        if new_meta:
            meta.write_text(json.dumps(now, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        append(judgments, [(qid, key, score, "code") for qid, key, score in plan["code"]])
        model = Gemini(os.environ[KEY_ENV], a.model, a.thinking, cap, transport)
        with open(out / "calls.jsonl", "a", encoding="utf-8") as handle:

            def log(record: dict) -> None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

            left, stopped = run_groups(
                plan["groups"], questions, rubric, packets, model, lambda rows: append(judgments, rows), log
            )
        if judgments.is_file():  # 더할 것이 없었으면 파일이 없을 수 있다
            load_judgments(judgments)  # 더한 뒤에도 판정 기록이 형식에 맞는지 본다
        summary |= {"sent": model.sent, "tokens": model.tokens}
        summary |= {"judgmentsAfter": digest(judgments) if judgments.is_file() else None}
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
    # 판정 불가가 있으면 모의 실행도 실패로 끝낸다(확인하지 못한 쌍이 있는데 정상으로 읽지 않게)
    return 0 if not plan["skipped"] and not left and not stopped else 1


if __name__ == "__main__":
    raise SystemExit(main())
