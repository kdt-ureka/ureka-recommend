"""후속 요청 끝까지 연결 평가의 채점 도구(이슈 #107).

`eval/fe_run.py`가 남긴 결과를 문항의 정답과 대조한다. 모델을 부르지 않는다(무료). 턴마다:

1. 응답 종류(`responseType`)와 해석의 최종 조건(`interpretation.filters`)이 정답과 같은가
2. 추천 작품이 조건을 실제로 지키는가: content DB 메타데이터로 제외 장르·나라·원어·제목, 매체, 영화 시간,
   포함 장르·나라·원어를 대조한다
3. 이번 턴에 풀린 조건의 말(`releasedWords`)이 검색 문장(`semanticQuery`)에 남았는가
4. 편수·부족·오류·처리 시간

결과는 `<data>/out/<run>/score-<name>.jsonl`·`.json`에만 남기고 화면에는 수만 찍는다. 관련성 판정은 별도다.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.genres import MOVIE_IDS, TV_EXTRA_IDS, TV_REPLACEMENT_IDS
from eval.fe_run import DATASET, RUN_NAME, load_dataset
from eval.search_eval import data_folder, inside

FILTER_KEYS = (
    "media", "genresAny", "genresAll", "genresNone", "runtimeMin", "runtimeMax", "kidsSafe", "ratingMax",
    "countries", "languages", "countriesNone", "languagesNone", "releaseYearMin", "releaseYearMax",
    "seasonsMin", "seasonsMax", "episodesMin", "episodesMax", "people", "referenceTitles", "excludeTitles", "scopeNote",
)  # fmt: skip
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


# 서비스는 장르 이름 하나를 영화 번호와 TV 번호로 함께 적는다(app.genres.any_ids). 정답은 번호 하나로 적을 수 있어
# 같은 장르로 보려면 맞춰야 한다. 하나라도·빼기 칸은 영화 번호에 그 장르의 TV 번호를 더하고,
# 모두 포함 칸은 TV에서 대신 쓰는 번호로 모은다(SF·판타지처럼 TV에서 한 번호인 장르는 구분하지 않는다).
_TV_EXTRA_BY_MOVIE = {MOVIE_IDS[name]: ids for name, ids in TV_EXTRA_IDS.items() if name in MOVIE_IDS}
_TV_REPLACE_BY_MOVIE = {MOVIE_IDS[name]: tv_id for name, tv_id in TV_REPLACEMENT_IDS.items()}


def genre_set(ids) -> set:
    out = set(ids or [])
    for genre_id in list(out):
        out.update(_TV_EXTRA_BY_MOVIE.get(genre_id, []))
    return out


def genre_all_set(ids) -> set:
    return {_TV_REPLACE_BY_MOVIE.get(genre_id, genre_id) for genre_id in ids or []}


def normalize(filters: dict | None) -> dict:
    """비교용: 정해진 칸만, 빈 값은 없음으로, 목록은 순서를 무시한다."""
    out = {}
    for key in FILTER_KEYS:
        value = (filters or {}).get(key)
        if value is None or value == [] or value is False and key != "kidsSafe":
            continue
        if key in ("genresAny", "genresNone"):
            value = genre_set(value)
        elif key == "genresAll":
            value = genre_all_set(value)
        out[key] = sorted(value, key=str) if isinstance(value, (list, set)) else value
    return out


def filter_diff(expected: dict, actual: dict | None) -> list[str]:
    want, got = normalize(expected), normalize(actual)
    return sorted(key for key in set(want) | set(got) if want.get(key) != got.get(key))


def media_ok(media: str | None, row: dict) -> bool:
    if media is None:
        return True
    if media == "movie":
        return row["media_type"] == "movie"
    if media == "variety":
        return row["content_type"] == "VARIETY"
    if media == "series":
        return row["media_type"] == "tv" and row["content_type"] != "VARIETY"
    return row["media_type"] == "tv"  # tv


def violations(filters: dict, must_not: dict, row: dict) -> list[str]:
    """작품 하나가 최종 조건을 어긴 점. row는 content DB에서 읽은 작품 정보다."""
    out = []
    genres, countries = set(row["genres"]), set(row["countries"])
    language = row["language"]
    if genre_set(filters.get("genresNone")) & genres or genre_set(must_not.get("genres")) & genres:
        out.append("genreExcluded")
    if set(filters.get("countriesNone") or []) & countries or set(must_not.get("countries") or []) & countries:
        out.append("countryExcluded")
    excluded_languages = set(filters.get("languagesNone") or []) | set(must_not.get("languages") or [])
    if language and language in excluded_languages:
        out.append("languageExcluded")
    titles = {t.strip().lower() for t in (must_not.get("titles") or []) + (filters.get("excludeTitles") or [])}
    if row["title"].strip().lower() in titles or (row["original_title"] or "").strip().lower() in titles:
        out.append("titleExcluded")
    if not media_ok(filters.get("media"), row):
        out.append("media")
    if filters.get("genresAny") and not genre_set(filters["genresAny"]) & genres:
        out.append("genresAny")
    if filters.get("genresAll") and not genre_all_set(filters["genresAll"]) <= genre_all_set(genres):
        out.append("genresAll")
    if filters.get("countries") and not set(filters["countries"]) & countries:
        out.append("countries")
    if filters.get("languages") and language not in set(filters["languages"]):
        out.append("languages")
    runtime = row["runtime"]
    if row["media_type"] == "movie" and runtime is not None:
        if filters.get("runtimeMax") is not None and runtime > filters["runtimeMax"]:
            out.append("runtimeMax")
        if filters.get("runtimeMin") is not None and runtime < filters["runtimeMin"]:
            out.append("runtimeMin")
    return out


def residue(words: list[str], interpretation: dict | None) -> list[str]:
    query = ((interpretation or {}).get("semanticQuery") or "").replace(" ", "")
    return [word for word in words if word.replace(" ", "") and word.replace(" ", "") in query]


def content_rows(container: str, ids: list[str]) -> dict[str, dict]:
    ids = sorted({value for value in ids if value and UUID.fullmatch(value)})
    if not ids:
        return {}
    listed = ",".join(f"'{value}'" for value in ids)
    query = (
        "SELECT row_to_json(r) FROM (SELECT c.content_id, c.title, c.original_title, c.media_type, c.content_type, "
        "c.original_language AS language, md.runtime_minutes AS runtime, "
        "COALESCE((SELECT array_agg(g.genre_id) FROM catalog.content_genres g WHERE g.content_id = c.content_id), "
        "'{}') AS genres, "
        "COALESCE((SELECT array_agg(k.country_code) FROM catalog.content_countries k "
        "WHERE k.content_id = c.content_id), '{}') AS countries "
        "FROM catalog.contents c LEFT JOIN catalog.movie_details md ON md.content_id = c.content_id "
        f"WHERE c.content_id IN ({listed})) r"
    )
    done = subprocess.run(
        ["docker", "exec", container, "psql", "-U", "ureka", "-d", "content_db", "-At", "-c", query],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if done.returncode != 0:
        raise SystemExit("content_db 조회 실패")
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    return {row["content_id"]: row for row in rows}


def score_turn(expect: dict, result: dict, contents: dict[str, dict]) -> dict:
    interpretation = result.get("interpretation")
    type_ok = result.get("responseType") == expect["responseType"]
    # 안내 턴의 조건은 검색에 쓰이지 않는다. 응답 종류만 맞으면 조건 정답으로 본다(L-286).
    notice = expect["responseType"] != "RECOMMEND"
    diff = [] if notice else filter_diff(expect["filters"], (interpretation or {}).get("filters"))
    per_item = []
    for content_id in result.get("contentIds") or []:
        row = contents.get(content_id)
        per_item.append(violations(expect["filters"], expect["mustNotInResults"], row) if row else ["unknownContent"])
    return {
        "typeOk": type_ok,
        "filtersOk": type_ok and not diff,
        "filterDiff": diff,
        "count": len(result.get("contentIds") or []),
        "violations": per_item,
        "violated": any(per_item),
        "residue": residue(expect["releasedWords"], interpretation),
        "error": result.get("error"),
        "seconds": result.get("seconds"),
        "shortage": result.get("shortage"),
    }


def summarize(scored: list[dict]) -> dict:
    turns = len(scored)
    by_group: dict[str, Counter] = defaultdict(Counter)
    kinds: Counter = Counter()
    for item in scored:
        group = by_group[item["group"]]
        group["turns"] += 1
        group["filtersOk"] += item["filtersOk"]
        group["violated"] += item["violated"]
        for found in item["violations"]:
            kinds.update(found)
    seconds = sorted(item["seconds"] for item in scored if isinstance(item.get("seconds"), (int, float)))
    return {
        "turns": turns,
        "typeOk": sum(item["typeOk"] for item in scored),
        "filtersOk": sum(item["filtersOk"] for item in scored),
        "violatedTurns": sum(item["violated"] for item in scored),
        "violationKinds": dict(kinds),
        "residueTurns": sum(bool(item["residue"]) for item in scored),
        "errors": sum(item["error"] is not None for item in scored),
        "shortageTurns": sum(bool(item["shortage"]) for item in scored),
        "secondsMedian": statistics.median(seconds) if seconds else None,
        "secondsMax": seconds[-1] if seconds else None,
        "byGroup": {name: dict(counts) for name, counts in sorted(by_group.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="후속 요청 끝까지 연결 평가 채점(무료)")
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--score", required=True, help="채점 이름. score-<이름>.jsonl·.json으로 남긴다")
    parser.add_argument("--docker", default="ureka-postgres-1")
    a = parser.parse_args()
    if not (RUN_NAME.fullmatch(a.run) and RUN_NAME.fullmatch(a.score)):
        raise SystemExit("실행·채점 이름은 영문·숫자·.-_만(경로 불가)")
    data = data_folder(Path(a.data))
    rows = {row["cid"]: row for row in load_dataset(inside(data, data / DATASET), set())}
    out = inside(data, data / "out" / a.run)
    target = out / f"score-{a.score}.jsonl"
    if target.exists():
        raise SystemExit("같은 이름의 채점 결과가 이미 있다")
    results = [
        json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    contents = content_rows(a.docker, [cid for result in results for cid in result.get("contentIds") or []])
    scored = []
    for result in results:
        if "setupError" in result:
            continue
        expect = rows[result["cid"]]["turns"][result["turn"] - 1]["expect"]
        scored.append(
            {"cid": result["cid"], "group": result["group"], "turn": result["turn"]}
            | score_turn(expect, result, contents)
        )
    summary = summarize(scored)
    summary["setupErrors"] = sum("setupError" in result for result in results)
    with target.open("w", encoding="utf-8") as handle:
        for item in scored:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (out / f"score-{a.score}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"턴 {summary['turns']}개: 조건 정답 {summary['filtersOk']}, 조건 위반 턴 {summary['violatedTurns']}, "
        f"검색 문장 잔존 {summary['residueTurns']}, 오류 {summary['errors']} → {target}"
    )


if __name__ == "__main__":
    sys.exit(main())
