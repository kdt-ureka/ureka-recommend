"""검색 평가: 정답 조건과 질문 벡터를 넣었을 때 rag.search_contents_v2가 정답 작품을 돌려주는지 잰다.

해석(LLM)과 추천 이유 생성은 거치지 않는다. 모델을 부르지 않으므로 비용이 없다. 질문 벡터는 미리 저장한 파일에서만
읽고, 파일에 없는 질문이 있으면 임베딩하지 않고 멈춘다. 사용법과 준비물은 eval/README.md.

정답표·질문 벡터·판정 기록·결과는 저장소에 넣지 않는다(TMDB 데이터 포함). 저장소 안의 경로를 주면 시작하지 않는다.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from app import genres
from app.mapping import PROFILE
from app.search_v2 import CONTRACT_VERSION, POLICY_VERSION, RATING_RANK, validate_body

REPO = Path(__file__).resolve().parents[1]
DSN_ENV = "EVAL_PG_DSN"
MAPPING_VERSION = "genre-map-v1"
GENRE_ALIAS = {"Adventure": "모험", "Fantasy": "판타지"}  # 정답표에 영어로 적힌 장르
RATING = {"전체관람가": "ALL", "ALL": "ALL", "12": "12", "12세": "12", "15": "15", "15세": "15", "19": "19"}
RATING["청소년관람불가"] = "19"
OTT_CODES = {
    "on_netflix": "netflix",
    "on_watcha": "watcha",
    "on_disney_plus": "disney",
    "on_tving": "tving",
    "on_wavve": "wavve",
}
INT_KEYS = (
    "runtime_min",
    "runtime_max",
    "seasons_min",
    "seasons_max",
    "episodes_min",
    "episodes_max",
    "release_year_min",
    "release_year_max",
)
METRICS = ("P@10", "P@10(정답표만)", "nDCG@10", "Hit@10", "MRR@10", "Recall@20")
Search = Callable[[list[float], dict], dict]


# ---------------------------------------------------------------- 정답 조건 → 검색 입력


def convert(hard: dict, providers: dict[str, str]) -> tuple[dict, list[str], list[str]]:
    """정답표의 hard_filters를 (v2 filters, OTT 제공자 ID, 옮기지 못한 조건)으로 바꾼다.

    옮기지 못한 조건은 조용히 버리지 않고 이름을 돌려줘 결과에 남긴다(예: TMDB 장르에 없는 "스포츠").
    """
    filters: dict = {}
    lost: list[str] = []
    media, tv_types = hard.get("media_type"), set(hard.get("tv_type_any") or [])
    if media == "movie":
        filters["media"] = "movie"
    elif media == "tv":
        if tv_types and tv_types <= {"Reality", "Talk Show"}:
            filters["media"] = "variety"
        elif tv_types and tv_types <= {"Scripted", "Miniseries"}:
            filters["media"] = "series"
        else:
            filters["media"] = "tv"
    tv = filters.get("media") in ("tv", "series", "variety")

    any_names = [GENRE_ALIAS.get(name, name) for name in hard.get("genres_any") or []]
    if hard.get("content_group") in ("documentary", "다큐멘터리"):
        any_names.append("다큐멘터리")
    all_names = [GENRE_ALIAS.get(name, name) for name in hard.get("genres_all") or []]
    lost += [f"genre:{name}" for name in [*any_names, *all_names] if name not in genres.COMMON_GENRES]
    any_names = [name for name in any_names if name in genres.COMMON_GENRES]
    all_names = [name for name in all_names if name in genres.COMMON_GENRES]
    if any_names:
        filters["genres_any"] = genres.any_ids(any_names, tv)
    if all_names:
        filters["genres_all"] = genres.all_ids(all_names, tv)

    for key in INT_KEYS:
        if hard.get(key) not in (None, "", []):
            filters[key] = int(hard[key])
    if hard.get("origin_country_any"):
        filters["countries"] = list(hard["origin_country_any"])
    language = hard.get("original_language")
    if language:
        filters["languages"] = [language] if isinstance(language, str) else list(language)
    ratings = []
    for value in hard.get("certification_any") or []:
        rating = RATING.get(str(value).replace(" ", ""))
        if rating is None:
            lost.append(f"certification:{value}")
        else:
            ratings.append(rating)
    if ratings:
        filters["rating_max"] = max(ratings, key=RATING_RANK.__getitem__)
    if hard.get("cast_names_any"):
        filters["people"] = list(hard["cast_names_any"])

    otts = []
    for key, code in OTT_CODES.items():
        if hard.get(key) is True:
            if code in providers:
                otts.append(providers[code])
            else:
                lost.append(f"ott:{code}")
    return filters, otts, lost


def build_spec(filters: dict, otts: list[str], limit: int) -> dict:
    """취향 가산점·제외 목록 없이 정답 조건만 넣은 p_spec. 서비스 어댑터와 같은 입력 검사를 통과해야 한다."""
    spec = {
        "contract_version": CONTRACT_VERSION,
        "mapping_version": MAPPING_VERSION,
        "policy_version": POLICY_VERSION,
        "embedding_profile": PROFILE,
        "filter_groups": [],
        "filters": filters,
        "ott_provider_ids": otts,
        "excluded_content_ids": [],
        "preference": {"genre_ids": [], "release_date_ranges": [], "genre_enabled": False, "era_enabled": False},
        "region": "KR",
        "offer_type": "flatrate",
        "relevance_limit": limit,
        "famous_limit": 5,
    }
    validate_body(spec)
    return spec


def unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm or not math.isfinite(norm):
        raise ValueError("질문 벡터의 크기가 0이거나 유한하지 않다")
    return [x / norm for x in vector]


# ---------------------------------------------------------------- 지표


def ndcg(relevances: list[float], k: int = 10) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(relevances[:k]))
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(relevances, reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def score(ranked: list[str], gold: set[str], judged: dict[str, int]) -> dict:
    """한 문항의 지표. `ranked`는 검색이 돌려준 순서, `judged`는 이 문항의 작품별 판정 점수(0~3).

    맞음 = 정답표 작품이거나 판정 2점 이상. 판정 기록이 없는 작품은 틀림으로 세므로 P@10·nDCG@10은 하한이다.
    P@10(정답표만)·Hit@10·MRR@10·Recall@20은 정답표만 쓴다. P@10의 분모는 결과가 10편보다 적어도 10이다.
    """
    top10 = ranked[:10]
    okay = [key in gold or judged.get(key, -1) >= 2 for key in top10]
    hit = [key in gold for key in ranked]
    return {
        "P@10": sum(okay) / 10,
        "P@10(정답표만)": sum(hit[:10]) / 10,
        "nDCG@10": ndcg([float(x) for x in okay]),
        "Hit@10": float(any(hit[:10])),
        "MRR@10": next((1 / (i + 1) for i, found in enumerate(hit[:10]) if found), 0.0),
        "Recall@20": sum(hit[:20]) / len(gold) if gold else 0.0,
        "판정 커버리지": sum(key in gold or key in judged for key in top10) / len(top10) if top10 else None,
    }


def summarize(rows: list[dict]) -> dict:
    """문항별 결과의 평균. 오류가 난 문항도 0점으로 평균에 들어간다(빼면 수치가 좋아 보인다)."""
    covered = [row["판정 커버리지"] for row in rows if row["판정 커버리지"] is not None]
    block = {"문항": len(rows)}
    for name in METRICS:
        block[name] = round(sum(row[name] for row in rows) / len(rows), 3) if rows else None
    block["판정 커버리지"] = round(sum(covered) / len(covered), 3) if covered else None
    return block


# ---------------------------------------------------------------- 실행


def evaluate(
    questions: list[dict],
    vectors: dict[str, list[float]],
    judged: dict[tuple[str, str], int],
    providers: dict[str, str],
    known: set[str],
    search: Search,
    limit: int,
) -> tuple[list[dict], list[dict]]:
    """문항마다 검색을 한 번 부르고 (문항별 지표, 원본 결과)를 돌려준다. 검색 오류는 그 문항의 오류로 남긴다."""
    missing = [q["qid"] for q in questions if q["question"] not in vectors]
    if missing:
        raise SystemExit(f"질문 벡터가 없는 문항(임베딩하지 않고 멈춤): {missing}")
    rows, raw = [], []
    for q in questions:
        qid = q["qid"]
        gold = {key for key in q["relevant_content_keys"].split("|") if key}
        filters, otts, lost = convert(json.loads(q["structured_query"]).get("hard_filters") or {}, providers)
        spec = build_spec(filters, otts, limit)
        started = time.perf_counter()
        try:
            result, error = search(unit(vectors[q["question"]]), spec), ""
        except Exception as exc:  # 한 문항의 실패로 전체를 버리지 않는다. 오류 문항은 요약에 따로 적는다
            result, error = {}, f"{type(exc).__name__}: {str(exc)[:300]}"
        seconds = round(time.perf_counter() - started, 2)
        ranked = [c["content_key"] for c in result.get("relevance") or []]
        metadata = result.get("metadata") or {}
        rows.append(
            {
                "qid": qid,
                "유형": q.get("question_type", ""),
                "status": result.get("status", "error"),
                "결과 수": len(ranked),
                "후보 풀": metadata.get("semantic_pool_size"),
                **score(ranked, gold, {key: value for (owner, key), value in judged.items() if owner == qid}),
                "정답 수": len(gold),
                "DB에 없는 정답": len(gold - known),
                "옮기지 못한 조건": "|".join(lost),
                "초": seconds,
                "오류": error,
            }
        )
        raw.append(
            {
                "qid": qid,
                "filters": filters,
                "ott_provider_ids": otts,
                "relevance": ranked,
                "famous": [c["content_key"] for c in result.get("famous") or []],
                "metadata": metadata,
            }
        )
    return rows, raw


class Database:
    """복원한 content DB. `--docker <컨테이너>`면 그 안의 psql로, 아니면 환경 변수 EVAL_PG_DSN으로 접속한다."""

    def __init__(self, container: str | None, database: str, vector_schema: str):
        self.container, self.database, self.vector_schema = container, database, vector_schema
        self.dsn = os.environ.get(DSN_ENV, "")
        if not container and not self.dsn:
            raise SystemExit(f"DB 접속 방법이 없다: --docker <컨테이너> 또는 환경 변수 {DSN_ENV}")

    def rows(self, statement: str) -> list[list[str]]:
        """인자가 없는 고정 조회만 받는다."""
        if self.container:
            command = ["docker", "exec", "-i", self.container, "psql", "-U", "postgres", "-d", self.database]
            done = subprocess.run(
                [*command, "-At", "-F", "\t", "-q", "-v", "ON_ERROR_STOP=1"],
                input=statement,
                capture_output=True,
                text=True,
            )
            if done.returncode != 0:
                raise RuntimeError(done.stderr.strip()[:300])
            return [line.split("\t") for line in done.stdout.splitlines() if line]
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            return [[str(value) for value in row] for row in conn.execute(statement).fetchall()]

    def search(self, vector: list[float], spec: dict) -> dict:
        if self.container:
            text = json.dumps(spec, ensure_ascii=False)
            if "$spec$" in text:
                raise ValueError("조건에 구분자와 같은 글자가 있다")
            schema = '"' + self.vector_schema.replace('"', '""') + '"'
            statement = (
                f"select rag.search_contents_v2('{json.dumps(vector)}'::{schema}.vector, $spec${text}$spec$::jsonb);"
            )
            return json.loads(self.rows(statement)[0][0])
        import psycopg
        from psycopg import sql

        query = sql.SQL("SELECT rag.search_contents_v2(%s::{},%s::jsonb)").format(
            sql.Identifier(self.vector_schema, "vector")
        )
        with psycopg.connect(self.dsn) as conn:
            return conn.execute(query, (json.dumps(vector), json.dumps(spec))).fetchone()[0]


def outside_repo(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise SystemExit(f"평가 데이터와 결과는 저장소 밖에 둔다: {resolved}")
    return resolved


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="검색 평가(모델 호출 없음)")
    parser.add_argument("--data", required=True, help="정답표·질문 벡터·판정 기록이 있는 저장소 밖 폴더")
    parser.add_argument("--run", required=True, help="실행 이름. 결과는 <data>/out/<run>에 남는다")
    parser.add_argument("--docker", help="DB 컨테이너 이름(없으면 환경 변수 EVAL_PG_DSN)")
    parser.add_argument("--database", default="content_db")
    parser.add_argument("--vector-schema", default="catalog", help="pgvector가 설치된 스키마")
    parser.add_argument("--limit", type=int, default=20, help="relevance_limit. Recall@20을 재려면 20 이상")
    parser.add_argument("--only", default="", help="쉼표로 구분한 qid만 실행")
    a = parser.parse_args(argv)

    data = outside_repo(Path(a.data))
    out = data / "out" / a.run
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    inputs = {"questions": data / "questions.csv", "vectors": data / "query_vectors.json"}
    with open(inputs["questions"], encoding="utf-8-sig", newline="") as handle:
        questions = list(csv.DictReader(handle))
    if a.only:
        questions = [q for q in questions if q["qid"] in a.only.split(",")]
    if not questions:
        raise SystemExit("실행할 문항이 없다")
    vectors = json.loads(inputs["vectors"].read_text(encoding="utf-8"))
    judged: dict[tuple[str, str], int] = {}
    if (data / "judgments.csv").is_file():  # 없어도 된다. 없으면 P@10은 정답표만 쓴 값과 같다
        inputs["judgments"] = data / "judgments.csv"
        with open(inputs["judgments"], encoding="utf-8-sig", newline="") as handle:
            judged = {(row["qid"], row["content_key"]): int(row["score"]) for row in csv.DictReader(handle)}

    db = Database(a.docker, a.database, a.vector_schema)
    providers = dict(db.rows("select code, ott_provider_id::text from catalog.ott_providers where is_active"))
    known = {
        row[0]
        for row in db.rows("select media_type||':'||external_id from catalog.content_external_ids where source='tmdb'")
    }
    searchable = db.rows("select count(*) from catalog.contents where is_searchable")[0][0]
    rows, raw = evaluate(questions, vectors, judged, providers, known, db.search, a.limit)

    out.mkdir(parents=True)
    with open(out / "per_question.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "results.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in raw)
    types = list(dict.fromkeys(row["유형"] for row in rows))
    seconds = sorted(row["초"] for row in rows)
    summary = {
        "run": a.run,
        "limit": a.limit,
        "contract": CONTRACT_VERSION,
        "policy": POLICY_VERSION,
        "mapping": MAPPING_VERSION,
        "inputs": {name: digest(path) for name, path in inputs.items()},
        "script": digest(Path(__file__)),
        "searchableContents": int(searchable),
        "errors": [row["qid"] for row in rows if row["오류"]],
        "empty": [row["qid"] for row in rows if not row["결과 수"] and not row["오류"]],
        "lostConditions": {row["qid"]: row["옮기지 못한 조건"] for row in rows if row["옮기지 못한 조건"]},
        "전체": summarize(rows),
        "유형별": {name: summarize([row for row in rows if row["유형"] == name]) for name in types},
        "seconds": {"p50": seconds[len(seconds) // 2], "max": seconds[-1]},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: summary[key] for key in ("run", "errors", "empty", "lostConditions", "전체")}, ensure_ascii=False
        )
    )
    print(f"결과: {out}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
