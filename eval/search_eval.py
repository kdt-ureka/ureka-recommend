"""검색 평가: 정답 조건과 질문 벡터를 넣었을 때 rag.search_contents_v2가 정답 작품을 돌려주는지 잰다.

해석(LLM)과 추천 이유 생성은 거치지 않는다. 모델을 부르지 않으므로 비용이 없다. 질문 벡터는 미리 저장한 파일에서만
읽고, 파일에 없는 질문이 있으면 임베딩하지 않고 멈춘다. 사용법과 준비물은 eval/README.md.

튜닝 실험(#93): `--policy`로 다른 재정렬 정책을, `--pool`로 다른 의미 후보 수를 고를 수 있다. 둘 중 하나라도
주면 평가자가 로컬 DB에 직접 만든 실험용 함수 사본을 부른다(저장소에는 넣지 않는다, 만드는 법은 README). 옵션이
없으면 서비스와 같은 정책·함수로 돈다.

정답표·질문 벡터·판정 기록·결과는 저장소에 넣지 않는다(TMDB 데이터 포함). 데이터 폴더가 git 저장소 안이거나 입력·결과의
실제 위치(링크를 따라간 곳)가 데이터 폴더 밖이면 시작하지 않는다. 화면에는 수치를 찍지 않고 파일에만 남긴다.
"""

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from app import genres
from app.candidates import CONTENT_KEY, CandidateSet
from app.mapping import PROFILE
from app.search_v2 import CONTRACT_VERSION, POLICY_VERSION, RATING_RANK, check_order, parse_result, validate_body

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
KNOWN_KEYS = frozenset(
    {"media_type", "tv_type_any", "content_group", "genres_any", "genres_all", "genres_none", "cast_names_any"}
    | {"origin_country_any", "original_language", "certification_any", *INT_KEYS, *OTT_CODES}
)
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
POLICY_NAME = RUN_NAME  # SQL 문장에 그대로 넣으므로 같은 좁은 글자만 받는다
METRICS = ("P@3", "P@10", "P@10(정답표만)", "nDCG@10", "Hit@10", "MRR@10", "Recall@20")
# 인지도(#93). 판정은 "질문에 맞는가"만 보므로, 인기도 가중치의 효과는 결과에 덜 알려진 작품이 얼마나 있는지로
# 따로 본다. 결과가 없는 문항(오류·빈 결과)은 값이 없고 평균에서 빠진다. 정확도와 달리 0으로 셀 값이 없기 때문이다
FAME = ("10표 미만(상위 3)", "10표 미만(상위 10)", "투표 수 중앙값(상위 10)")
OBSCURE_VOTES = 10
SERVICE_POOL = 100  # 서비스 함수의 의미 후보 수(정의서 17의 4절). 실험용 함수만 다른 값을 받는다
# 서비스 함수의 사본: 후보 수를 세 번째 인자로 받고, 비활성 정책도 받는다(정책 표는 식마다 활성 정책을 하나만 허용해
# 실험 정책을 활성으로 넣을 수 없다). 만드는 법은 README
EXPERIMENT_FUNCTION = "search_contents_v2_exp"
SCORE_TOLERANCE = 1e-9  # 서비스 검사(app.search_v2.TOLERANCE)와 같다
Search = Callable[[list[float], dict], object]
Parse = Callable[[object, dict], CandidateSet]


# ---------------------------------------------------------------- 정답 조건 → 검색 입력


def strict_json(text: str) -> object:
    """JSON을 읽되 조용히 값이 바뀌는 두 경우를 거절한다: 같은 키가 두 번 나옴(뒤 값이 앞 값을 덮는다), NaN·Infinity."""

    def pairs(items: list[tuple[str, object]]) -> dict:
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("JSON 객체에 같은 키가 두 번 있다")
        return dict(items)

    def constant(name: str) -> None:
        raise ValueError("JSON에 NaN·Infinity가 있다")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def empty(value: object) -> bool:
    """이 코드가 모르는 키에서 "값 없음"으로 볼 것. 0은 값이다(0 == False라서 목록 비교로 쓰지 않는다).

    아는 키에는 쓰지 않는다. 아는 키는 아래 판독 함수가 키마다 받을 자료형을 정하고, 그 밖의 값은 ValueError다.
    """
    return value is None or value is False or (isinstance(value, str | list) and len(value) == 0)


def wrong(key: str) -> ValueError:
    return ValueError(f"조건 값의 자료형이 다르다: {key}")  # 값은 싣지 않는다(정답표 내용이 화면·로그에 남지 않게)


def whole(hard: dict, key: str) -> int | None:
    """정수 조건. 없음 = null·빈 문자열. 정수나 숫자로만 된 문자열만 받는다(true·false·120.9는 오류)."""
    value = hard.get(key)
    if value is None or value == "":
        return None
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}", value):
        return int(value)
    raise wrong(key)


def text(hard: dict, key: str) -> str | None:
    """문자열 조건. 없음 = null·빈 문자열."""
    value = hard.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    raise wrong(key)


def texts(hard: dict, key: str, numbers: bool = False) -> list[str]:
    """문자열 목록 조건. 없음 = null·빈 목록. 원소는 빈 문자열이 아닌 문자열(`numbers`면 정수도)이어야 한다."""
    value = hard.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise wrong(key)
    for item in value:
        if not ((isinstance(item, str) and item) or (numbers and type(item) is int)):
            raise wrong(key)
    return [str(item) for item in value]


def flag(hard: dict, key: str) -> bool:
    """켜고 끄는 조건(OTT). 없음 = null·false. true만 조건이다."""
    value = hard.get(key)
    if value is None or value is False:
        return False
    if value is True:
        return True
    raise wrong(key)


def convert(hard: dict, providers: dict[str, str]) -> tuple[dict, list[str], list[str]]:
    """정답표의 hard_filters를 (v2 filters, OTT 제공자 ID, 손실·근사 목록)으로 바꾼다.

    조건을 조용히 버리거나 바꾸지 않는다. 세 번째 값에 이름을 남긴다.
      `genre:`·`certification:`·`ott:`·`content_group:` 값을 검색 입력으로 옮기지 못해 그 조건 없이 검색한다
      `unknown:` 이 코드가 모르는 키에 값이 있다(그 조건 없이 검색한다)
      `tv_type_any` TV 종류 조건이 있는데 매체가 TV가 아니라 옮길 곳이 없다(그 조건 없이 검색한다)
      `approx:` 옮겼지만 뜻이 정답표와 같지 않다(넓어지거나 좁아진다. 아래 각 줄의 설명)
    아는 키의 값이 정해진 자료형이 아니면 ValueError다(문항 오류로 남는다). "없음"으로 읽는 값은 키 종류마다 다르다:
    정수·문자열은 null과 빈 문자열, 목록은 null과 빈 목록, OTT는 null과 false. 그 밖의 false·true·숫자는 오류다.
    """
    if not isinstance(hard, dict):
        raise wrong("hard_filters")
    filters: dict = {}
    lost: list[str] = [f"unknown:{key}" for key in hard if key not in KNOWN_KEYS and not empty(hard[key])]
    media, tv_types = text(hard, "media_type"), set(texts(hard, "tv_type_any"))
    if media == "movie":
        filters["media"] = "movie"
    elif media == "tv":
        if tv_types and tv_types <= {"Reality", "Talk Show"}:
            filters["media"] = "variety"
        elif tv_types and tv_types <= {"Scripted", "Miniseries"}:
            filters["media"] = "series"
        else:
            filters["media"] = "tv"
        if tv_types:
            # 검색 함수의 variety·series는 tv_type만으로 정하지 않는다. content_type과 장르도 본다
            # (검색 함수 v2 정의서 "TV 종류의 판정").
            # variety는 고른 종류보다 넓고, series는 "나머지"라 넓거나 좁다. 섞인 종류는 TV 전체로 넓어진다
            lost.append("approx:tv_type_any")
    elif media is not None:
        lost.append(f"unknown:media_type={media}")
    if tv_types and media != "tv":
        lost.append("tv_type_any")
    tv = filters.get("media") in ("tv", "series", "variety")

    any_names = [GENRE_ALIAS.get(name, name) for name in texts(hard, "genres_any")]
    group = text(hard, "content_group")
    if group in ("documentary", "다큐멘터리"):
        any_names.append("다큐멘터리")
    elif group is not None:
        lost.append(f"content_group:{group}")
    all_names = [GENRE_ALIAS.get(name, name) for name in texts(hard, "genres_all")]
    none_names = [GENRE_ALIAS.get(name, name) for name in texts(hard, "genres_none")]
    lost += [f"genre:{name}" for name in [*any_names, *all_names, *none_names] if name not in genres.COMMON_GENRES]
    any_names = [name for name in any_names if name in genres.COMMON_GENRES]
    all_names = [name for name in all_names if name in genres.COMMON_GENRES]
    none_names = [name for name in none_names if name in genres.COMMON_GENRES]
    if any_names:
        filters["genres_any"] = genres.any_ids(any_names, tv)
    if all_names:
        filters["genres_all"] = genres.all_ids(all_names, tv)
        if "media" not in filters and any(name in genres.TV_REPLACEMENT_IDS for name in all_names):
            lost.append("approx:genres_all")  # 매체가 없으면 영화 번호만 써서 TV 번호를 가진 작품이 빠진다
    if none_names:
        filters["genres_none"] = genres.any_ids(none_names, tv)

    for key in INT_KEYS:
        number = whole(hard, key)
        if number is not None:
            filters[key] = number
    countries = texts(hard, "origin_country_any")
    if countries:
        filters["countries"] = countries
    language = hard.get("original_language")  # 문자열 하나 또는 목록
    languages = texts(hard, "original_language") if isinstance(language, list) else [text(hard, "original_language")]
    if languages != [None] and languages:
        filters["languages"] = languages
    ratings = []
    for value in texts(hard, "certification_any", numbers=True):
        rating = RATING.get(value.replace(" ", ""))
        if rating is None:
            lost.append(f"certification:{value}")
        else:
            ratings.append(rating)
    if ratings:
        top = max(ratings, key=RATING_RANK.__getitem__)
        filters["rating_max"] = top
        if set(ratings) != {name for name, rank in RATING_RANK.items() if rank <= RATING_RANK[top]}:
            lost.append("approx:certification_any")  # 목록을 "이 등급 이하"로 바꿔 목록에 없는 낮은 등급도 들어온다
    people = texts(hard, "cast_names_any")
    if people:
        filters["people"] = people

    otts = []
    for key, code in OTT_CODES.items():
        if flag(hard, key):
            if code in providers:
                otts.append(providers[code])
            else:
                lost.append(f"ott:{code}")
    return filters, otts, lost


def build_spec(filters: dict, otts: list[str], limit: int, policy: str | None = None) -> dict:
    """취향 가산점·제외 목록 없이 정답 조건만 넣은 p_spec. 서비스 어댑터와 같은 입력 검사를 통과해야 한다.

    policy를 주면 서비스 정책으로 입력 검사를 통과시킨 뒤 정책 이름만 바꿔 보낸다(실험용 정책, #93)."""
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
    return {**spec, "policy_version": policy} if policy else spec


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

    맞음 = 정답표 작품이거나 판정 2점 이상. 판정 기록이 없는 작품은 틀림으로 세므로 P@3·P@10은 하한이다.
    P@3의 분모는 결과가 3편보다 적어도 3이다(제품은 상위 후보에서 3편을 고른다).
    P@10(정답표만)·Hit@10·MRR@10·Recall@20은 정답표만 쓴다. P@10의 분모는 결과가 10편보다 적어도 10이다.
    판정 커버리지의 분모는 돌려받은 상위 작품 수다(결과가 없으면 None). 미판정 작품 수가 0이어야 P@10이 하한이 아니다.
    nDCG@10은 예전 평가(평가 v4)와 같은 정의다: 이상 순위를 돌려받은 상위 10편 안에서만 만든다. 돌려받지 못한 정답은
    분모에 없어서 하한이 아니고, 판정이 늘면 내려갈 수도 있다. 과거 수치와 맞춰 볼 때만 쓰고 전후 비교에는 쓰지 않는다.
    """
    if len(set(ranked)) != len(ranked):
        raise ValueError("순위에 같은 작품이 두 번 있다")
    top10 = ranked[:10]
    okay = [key in gold or judged.get(key, -1) >= 2 for key in top10]
    hit = [key in gold for key in ranked]
    return {
        "P@3": sum(okay[:3]) / 3,
        "P@10": sum(okay) / 10,
        "P@10(정답표만)": sum(hit[:10]) / 10,
        "nDCG@10": ndcg([float(x) for x in okay]),
        "Hit@10": float(any(hit[:10])),
        "MRR@10": next((1 / (i + 1) for i, found in enumerate(hit[:10]) if found), 0.0),
        "Recall@20": sum(hit[:20]) / len(gold) if gold else 0.0,
        "판정 커버리지": sum(key in gold or key in judged for key in top10) / len(top10) if top10 else None,
        "미판정 작품 수": sum(key not in gold and key not in judged for key in top10),
    }


def fame(votes: list[int | None]) -> dict:
    """한 문항의 인지도. `votes`는 검색이 돌려준 순서의 투표 수다. 투표 수가 없는 작품은 0표로 센다."""
    counts = [vote or 0 for vote in votes]
    if not counts:
        return dict.fromkeys(FAME)
    return {
        "10표 미만(상위 3)": sum(vote < OBSCURE_VOTES for vote in counts[:3]) / len(counts[:3]),
        "10표 미만(상위 10)": sum(vote < OBSCURE_VOTES for vote in counts[:10]) / len(counts[:10]),
        "투표 수 중앙값(상위 10)": float(statistics.median(counts[:10])),
    }


def summarize(rows: list[dict]) -> dict:
    """문항별 결과의 평균. 오류가 난 문항도 0점으로 평균에 들어간다(빼면 수치가 좋아 보인다).

    판정 커버리지와 인지도는 결과가 있는 문항만 평균한다(0으로 셀 값이 없다)."""
    block = {"문항": len(rows)}
    for name in METRICS:
        block[name] = round(sum(row[name] for row in rows) / len(rows), 3) if rows else None
    for name in ("판정 커버리지", *FAME):
        present = [row[name] for row in rows if row.get(name) is not None]
        block[name] = round(sum(present) / len(present), 3) if present else None
    return block


# ---------------------------------------------------------------- 튜닝 실험(#93)


class Experiment(NamedTuple):
    """실험 설정. weights는 정책 줄에 적힌 (의미, 인지도, 취향) 가중치, pool은 실험용 함수에 넘기는 의미 후보 수."""

    policy: str
    weights: tuple[float, float, float]
    pool: int


def service_score(slot: str, parts: dict) -> float:
    """서비스 검사(app.search_v2.check_row)와 같은 식·같은 계산 순서로 만든 점수."""
    if slot == "relevance":
        return 0.85 * parts["semantic"] + 0.15 * parts["popularity"] + 0.20 * parts["preference"]
    return parts["semantic"] + 0.20 * parts["preference"]


def parse_experiment(raw: object, body: dict, experiment: Experiment) -> CandidateSet:
    """실험 정책·후보 수로 받은 결과를 검사해 후보 묶음으로 바꾼다. 하나라도 어긋나면 예외(그 문항은 오류)다.

    1) 실험값만 여기서 본다: 응답의 정책 이름, 후보 수, 실험 가중치로 계산한 점수, 그 점수의 순서와 동점 규칙.
    2) 나머지(모양, 조건 근거, 시리즈 중복, 제외 작품 등)는 서비스 검사(parse_result)를 그대로 쓴다. 그러려면
       서비스 식이 성립해야 하므로, 점수만 서비스 식으로 다시 계산하고 그 점수로 다시 줄 세운 사본을 넘긴다.
       사본은 검사에만 쓴다.
    3) 돌려주는 순서는 함수가 돌려준 원래 순서(실험 점수의 순서)다.
    """
    w_sem, w_pop, w_pref = experiment.weights
    metadata = raw["metadata"]
    if metadata["policy_version"] != experiment.policy:
        raise ValueError("응답의 정책이 요청한 실험 정책과 다르다")
    size = metadata["semantic_pool_size"]
    if not isinstance(size, int) or isinstance(size, bool) or not len(raw["relevance"]) <= size <= experiment.pool:
        raise ValueError("응답의 후보 수가 요청한 후보 수와 맞지 않는다")
    for slot in ("relevance", "famous"):
        for row in raw[slot]:
            parts = row["score_parts"]
            if slot == "relevance":
                expected = w_sem * parts["semantic"] + w_pop * parts["popularity"] + w_pref * parts["preference"]
            else:
                expected = parts["semantic"] + w_pref * parts["preference"]
            if not math.isclose(row["score"], expected, abs_tol=SCORE_TOLERANCE, rel_tol=0):
                raise ValueError("점수가 실험 정책의 식과 다르다")
        check_order(raw[slot])
    checked = copy.deepcopy(raw)
    checked["metadata"] |= {"policy_version": POLICY_VERSION, "semantic_pool_size": min(size, SERVICE_POOL)}
    for slot in ("relevance", "famous"):
        for row in checked[slot]:
            row["score"] = service_score(slot, row["score_parts"])
        checked[slot].sort(key=lambda row: (-row["score"], -(row["vote_count"] or 0), row["content_id"]))
    found = parse_result(checked, {**body, "policy_version": POLICY_VERSION})
    by_id = {candidate.content_id: candidate for candidate in found.all()}
    return found.model_copy(
        update={
            "relevance": [by_id[row["content_id"]] for row in raw["relevance"]],
            "famous": [by_id[row["content_id"]] for row in raw["famous"]],
            "policy_version": experiment.policy,
            "search_record": {**(found.search_record or {}), "semantic_pool_size": size},
        }
    )


# ---------------------------------------------------------------- 실행


def evaluate(
    questions: list[dict],
    vectors: dict[str, list[float]],
    judged: dict[tuple[str, str], int],
    providers: dict[str, str],
    known: set[str],
    search: Search,
    limit: int,
    parse: Parse = parse_result,
    policy: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """문항마다 검색을 한 번 부르고 (문항별 지표, 원본 결과)를 돌려준다.

    응답은 서비스 어댑터의 결과 검사(`parse_result`)를 통과해야 채점한다. 조건 변환·입력 검사·검색·결과 검사 중 어디서
    실패하든 그 문항만 오류(0점)로 남기고 계속한다. 질문 벡터가 없는 문항이 있으면 시작 전에 멈춘다(입력 파일의 문제다).
    """
    missing = [q["qid"] for q in questions if q["question"] not in vectors]
    if missing:
        raise SystemExit(f"질문 벡터가 없는 문항(임베딩하지 않고 멈춤): {missing}")
    rows, raw = [], []
    for q in questions:
        qid = q["qid"]
        gold = {key for key in q["relevant_content_keys"].split("|") if key}
        filters, otts, lost, ranked, famous, votes, pool, error = {}, [], [], [], [], [], None, ""
        started = time.perf_counter()
        try:
            # 모양이 다르면(객체가 아님, hard_filters가 없거나 객체가 아님, 같은 키가 두 번) 여기서 예외가 나
            # 문항 오류가 된다
            filters, otts, lost = convert(strict_json(q["structured_query"])["hard_filters"], providers)
            spec = build_spec(filters, otts, limit, policy)
            found = parse(search(unit(vectors[q["question"]]), spec), spec)
            ranked = [c.content_key for c in found.relevance]
            famous = [c.content_key for c in found.famous]
            votes = [c.vote_count for c in found.relevance]
            pool = (found.search_record or {}).get("semantic_pool_size")
            metrics = score(ranked, gold, {key: value for (owner, key), value in judged.items() if owner == qid})
        except Exception as exc:  # 한 문항의 실패로 전체를 버리지 않는다. 오류 문항은 요약에 따로 적는다
            error, ranked, famous, votes = f"{type(exc).__name__}: {str(exc)[:300]}", [], [], []
            metrics = score([], gold, {})
        rows.append(
            {
                "qid": qid,
                "유형": q.get("question_type", ""),
                "status": "error" if error else "OK",
                "결과 수": len(ranked),
                "후보 풀": pool,
                **metrics,
                **fame(votes),
                "정답 수": len(gold),
                "DB에 없는 정답": len(gold - known),
                "손실·근사 조건": "|".join(lost),
                "초": round(time.perf_counter() - started, 2),
                "오류": error,
            }
        )
        raw.append(
            {"qid": qid, "filters": filters, "ott_provider_ids": otts, "relevance": ranked, "famous": famous}
            | {"relevanceVotes": votes}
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

    def search(self, vector: list[float], spec: dict, pool: int | None = None) -> dict:
        """서비스 함수를 부른다. pool을 주면 후보 수를 세 번째 인자로 받는 실험용 사본을 부른다(#93)."""
        function = "search_contents_v2" if pool is None else EXPERIMENT_FUNCTION
        if self.container:
            text = json.dumps(spec, ensure_ascii=False)
            if "$spec$" in text:
                raise ValueError("조건에 구분자와 같은 글자가 있다")
            schema = '"' + self.vector_schema.replace('"', '""') + '"'
            extra = "" if pool is None else f", {int(pool)}"
            statement = (
                f"select rag.{function}('{json.dumps(vector)}'::{schema}.vector, $spec${text}$spec$::jsonb{extra});"
            )
            return json.loads(self.rows(statement)[0][0])
        import psycopg
        from psycopg import sql

        query = sql.SQL("SELECT rag.{}(%s::{},%s::jsonb{})").format(
            sql.Identifier(function),
            sql.Identifier(self.vector_schema, "vector"),
            sql.SQL("" if pool is None else ",%s::integer"),
        )
        args = (json.dumps(vector), json.dumps(spec)) + (() if pool is None else (pool,))
        with psycopg.connect(self.dsn) as conn:
            return conn.execute(query, args).fetchone()[0]

    def policy_weights(self, policy: str) -> tuple[float, float, float]:
        """정책 줄의 (의미, 인지도, 취향) 가중치. 정책이 없거나 v2의 식(minmax_pool_v1)이 아니면 멈춘다.

        활성 여부는 보지 않는다. 실험 정책은 비활성으로 넣고, 실험용 함수 사본이 활성 검사 없이 받는다."""
        if not POLICY_NAME.fullmatch(policy):
            raise SystemExit("정책 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다")
        rows = self.rows(
            "select semantic_weight::text, quality_weight::text, coalesce(preference_weight, 0)::text, "
            "cosine_transform from rag.rerank_policies "
            f"where policy_version = '{policy}'"
        )
        if not rows:
            raise SystemExit(f"정책이 DB에 없다: {policy}")
        semantic, quality, preference, transform = rows[0]
        if transform != "minmax_pool_v1":
            raise SystemExit(f"v2의 식(minmax_pool_v1)을 쓰는 정책이 아니다: {policy}")
        return float(semantic), float(quality), float(preference)


def outside_git(path: Path) -> Path:
    """실제 위치와 그 위쪽 어디에도 git 저장소가 없을 때만 돌려준다(이 저장소가 아니어도 막는다)."""
    for folder in (path, *path.parents):
        if (folder / ".git").exists():
            raise SystemExit(f"평가 데이터와 결과는 git 저장소 밖에 둔다: {path} (저장소: {folder})")
    return path


def data_folder(path: Path) -> Path:
    """평가 데이터 폴더. 링크를 따라간 실제 위치로 판단한다."""
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise SystemExit(f"데이터 폴더가 없다: {resolved}")
    return outside_git(resolved)


def inside(data: Path, path: Path) -> Path:
    """`path`의 실제 위치(링크를 따라간 곳)가 데이터 폴더 안이고 git 저장소 밖일 때만 돌려준다.

    데이터 폴더 아래에 다른 저장소가 들어 있을 수 있으므로, 데이터 폴더뿐 아니라 파일·폴더마다 저장소 여부를 본다.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(data):
        raise SystemExit(f"데이터 폴더 밖을 가리킨다: {path} → {resolved}")
    return outside_git(resolved)


# ---------------------------------------------------------------- 입력 파일
#
# 세 파일은 읽을 때 한 번에 검사하고, 어긋나면 측정을 시작하지 않는다(파일 자체의 문제는 문항 오류로 넘기지 않는다).
# 오류 문구에는 파일 이름·사유와 필요하면 행 번호나 문항 번호만 넣는다(질문·작품 키·점수·벡터 값은 싣지 않는다).
# 문항별 조건(structured_query)의 내용은 여기서 보지 않는다: 그것은 문항 단위 오류로 남는다.


def invalid(name: str, line: int | None, reason: str) -> SystemExit:
    where = f"{name} {line}행" if line else name
    return SystemExit(f"입력 파일이 맞지 않는다: {where}: {reason}")


def snapshot(path: Path) -> tuple[bytes, str]:
    """파일을 한 번 읽어 (내용, SHA-256)을 돌려준다.

    검사·실행에 쓰는 내용과 기록에 남기는 해시를 같은 바이트에서 만들기 위한 것이다. 파일을 따로 두 번 읽으면
    그 사이에 파일이 바뀌었을 때 기록의 해시가 실제로 쓴 내용을 가리키지 않게 된다.
    """
    raw = path.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def read_rows(path: Path, name: str, required: tuple[str, ...], raw: bytes | None = None) -> list[tuple[int, dict]]:
    """CSV를 (행 번호, 행)으로 읽는다. `raw`를 주면 파일을 다시 읽지 않고 그 내용을 쓴다."""
    try:
        text = (path.read_bytes() if raw is None else raw).decode("utf-8-sig")
    except UnicodeDecodeError:
        raise invalid(name, None, "UTF-8이 아니다") from None
    with io.StringIO(text, newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        # DictReader는 같은 이름의 열이 둘이면 뒤 칸으로 앞 칸을 덮는다. 행을 읽기 전에 열 이름부터 본다
        if any(not column or column != column.strip() for column in header) or len(set(header)) != len(header):
            raise invalid(name, 1, "열 이름이 비었거나 앞뒤에 공백이 있거나 겹친다")
        missing = [column for column in required if column not in header]
        if missing:
            raise invalid(name, None, f"열이 없다: {missing}")
        rows = []
        for line, row in enumerate(reader, start=2):  # 1행은 열 이름이다
            if None in row or any(row[column] is None for column in required):
                raise invalid(name, line, "칸 수가 열 이름과 다르다")
            rows.append((line, row))
    return rows


def load_questions(path: Path, raw: bytes | None = None) -> list[dict]:
    """문항 파일. 문항 번호는 비어 있지 않고 겹치지 않아야 하며, 정답 작품은 하나 이상이고 형식이 맞아야 한다."""
    name, seen, questions = path.name, set(), []
    for line, row in read_rows(path, name, ("qid", "question", "structured_query", "relevant_content_keys"), raw):
        if not row["qid"].strip() or row["qid"] != row["qid"].strip():
            raise invalid(name, line, "문항 번호가 비었거나 앞뒤에 공백이 있다")
        if row["qid"] in seen:
            raise invalid(name, line, "문항 번호가 겹친다")
        seen.add(row["qid"])
        if not row["question"].strip():
            raise invalid(name, line, "질문이 비었다")
        gold = row["relevant_content_keys"].split("|")
        if not all(CONTENT_KEY.fullmatch(key) for key in gold):
            raise invalid(name, line, "정답 작품이 없거나 작품 키 형식(movie:숫자, tv:숫자)이 아니다")
        if len(set(gold)) != len(gold):
            raise invalid(name, line, "같은 정답 작품이 두 번 있다")
        questions.append(row)
    return questions


def load_judgments(path: Path, raw: bytes | None = None) -> dict[tuple[str, str], int]:
    """판정 기록. 점수는 0~3의 정수 한 글자여야 한다.

    같은 문항·작품이 두 번 나오면 어느 점수인지 정할 수 없어 받지 않는다."""
    name, judged = path.name, {}
    for line, row in read_rows(path, name, ("qid", "content_key", "score"), raw):
        if not re.fullmatch(r"[0-3]", row["score"]):
            raise invalid(name, line, "점수가 0~3의 정수가 아니다")
        if not row["qid"].strip() or not CONTENT_KEY.fullmatch(row["content_key"]):
            raise invalid(name, line, "문항 번호가 비었거나 작품 키 형식이 아니다")
        pair = (row["qid"], row["content_key"])
        if pair in judged:
            raise invalid(name, line, "같은 문항·작품의 판정이 두 번 있다")
        judged[pair] = int(row["score"])
    return judged


def load_vectors(path: Path, questions: list[dict], raw: bytes | None = None) -> dict[str, list[float]]:
    """질문 벡터. 실행할 문항마다 벡터가 있고, 유한한 숫자의 목록이며, 길이가 서비스 임베딩 차원과 같아야 한다.

    DB에 접속하기 전에 부른다. 벡터가 없는 문항이 있으면 임베딩하지 않고 여기서 멈춘다.
    """
    name = path.name
    try:
        vectors = strict_json((path.read_bytes() if raw is None else raw).decode("utf-8"))
    except ValueError:
        raise invalid(name, None, "JSON이 아니거나 같은 키가 두 번 있거나 NaN·Infinity가 있다") from None
    if not isinstance(vectors, dict):
        raise invalid(name, None, "질문을 키로 하는 객체가 아니다")
    missing = [question["qid"] for question in questions if question["question"] not in vectors]
    if missing:
        raise invalid(name, None, f"질문 벡터가 없는 문항(임베딩하지 않고 멈춤): {missing}")
    for question in questions:
        vector = vectors[question["question"]]
        try:
            numbers = isinstance(vector, list) and all(type(x) in (int, float) and math.isfinite(x) for x in vector)
        except OverflowError:  # float로 바꿀 수 없을 만큼 큰 정수
            numbers = False
        if not numbers or len(vector) != PROFILE["dimension"]:
            raise invalid(
                name, None, f"문항 {question['qid']}의 벡터가 길이 {PROFILE['dimension']}의 숫자 목록이 아니다"
            )
    return vectors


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
    parser.add_argument("--policy", help="실험용 재정렬 정책 이름(로컬 DB에 만든 것). 없으면 서비스 정책")
    parser.add_argument("--pool", type=int, help="의미 후보 수(1~1000). 실험용 함수에 넘긴다. --policy만 주면 100")
    a = parser.parse_args(argv)
    if a.pool is not None and not 1 <= a.pool <= 1000:
        raise SystemExit("--pool은 1~1000")
    if a.pool is not None and a.pool < a.limit:
        raise SystemExit("--pool은 --limit 이상이어야 한다(후보보다 많이 돌려받을 수 없다)")

    if not RUN_NAME.fullmatch(a.run):
        raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    inputs = {
        name: inside(data, data / file)
        for name, file in (("questions", "questions.csv"), ("vectors", "query_vectors.json"))
    }
    # 입력 파일은 한 번씩만 읽는다. 요약에 남기는 해시는 실제로 읽어 쓴 내용의 해시다
    hashes: dict[str, str] = {}
    raw, hashes["questions"] = snapshot(inputs["questions"])
    questions = load_questions(inputs["questions"], raw)
    if a.only:
        questions = [q for q in questions if q["qid"] in a.only.split(",")]
    if not questions:
        raise SystemExit("실행할 문항이 없다")
    raw, hashes["vectors"] = snapshot(inputs["vectors"])
    vectors = load_vectors(inputs["vectors"], questions, raw)
    judged: dict[tuple[str, str], int] = {}
    if (data / "judgments.csv").is_file():  # 없어도 된다. 없으면 정답표 밖 작품은 모두 미판정이다
        inputs["judgments"] = inside(data, data / "judgments.csv")
        raw, hashes["judgments"] = snapshot(inputs["judgments"])
        judged = load_judgments(inputs["judgments"], raw)

    db = Database(a.docker, a.database, a.vector_schema)
    providers = dict(db.rows("select code, ott_provider_id::text from catalog.ott_providers where is_active"))
    known = {
        row[0]
        for row in db.rows("select media_type||':'||external_id from catalog.content_external_ids where source='tmdb'")
    }
    searchable = db.rows("select count(*) from catalog.contents where is_searchable")[0][0]
    experiment = None
    if a.policy is not None or a.pool is not None:
        policy = a.policy or POLICY_VERSION
        experiment = Experiment(policy, db.policy_weights(policy), a.pool or SERVICE_POOL)
        rows, raw = evaluate(
            questions,
            vectors,
            judged,
            providers,
            known,
            lambda vector, spec: db.search(vector, spec, experiment.pool),
            a.limit,
            lambda result, body: parse_experiment(result, body, experiment),
            policy if a.policy is not None else None,
        )
    else:
        rows, raw = evaluate(questions, vectors, judged, providers, known, db.search, a.limit)

    out.mkdir(parents=True)
    inside(data, out)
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
        "inputs": hashes,
        "script": digest(Path(__file__)),
        "searchableContents": int(searchable),
        "errors": [row["qid"] for row in rows if row["오류"]],
        "empty": [row["qid"] for row in rows if not row["결과 수"] and not row["오류"]],
        "lostConditions": {row["qid"]: row["손실·근사 조건"] for row in rows if row["손실·근사 조건"]},
        # 판정 커버리지 평균은 반올림되고 오류·빈 결과 문항이 빠진다. P@10을 판단에 써도 되는지는 이 정수로 본다
        "unjudged": {
            "pairs": sum(row["미판정 작품 수"] for row in rows),
            "questions": [row["qid"] for row in rows if row["미판정 작품 수"]],
        },
        "전체": summarize(rows),
        "유형별": {name: summarize([row for row in rows if row["유형"] == name]) for name in types},
        "seconds": {"p50": seconds[len(seconds) // 2], "max": seconds[-1]},
    }
    if experiment is not None:  # 옵션 없이 돈 실행의 요약은 예전과 같은 키만 갖는다
        summary["policy"] = experiment.policy
        summary["experiment"] = {
            "policy": experiment.policy,
            "weights": dict(zip(("semantic", "popularity", "preference"), experiment.weights, strict=True)),
            "pool": experiment.pool,
            "function": EXPERIMENT_FUNCTION,
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 수치와 조건 원문은 화면에 찍지 않는다(로그로 복사될 수 있다). 파일에만 남긴다
    counts = {"문항": len(rows), "오류": len(summary["errors"]), "빈 결과": len(summary["empty"])}
    counts |= {"손실·근사 문항": len(summary["lostConditions"]), "미판정 쌍": summary["unjudged"]["pairs"]}
    print(json.dumps({"run": a.run, **counts}, ensure_ascii=False))
    print(f"결과: {out}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
