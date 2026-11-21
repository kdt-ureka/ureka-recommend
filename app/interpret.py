"""해석 단계 (채택 프롬프트 interp-v3.2.1).

사용자 문장·화면 선택값·이전 해석을 프롬프트 입력 형식(프롬프트 전략 3-1)으로 조립하고,
결과를 검증해 계약의 Interpretation(공통 스키마 3절)으로 바꾼다.
값 검증은 채택 설계(RAG 설계 6-1, catalog_v4.clean_filters)를 따라 "허용 범위 밖 값은 그 조건만 버린다".
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI

from app import conditions, genres
from app.config import Settings
from app.errors import SearchError
from app.genai import generate_json
from app.schemas import Interpretation, PublicConditions, RagRequest

PROMPT_VERSION = "interp-v3.2.1"
PROMPT = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
SYSTEM = PROMPT.replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
INTENTS = ("recommend", "refine", "clarify", "title_search", "out_of_scope")
MEDIA = ("", "movie", "series", "variety", "tv")
RATINGS = ("ALL", "12", "15", "19")
INT_FIELDS = (
    "runtime_min",
    "runtime_max",
    "seasons_min",
    "seasons_max",
    "episodes_min",
    "episodes_max",
    "release_year_min",
    "release_year_max",
)
CAMEL = {
    "runtime_min": "runtimeMin",
    "runtime_max": "runtimeMax",
    "seasons_min": "seasonsMin",
    "seasons_max": "seasonsMax",
    "episodes_min": "episodesMin",
    "episodes_max": "episodesMax",
    "release_year_min": "releaseYearMin",
    "release_year_max": "releaseYearMax",
}
TV_MEDIA = ("series", "variety")
DEFAULT_SEMANTIC = "선택한 조건에 맞는 작품"


def _strings() -> dict:
    return {"type": "ARRAY", "items": {"type": "STRING"}}


_NULLABLE_INT = {"type": "INTEGER", "nullable": True}
FILTER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "media": {"type": "STRING", "description": '"", "movie", "series", "variety", "tv" 중 하나'},
        "genres_any": _strings(),
        "genres_all": _strings(),
        "genres_none": _strings(),
        **{name: _NULLABLE_INT for name in INT_FIELDS},
        "kids_safe": {"type": "BOOLEAN"},
        "rating_max": {"type": "STRING", "nullable": True, "enum": list(RATINGS)},
        "country": _strings(),
        "lang": _strings(),
    },
}
FILTER_SCHEMA["required"] = list(FILTER_SCHEMA["properties"])
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "intent": {"type": "STRING", "enum": list(INTENTS)},
        "filters": FILTER_SCHEMA,
        "semantic_query": {"type": "STRING"},
        "reference_titles": _strings(),
        "exclude_titles": _strings(),
        "people": _strings(),
        "clarify_question": {"type": "STRING"},
        "scope_note": {"type": "STRING", "description": '"" 또는 "episode"'},
    },
}
RESPONSE_SCHEMA["required"] = list(RESPONSE_SCHEMA["properties"])


@dataclass
class Interpreted:
    interpretation: dict
    clarify_question: str
    ignored: list[dict]
    metrics: dict


def screen_text(selected: dict, labels: dict[str, dict[str, str]]) -> str:
    """화면 선택값을 `상황: 자기 전 | 기분: 우울 | 시간: 1시간 이상` 형식으로. 모르는 선택지는 400."""
    parts = []
    for key, kind, title in (
        ("genreIds", "genres", "장르"),
        ("situationIds", "situations", "상황"),
        ("moodIds", "moods", "기분"),
    ):
        if selected.get(key):
            try:
                parts.append(f"{title}: " + ", ".join(labels[kind][identity] for identity in selected[key]))
            except KeyError:
                raise SearchError(400, "COMMON_INVALID_INPUT") from None
    low, high = selected.get("minRuntimeMinutes"), selected.get("maxRuntimeMinutes")
    if low is not None and high is not None:
        parts.append(f"시간: {low}~{high}분")
    elif low is not None:
        parts.append(f"시간: {low}분 이상")
    elif high is not None:
        parts.append(f"시간: {high}분 이내")
    if selected.get("excludeWatched"):
        parts.append("이미 본 작품 제외: 예")
    return " | ".join(parts)


def representative_id(name: str) -> int:
    return genres.MOVIE_IDS.get(name, genres.TV_EXTRA_IDS.get(name, [0])[0])


def genre_names(ids: list[int]) -> list[str]:
    """계약의 장르 번호를 프롬프트의 공통 장르 이름으로 되돌린다(<이전 조건>용).

    영화 대표 번호가 있으면 그 장르로 본다. TV 번호(SF·판타지 10765, 액션·모험 10759)는 한 번호가 두 이름에
    해당하므로 목록에서 먼저 나오는 이름 하나로 되돌린다(같은 번호로 다시 변환되므로 조건은 보존된다).
    """
    present = set(ids)
    by_movie = {n for n in genres.COMMON_GENRES if representative_id(n) in present}
    claimed = {genres.TV_REPLACEMENT_IDS[n] for n in by_movie if n in genres.TV_REPLACEMENT_IDS}
    names = set(by_movie)
    for name in genres.TV_REPLACEMENT_IDS:  # 영화 번호로 설명되지 않은 TV 번호만, 번호마다 먼저 적힌 이름(SF·액션) 하나
        tv_id = genres.TV_REPLACEMENT_IDS.get(name)
        if name not in by_movie and tv_id in present and tv_id not in claimed:
            claimed.add(tv_id)
            names.add(name)
    return [n for n in genres.COMMON_GENRES if n in names]


def previous_text(previous: Interpretation) -> str:
    """이전 해석을 프롬프트 출력과 같은 snake_case JSON으로(프롬프트 전략 3-1 `<이전 조건>`)."""
    data = previous.filters.model_dump(exclude_unset=True)
    filters = {"media": data.get("media", "")}
    for key, name in (("genresAny", "genres_any"), ("genresAll", "genres_all"), ("genresNone", "genres_none")):
        filters[name] = genre_names(data.get(key, []))
    for snake, camel in CAMEL.items():
        filters[snake] = data.get(camel)
    # 시간 경계가 effectiveConditions에만 있는 경우(화면 선택 등)도 모델이 이전 상태로 보게 한다
    effective = previous.effectiveConditions.model_dump(exclude_unset=True)
    for snake, public in (("runtime_min", "minRuntimeMinutes"), ("runtime_max", "maxRuntimeMinutes")):
        if filters[snake] is None:
            filters[snake] = effective.get(public)
    filters["kids_safe"] = data.get("kidsSafe", False)
    filters["rating_max"] = data.get("ratingMax")
    filters["country"] = data.get("countries", [])
    filters["lang"] = data.get("languages", [])
    state = {
        "intent": previous.intent,
        "filters": filters,
        "semantic_query": previous.semanticQuery,
        "reference_titles": data.get("referenceTitles", []),
        "exclude_titles": data.get("excludeTitles", []),
        "people": data.get("people", []),
    }
    if data.get("scopeNote") == "episode":  # 특정 회차 지정은 사용자가 풀겠다고 하기 전까지 이어간다
        state["scope_note"] = "episode"
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def user_input(request: RagRequest, labels: dict[str, dict[str, str]]) -> str:
    selected = {
        **request.conditions.model_dump(exclude_unset=True),
        **request.finalOverrides.model_dump(exclude_unset=True),
    }
    lines = [f"<사용자 요청>{request.query}</사용자 요청>"]
    screen = screen_text(selected, labels)
    if screen:
        lines.append(f"<선택 조건>{screen}</선택 조건>")
    if request.previousInterpretation is not None:
        lines.append(f"<이전 조건>{previous_text(request.previousInterpretation)}</이전 조건>")
    return "\n".join(lines)


def _names(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    out = [unicodedata.normalize("NFC", value).strip() for value in values if isinstance(value, str)]
    return list(dict.fromkeys(x for x in out if x))[:100]


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_string_list(value: object) -> bool:
    """문자열 배열인지(원소가 하나라도 문자열이 아니면 형식 오류). 허용 목록 밖 문자열 제거와는 별개다."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _shape_ok(raw: dict, source: dict) -> bool:
    """응답 스키마(RESPONSE_SCHEMA)의 필수 필드와 자료형(문자열 배열의 원소 포함)이 맞는지. 값의 범위는 보지 않는다."""
    lists = ("reference_titles", "exclude_titles", "people")
    strings = ("semantic_query", "clarify_question", "scope_note")
    filter_lists = ("genres_any", "genres_all", "genres_none", "country", "lang")
    return (
        all(_is_string_list(raw.get(key)) for key in lists)
        and all(isinstance(raw.get(key), str) for key in strings)
        and isinstance(source.get("media"), str)
        and all(_is_string_list(source.get(key)) for key in filter_lists)
        and all(source.get(key) is None or _is_int(source.get(key)) for key in INT_FIELDS)
        and all(key in source for key in INT_FIELDS)
        and isinstance(source.get("kids_safe"), bool)
        and (source.get("rating_max") is None or isinstance(source.get("rating_max"), str))
        and "rating_max" in source
    )


def clean(raw: dict, zero_ok: frozenset[str] = frozenset()) -> tuple[str, dict, str, str]:
    """(intent, 계약 Filters, semanticQuery, clarify_question).

    intent가 목록 밖이거나 필수 필드가 없거나 자료형이 다르면 형식 오류(502).
    형식이 맞는 값이 허용 범위 밖이면 그 조건만 버린다.
    0은 모델이 "없음"을 0으로 내는 일이 있어 버리지만, 이전 상태·화면 선택에 같은 0이 있어 그대로 이어받은
    러닝타임 경계(`zero_ok`)는 유효한 값(공통 스키마 2절)이므로 보존한다.
    """
    intent = raw.get("intent")
    source = raw.get("filters")
    if intent not in INTENTS or not isinstance(source, dict) or not _shape_ok(raw, source):
        raise SearchError(502, "AI_UPSTREAM_ERROR")
    filters: dict = {}
    media = source.get("media")
    if media in MEDIA and media:
        filters["media"] = media
    for key, camel, convert in (
        ("genres_any", "genresAny", genres.any_ids),
        ("genres_all", "genresAll", genres.all_ids),
        ("genres_none", "genresNone", genres.any_ids),
    ):
        names = [x for x in _names(source.get(key)) if x in genres.COMMON_GENRES]
        if names:
            filters[camel] = convert(names, tv=media in TV_MEDIA or media == "tv")
    this_year = datetime.now(UTC).year
    for key in INT_FIELDS:
        value = source.get(key)
        if type(value) is not int or value < 0 or (value == 0 and key not in zero_ok):
            continue
        if key.startswith("runtime") and value > 600:
            continue
        if key == "release_year_max" and value > this_year:  # "2020년대"(~2029) = 상한 없음(catalog_v4 규칙)
            continue
        if key.startswith("release_year") and value > 9999:
            continue
        filters[CAMEL[key]] = value
    for stem in ("runtime", "releaseYear", "seasons", "episodes"):
        low, high = filters.get(stem + "Min"), filters.get(stem + "Max")
        if low is not None and high is not None and low > high:  # 뒤집힌 범위는 그 조건만 버린다
            filters.pop(stem + "Min")
            filters.pop(stem + "Max")
    if source.get("kids_safe") is True:
        filters["kidsSafe"] = True
    if source.get("rating_max") in RATINGS:
        filters["ratingMax"] = source["rating_max"]
    countries = [x.upper() for x in _names(source.get("country")) if len(x) == 2 and x.isascii() and x.isalpha()]
    languages = [x.lower() for x in _names(source.get("lang")) if len(x) == 2 and x.isascii() and x.isalpha()]
    if countries:
        filters["countries"] = list(dict.fromkeys(countries))
    if languages:
        filters["languages"] = list(dict.fromkeys(languages))
    for key, camel in (
        ("people", "people"),
        ("reference_titles", "referenceTitles"),
        ("exclude_titles", "excludeTitles"),
    ):
        values = _names(raw.get(key))
        if values:
            filters[camel] = values
    if raw.get("scope_note") == "episode":
        filters["scopeNote"] = "episode"
    query = raw.get("semantic_query")
    semantic = unicodedata.normalize("NFC", query).strip()[:2000] if isinstance(query, str) else ""
    question = raw.get("clarify_question")
    question = question.strip() if isinstance(question, str) else ""
    return intent, filters, semantic, question


def zero_runtime_keys(request: RagRequest) -> frozenset[str]:
    """이전 상태·화면 선택·최종 수정에 0으로 들어 있는 러닝타임 경계(모델이 그대로 이어받을 수 있는 값)."""
    previous = request.previousInterpretation
    layers = [
        request.conditions.model_dump(exclude_unset=True),
        request.finalOverrides.model_dump(exclude_unset=True),
        previous.effectiveConditions.model_dump(exclude_unset=True) if previous else {},
    ]
    keys = {
        snake
        for snake, public in (("runtime_min", "minRuntimeMinutes"), ("runtime_max", "maxRuntimeMinutes"))
        if any(layer.get(public) == 0 for layer in layers)
    }
    if previous is not None:
        data = previous.filters.model_dump(exclude_unset=True)
        keys |= {
            snake
            for snake, camel in (("runtime_min", "runtimeMin"), ("runtime_max", "runtimeMax"))
            if data.get(camel) == 0
        }
    spoken = re.sub(r"영\s*분", "0분", unicodedata.normalize("NFKC", request.query or ""))
    if ZERO_MINUTES.search(spoken):
        keys |= {"runtime_min", "runtime_max"}  # 사용자가 문장에 0분을 직접 썼다
    return frozenset(keys)


# --- 직전 안내를 이어받는 후속 요청에서 "무엇을 풀었는가" -------------------------------------------------
# 해제 대상이 문장에서 분명히 확인될 때만 푼다. 확인되지 않으면 모두 유지한다(틀려도 조건을 임의로 빼지 않는 쪽).
RELEASE_VERB = re.compile(r"빼|해제|취소|풀어|풀고|지워|지우|없이|무시|상관\s*없|필요\s*없")
NEGATED_RELEASE = re.compile(r"(빼|해제|취소|풀|지우|지워)\S{0,3}\s*(지\s*마|지\s*말|지\s*않|면\s*안)")
DEMONSTRATIVE = re.compile(r"(그|해당|이|저)\s*(조건|제한|제외|것|거|건)")
# 문장에 이 낱말이 있으면 그 종류의 조건을 가리킨다
TYPE_WORDS = {
    "EPISODE_TARGET_UNSUPPORTED": re.compile(r"회차|에피소드|[0-9]\s*화"),
    "REFERENCE_TITLE_UNSUPPORTED": re.compile(r"비슷한|같은\s*(작품|영화|드라마)|기준\s*작품|참고"),
    "EXCLUDE_TITLE_UNSUPPORTED": re.compile(r"제목|작품\s*제외|제외"),
    "TV_RUNTIME_UNSUPPORTED": re.compile(r"시간|러닝타임|분량|길이"),
}
ZERO_MINUTES = re.compile(r"(?<![0-9.])0\s*분(?![0-9])")
HANGUL_WORD = "0-9A-Za-z가-힣"
PARTICLES = "은는이가을를도만의에서로와과랑"
RUNTIME_PAIRS = (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes"))


def released_types(request: RagRequest) -> set[str]:
    """이번 문장이 풀겠다고 분명히 말한 미지원 조건의 종류. 코드가 없거나 확인되지 않으면 빈 집합이다.

    "그 조건은 빼줘"처럼 대상을 말하지 않으면 직전 안내 코드가 가리키는 종류만 푼다. 종류를 직접 말하면 그 종류만이다.
    "빼지 말고"처럼 부정이거나 해제 동사가 없거나 대상이 불분명하면 아무것도 풀지 않는다.
    """
    code, query = request.previousConditionNoticeCode, request.query or ""
    if code is None or not RELEASE_VERB.search(query) or NEGATED_RELEASE.search(query):
        return set()
    named = {kind for kind, pattern in TYPE_WORDS.items() if pattern.search(query)}
    if named:
        return named
    return {code} if DEMONSTRATIVE.search(query) else set()


# 직전 안내를 그대로 이어가는 짧은 응답("응", "다른 3편 추천해 줘"). 전체가 이런 문장일 때만 이어가기로 본다.
# 임의의 낱말이 끼는 자리는 두지 않는다(예: "다시 드라마 추천해 줘"는 새 조건이다). 목록 밖은 이어가기가 아니다.
CONTINUATION = re.compile(
    r"(응|네|예|넵|넹|ㅇㅇ|그래|그래요|좋아|좋아요|좋습니다|맞아|맞아요|오케이|ok|okay"
    r"|(네|응|예),?\s*그렇게\s*(해\s*줘|해\s*주세요|할게|해요)"
    r"|(다른\s*(작품|거|것)?|다시|또)\s*((한|두|세|네|[0-9]+)\s*편\s*)?(추천|골라|찾아|보여)(\s*해)?(\s*(줘|주세요|요))?)"
    r"[\s.!~]*",
    re.IGNORECASE,
)
# "없이"는 "무서운 장면 없이"처럼 조건 해제가 아닌 새 조건에도 쓰여 이어가기 판단에서는 해제어로 보지 않는다
RELEASE_STRICT = re.compile(r"빼|해제|취소|풀어|풀고|지워|지우|무시|상관\s*없|필요\s*없")
PEOPLE_WORDS = re.compile(r"인물|배우|감독|출연")
RESTART = re.compile(r"처음부터|새로\s*(시작|추천)|새\s*추천|초기화|리셋|처음으로")
TITLE_LIST_MAX = 100  # 계약 Names의 상한(app/schemas.py)과 같다


# 재시작 표현 바로 뒤에 붙은 부정("새로 시작하지 말고", "새로 시작할 필요는 없어"). 다른 대상의 부정은 해당하지 않는다
RESTART_NEGATED = re.compile(
    r"(새로\s*시작|새\s*추천|처음부터|초기화|리셋|처음으로)\S{0,4}\s*"
    r"(하지\s*(마|말)|지\s*(마|말)|할\s*필요(는|가)?\s*없|필요(는|가)?\s*없|않|안\s*해도|말고)"
)


def restarts(request: RagRequest) -> bool:
    """처음부터 다시 시작하겠다는 실제 요청인가("새로 시작하지 말고"처럼 그 표현이 부정된 말은 아니다)."""
    query = unicodedata.normalize("NFKC", request.query or "")
    return bool(RESTART.search(query) and not RESTART_NEGATED.search(query))


def continues_notice(request: RagRequest) -> bool:
    """현재 문장이 직전 안내를 이어가는가: 짧은 동의·재요청이거나 풀겠다는 말이다(대상이 불분명해도).

    다시 시작하겠다는 말이면 아니다. 대상이 불분명한 해제는 조건을 유지하고 고정 안내를 한다(5.1절 159행).
    """
    query = unicodedata.normalize("NFKC", request.query or "").strip()
    if restarts(request):
        return False
    return bool(CONTINUATION.fullmatch(query)) or bool(
        RELEASE_STRICT.search(query) and not NEGATED_RELEASE.search(query)
    )


def follow_up_mode(request: RagRequest) -> str:
    """직전 안내를 이어받는 요청에서 코드가 얼마나 개입하는가.

    실제 모델 20건 확인 결과(모델은 이어가기를 안정적으로 하고, 종류를 직접 말한 해제도 정확했다)에 따라, 코드는
    모델이 확실히 틀리기 쉬운 곳에만 개입한다.
    - "hold": 짧은 동의·재요청이거나 해제 대상이 불분명한 해제. 이전 미지원 조건을 모두 유지한다.
    - "type": "그 조건은 빼줘"처럼 대상을 말하지 않은 해제. 직전 안내 코드의 종류만 풀고 나머지는 유지한다.
    - "model": 그 밖의 문장(종류를 직접 말한 해제 포함)과 재시작. 모델 출력을 그대로 따른다.
    """
    query = unicodedata.normalize("NFKC", request.query or "").strip()
    if request.previousConditionNoticeCode is None or restarts(request):
        return "model"
    if CONTINUATION.fullmatch(query):
        return "hold"
    if RELEASE_VERB.search(query) and NEGATED_RELEASE.search(query):
        return "hold"  # "빼지 말고"처럼 풀지 말라고 분명히 말했다: 이전 조건을 유지한다
    if RELEASE_STRICT.search(query):
        if any(pattern.search(query) for pattern in TYPE_WORDS.values()):
            return "model"  # 종류를 직접 말했다: 모델이 그 범위를 정확히 풀었다(복합 문장 포함)
        if DEMONSTRATIVE.search(query):
            return "type"  # "그 조건은 빼줘": 같은 문장에 새 조건(배우 등)을 더해도 직전 안내 종류만 푼다
        return "model" if PEOPLE_WORDS.search(query) else "hold"  # 인물 조건 해제는 모델이 정확했다
    return "model"


def drop_released_kinds(request: RagRequest, filters: dict, saved: dict) -> dict:
    """문장이 직접 말하거나 "그 조건"으로 가리킨 미지원 조건 한 종류를 지운다(되묻기를 이어갈 때만 쓴다).

    종류가 둘 이상 섞인 복합 문장은 코드가 범위를 알 수 없으므로 풀지 않는다(조건을 임의로 풀지 않는다).
    목록은 이전 값만 지우고, 이번에 새로 말한 값은 남긴다.
    """
    kinds = released_types(request)
    if len(kinds) != 1:
        return filters
    keys = {
        "EPISODE_TARGET_UNSUPPORTED": ("scopeNote",),
        "REFERENCE_TITLE_UNSUPPORTED": ("referenceTitles",),
        "EXCLUDE_TITLE_UNSUPPORTED": ("excludeTitles",),
        "TV_RUNTIME_UNSUPPORTED": tuple(camel for camel, _ in RUNTIME_PAIRS),
    }[next(iter(kinds))]
    kept = dict(filters)
    for key in keys:
        if isinstance(kept.get(key), list):
            fresh = [value for value in kept[key] if value not in saved.get(key, [])]
            if fresh:
                kept[key] = fresh
                continue
        kept.pop(key, None)
    return kept


def hold_unsupported(request: RagRequest, filters: dict) -> dict:
    """직전 안내를 이어받는 요청의 미지원 조건을 코드가 바로잡는다(공통 스키마 5.1절, `follow_up_mode` 참고).

    "hold"에서는 이전 미지원 조건을 모두 유지하고(모델이 빠뜨렸으면 되돌린다), "type"에서는 직전 안내 종류만 풀고
    나머지를 유지한다. 새로 말한 값은 풀지 않는다. "model"과 코드가 없는 요청은 모델 출력을 그대로 둔다.
    매체를 드라마·예능으로 바꾸면 시간 조건은 쓰지 않으므로 되돌리지 않고(정책), 영화로 바꾸면 시간은 영화에도 적용된다.
    """
    previous = request.previousInterpretation
    mode = follow_up_mode(request)
    if previous is None or mode == "model":
        return filters
    released = {request.previousConditionNoticeCode} if mode == "type" else set()
    before = previous.filters.model_dump(exclude_unset=True)
    effective = previous.effectiveConditions.model_dump(exclude_unset=True)
    held = dict(filters)
    for kind, key in (
        ("EPISODE_TARGET_UNSUPPORTED", "scopeNote"),
        ("REFERENCE_TITLE_UNSUPPORTED", "referenceTitles"),
        ("EXCLUDE_TITLE_UNSUPPORTED", "excludeTitles"),
    ):
        if kind in released:
            fresh = [v for v in held.get(key, []) if v not in before.get(key, [])] if key != "scopeNote" else []
            if fresh:
                held[key] = fresh  # 이번에 새로 말한 값은 풀지 않는다
            else:
                held.pop(key, None)
        elif key in before and key not in held:
            held[key] = before[key]
        elif key in before and isinstance(before[key], list):
            # 모델이 목록의 일부만 돌려줘도 저장된 값은 풀겠다는 말이 없으면 유지한다(새로 말한 값은 더한다)
            # 저장된 값을 앞에 두고 상한까지만 둔다(상한을 넘기면 502가 되므로 새 값부터 자른다)
            held[key] = list(dict.fromkeys([*before[key], *held[key]]))[:TITLE_LIST_MAX]
    # 지원 조건인 인물은 이어가기에서 모델이 빠뜨렸으면 되돌린다(5.1절: 지원 조건은 기존 규칙대로 유지)
    if "people" in before and "people" not in held:
        held["people"] = before["people"]
    times = {camel: before.get(camel, effective.get(public)) for camel, public in RUNTIME_PAIRS}
    if before.get("media") == "tv" and any(value is not None for value in times.values()):
        if "TV_RUNTIME_UNSUPPORTED" in released:
            for camel in times:
                held.pop(camel, None)
        elif held.get("media") in (None, "tv", "movie"):
            if held.get("media") is None:
                held["media"] = "tv"
            for camel, value in times.items():
                if value is not None and camel not in held:
                    held[camel] = value
    return held


def released_titles(request: RagRequest, filters: dict) -> list[str]:
    """직전 안내를 받은 뒤 이번 해석에서 기준 작품·제외 작품 어느 쪽에도 남지 않은 제목(해제된 조건)."""
    previous = request.previousInterpretation
    if request.previousConditionNoticeCode is None or previous is None:
        return []
    data = previous.filters.model_dump(exclude_unset=True)
    kept = {title for key in ("referenceTitles", "excludeTitles", "people") for title in filters.get(key, [])}
    return [
        title
        for key in ("referenceTitles", "excludeTitles", "people")
        for title in data.get(key, [])
        if title not in kept
    ]


def strip_titles(semantic: str, titles: list[str]) -> str:
    """해제한 조건의 제목이 이전 의미 검색 문장에 남아 조건이 되살아나지 않게, 같은 표현만 지운다.

    더 긴 낱말의 일부(예: 제목 "봄"과 "봄날")는 지우지 않는다. 제목 뒤의 조사는 함께 지운다.
    """
    for title in sorted(set(titles), key=len, reverse=True):
        pattern = rf"(?<![{HANGUL_WORD}]){re.escape(title)}[{PARTICLES}]*(?![{HANGUL_WORD}])"
        semantic = re.sub(pattern, " ", semantic)
    return " ".join(semantic.split())


def combine(request: RagRequest, intent: str, filters: dict) -> tuple[dict, dict, dict, list[dict]]:
    """(filters, effectiveConditions, conditionSources, ignoredConditions)

    우선순위: finalOverrides > 현재 문장 > 화면 선택 > 이전 해석.
    러닝타임은 모델이 화면 선택(<선택 조건>)과 이전 조건(<이전 조건>)을 받아 전체 상태를 다시 쓴 결과를 그대로 따른다
    (프롬프트 규칙 9·10). 그래서 모델이 비운 경계는 해제로 보고 이전·화면 값을 되살리지 않는다.
    값이 화면과 같으면 화면 선택, 이전 상태와 같으면 이전 해석, 아니면 현재 문장을 출처로 남긴다.
    최종 러닝타임은 filters에도 같은 값으로 맞춘다. series·variety는 러닝타임을 없앤다.
    """
    previous = request.previousInterpretation
    previous_effective = (previous.effectiveConditions if previous else PublicConditions()).model_dump(
        exclude_unset=True
    )
    screen = request.conditions.model_dump(exclude_unset=True)
    runtime_layers: dict[str, dict] = {"SCREEN_SELECTION": {}, "PREVIOUS_INTERPRETATION": {}, "CURRENT_TEXT": {}}
    for camel, public in (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes")):
        if camel not in filters:
            continue
        value = filters[camel]
        if value == screen.get(public):
            runtime_layers["SCREEN_SELECTION"][public] = value
        elif value == previous_effective.get(public):
            runtime_layers["PREVIOUS_INTERPRETATION"][public] = value
        else:
            runtime_layers["CURRENT_TEXT"][public] = value
    without_runtime = [
        ({k: v for k, v in layer.items() if k not in conditions.RUNTIME_KEYS}, source)
        for layer, source in ((previous_effective, "PREVIOUS_INTERPRETATION"), (screen, "SCREEN_SELECTION"))
    ]
    effective, sources = conditions.merge(
        [
            *without_runtime,
            *((layer, source) for source, layer in runtime_layers.items()),
            (request.finalOverrides.model_dump(exclude_unset=True), "FINAL_OVERRIDE"),
        ]
    )
    previous_filters = previous.filters.model_dump(exclude_unset=True) if previous else {}
    # 직전에 TV(media=tv)로 시간 조건이 남아 있었다면, 드라마·예능으로 바꾼 뒤 정책이 지운 시간도 기록한다
    # (모델은 규칙 13에 따라 시간을 비워 낸다). 그래야 정책 안내를 붙일 수 있다.
    was_tv = (
        previous_filters.get("media") == "tv"
        and request.previousConditionNoticeCode is not None
        and "TV_RUNTIME_UNSUPPORTED" not in released_types(request)
    )
    for key, value in filters.items():
        same = intent == "refine" and previous_filters.get(key) == value
        sources[f"filters.{key}"] = "PREVIOUS_INTERPRETATION" if same else "CURRENT_TEXT"
    for camel, public in (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes")):
        filters.pop(camel, None)
        sources.pop(f"filters.{camel}", None)
        if public in effective:
            filters[camel] = effective[public]
            sources[f"filters.{camel}"] = sources[f"effectiveConditions.{public}"]
    ignored = []
    if filters.get("media") in TV_MEDIA:
        # 모델은 규칙 13에 따라 TV의 러닝타임을 비운다. 사용자가 화면·최종 수정으로 고른 러닝타임도
        # "적용하지 못한 조건"으로 기록해 안내할 수 있게 한다(docs#48 4절).
        chosen = {**screen, **request.finalOverrides.model_dump(exclude_unset=True)}
        for camel, public in (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes")):
            if camel in filters or (was_tv and camel in previous_filters):
                filters.pop(camel, None)
                sources.pop(f"filters.{camel}", None)
                ignored.append({"field": f"filters.{camel}", "reason": "TV_RUNTIME_UNAVAILABLE"})
            if public in effective or public in chosen or (was_tv and public in previous_effective):
                effective.pop(public, None)
                sources.pop(f"effectiveConditions.{public}", None)
                ignored.append({"field": f"effectiveConditions.{public}", "reason": "TV_RUNTIME_UNAVAILABLE"})
    return filters, effective, sources, ignored


def _shrink_to_saved(interpretation: dict, request: RagRequest) -> bool:
    """직전 안내를 이어받아 합친 목록이 너무 크면 이번에 새로 더한 값을 뒤에서부터 줄인다. 맞지 않으면 False.

    풀겠다고 한 값은 되살리지 않는다. 사용자가 말한 조건의 종류는 없애지 않는다(조건을 임의로 빼고 검색하지
    않기 위해서다): 목록에 값이 하나만 남으면 더 줄이지 않고, 그래도 맞지 않으면 False로 오류가 되게 둔다.
    """
    previous = request.previousInterpretation
    if request.previousConditionNoticeCode is None or previous is None:
        return False
    before = previous.filters.model_dump(exclude_unset=True)
    filters = interpretation["filters"]
    keys = [key for key in ("referenceTitles", "excludeTitles", "people") if key in filters]

    def new_indexes(key: str) -> list[int]:
        return [n for n, value in enumerate(filters[key]) if value not in before.get(key, [])]

    for _ in range(sum(len(filters[key]) for key in keys) + 1):
        try:
            Interpretation.model_validate(interpretation)
        except ValueError:
            pass
        else:
            return True
        # 새 값이 있고 줄여도 값이 하나는 남는 조건 중에서, 새 값의 크기가 가장 큰 조건의 마지막 새 값을 뺀다
        trimmable = {key: new_indexes(key) for key in keys if len(filters[key]) > 1 and new_indexes(key)}
        if not trimmable:
            return False
        biggest = max(
            trimmable,
            key=lambda key: sum(len(json.dumps(filters[key][n], ensure_ascii=False)) for n in trimmable[key]),
        )
        filters[biggest].pop(trimmable[biggest][-1])
    return False


async def interpret(
    app: FastAPI, settings: Settings, request: RagRequest, labels: dict, deadline: datetime
) -> Interpreted:
    raw, metrics = await generate_json(app, settings, SYSTEM, user_input(request, labels), RESPONSE_SCHEMA, deadline)
    intent, filters, semantic, question = clean(raw, zero_runtime_keys(request))
    previous = request.previousInterpretation
    if (
        request.previousConditionNoticeCode is not None
        and previous is not None
        and intent == "clarify"
        and continues_notice(request)
    ):
        # 직전이 미지원 조건 안내였고 현재 문장이 그 안내를 이어간다("응", "다른 3편 추천해 줘", 풀겠다는 말).
        # 모델이 되묻기로 답해도 이전 조건을 유지한 refine으로 처리한다(공통 스키마 5.1절 140행).
        # 안내를 이어가지 않는 새 문장은 기존 되묻기 분기를 그대로 따른다.
        saved = previous.filters.model_dump(exclude_unset=True)
        intent, filters, semantic = (
            "refine",
            {**saved, **filters},  # 모델이 뽑은 현재 조건이 우선
            previous.semanticQuery,
        )
        # 되묻기에서는 모델이 상태를 내지 않았으므로, 종류를 직접 말한 해제는 코드가 반영한다
        filters = drop_released_kinds(request, filters, saved)
    if intent in ("recommend", "refine"):
        filters = hold_unsupported(request, filters)
    released = released_titles(request, filters)
    semantic = strip_titles(semantic, released)
    if intent in ("recommend", "refine") and not semantic:
        # 해제한 조건 표현이 다시 들어가지 않게, 이어받는 요청의 빈 문장은 이전 문장(제목 제거)으로 채운다
        fallback = strip_titles(previous.semanticQuery, released) if released and previous else ""
        semantic = fallback or (DEFAULT_SEMANTIC if released else request.query or "")
    filters, effective, sources, ignored = combine(request, intent, filters)
    interpretation = {
        "schemaVersion": "interpretation-v1",
        "intent": intent,
        "filters": filters,
        "semanticQuery": semantic,
        "effectiveConditions": effective,
        "conditionSources": sources,
    }
    try:
        Interpretation.model_validate(interpretation)
    except ValueError:
        # 저장된 값과 새 값을 합쳐 해석 전체 크기 상한을 넘었다면 새 값을 버리고 저장된 값을 유지한다
        if not _shrink_to_saved(interpretation, request):
            raise SearchError(502, "AI_UPSTREAM_ERROR") from None
    return Interpreted(interpretation, question, ignored, metrics)
