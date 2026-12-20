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

from app import condition_notice, conditions, exclusions, genres
from app.config import Settings
from app.errors import LimitExceeded, SearchError
from app.genai import generate_json
from app.schemas import INTERPRETATION_MAX_BYTES, Interpretation, PublicConditions, RagRequest

PROMPT_VERSION = "interp-v3.2.1"
PROMPT = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
SYSTEM = PROMPT.replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
# 제외 칸(countries_none · lang_none)이 있는 버전. EXCLUSION_FILTERS_ENABLED가 켜졌을 때만 쓴다(이슈 #90)
EXCLUSION_PROMPT_VERSION = "interp-v3.4"
EXCLUSION_SYSTEM = (
    (Path(__file__).parent / "prompts" / f"{EXCLUSION_PROMPT_VERSION}.txt")
    .read_text(encoding="utf-8")
    .replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
)
# 줄거리 찾기(공통 스키마 5.2절)를 켠 환경의 첫 요청 프롬프트. v3.4에 응답 칸 `find_by`(제목으로 찾는지 줄거리로
# 찾는지)의 설명 한 줄과 규칙 14(이야기 속 배경은 필터로 쓰지 않음)를 더했다(L-294·L-296). 다른 줄은 v3.4 그대로다:
# 설명 줄을 고치는 방식은 줄거리와 관계없는 문항의 해석을 바꿨다(12/13 회귀). PLOT_SEARCH_ENABLED가 켜졌을 때만 쓴다
# (그 스위치는 EXCLUSION_FILTERS_ENABLED가 켜진 환경에서만 켤 수 있다)
PLOT_PROMPT_VERSION = "interp-v3.5"
PLOT_SYSTEM = (
    (Path(__file__).parent / "prompts" / f"{PLOT_PROMPT_VERSION}.txt")
    .read_text(encoding="utf-8")
    .replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
)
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
SEMANTIC_MAX = 2000  # 해석 상태 스키마(schemas.Interpretation.semanticQuery)의 상한과 같다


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
# 제외 칸이 있는 응답 형식. 두 칸은 lang 바로 뒤에 둔다(프롬프트의 필드 순서와 같다)
_EXCLUSION_FILTERS = {}
for _name, _value in FILTER_SCHEMA["properties"].items():
    _EXCLUSION_FILTERS[_name] = _value
    if _name == "lang":
        _EXCLUSION_FILTERS.update({wire: _strings() for wire in exclusions.WIRE})
EXCLUSION_FILTER_SCHEMA = {"type": "OBJECT", "properties": _EXCLUSION_FILTERS, "required": list(_EXCLUSION_FILTERS)}
EXCLUSION_RESPONSE_SCHEMA = {
    **RESPONSE_SCHEMA,
    "properties": {**RESPONSE_SCHEMA["properties"], "filters": EXCLUSION_FILTER_SCHEMA},
}

# 줄거리 찾기를 켠 응답 형식: 제외 칸 형식에 `find_by` 한 칸을 더한다. 빈 문자열은 enum에 넣을 수 없어(Gemini 400)
# 해당 없음은 "none"이다. title_search가 제목으로 찾는지(title) 줄거리로 찾는지(plot)를 모델이 직접 고른다(L-296)
FIND_BY = ("title", "plot", "none")
FIND_BY_SCHEMA = {"type": "STRING", "enum": list(FIND_BY)}
PLOT_RESPONSE_SCHEMA = {
    **EXCLUSION_RESPONSE_SCHEMA,
    "properties": {**EXCLUSION_RESPONSE_SCHEMA["properties"], "find_by": FIND_BY_SCHEMA},
}
PLOT_RESPONSE_SCHEMA["required"] = list(PLOT_RESPONSE_SCHEMA["properties"])


# 줄거리 찾기 뒤의 후속 요청이 찾기를 이어 가는 말인지(find) 추천을 받으려는 말인지(recommend)를 모델이 직접 고른다
# (L-307). 후속 해석의 응답 형식에만 있는 칸이다(`app/followup.py`)
AFTER_FIND = ("find", "recommend", "none")
AFTER_FIND_SCHEMA = {"type": "STRING", "enum": list(AFTER_FIND)}


def after_find(raw: object) -> str | None:
    """모델 응답의 `after_find`. 칸이 없거나 허용 밖 값이면 None이다(찾기를 떠나는 말로 보지 않는다)."""
    value = raw.get("after_find") if isinstance(raw, dict) else None
    return value if value in AFTER_FIND else None


# 이전 조건에 인물·기준 작품이 있는 후속 요청에서, 이번 말이 그 인물·작품을 이어 가는지(keep) 아닌지(drop)를 모델이
# 직접 고른다(이슈 #125, L-355). 해석과 따로 보내는 짧은 호출의 답이다(`followup.subject_check`)
PREVIOUS_SUBJECT = ("keep", "drop")
PREVIOUS_SUBJECT_SCHEMA = {"type": "STRING", "enum": list(PREVIOUS_SUBJECT)}


def previous_subject(raw: object) -> str | None:
    """이어 가는지 묻는 호출의 답(`answer`). 칸이 없거나 허용 밖 값이면 None이다(이전 인물·작품을 풀지 않는다)."""
    value = raw.get("answer") if isinstance(raw, dict) else None
    return value if value in PREVIOUS_SUBJECT else None


def find_by(raw: object) -> str | None:
    """모델 응답의 `find_by`. 칸이 없거나(스위치 꺼짐) 허용 밖 값이면 None이다(찾기로 보지 않는다)."""
    value = raw.get("find_by") if isinstance(raw, dict) else None
    return value if value in FIND_BY else None


def uses_exclusion_prompt(settings: Settings, request: RagRequest) -> bool:
    """이 경로(조건 전체 다시 쓰기)에서 제외 칸이 있는 프롬프트(interp-v3.4)를 쓰는가: 스위치가 켜졌고 첫 요청일 때만.

    이전 해석이 있는 요청은 스위치를 켜도 지금 프롬프트(interp-v3.2.1) 그대로다(안전장치, L-251). 회귀(#90 7단계)에서
    v3.3이 후속 요청의 "같은 조건 다시"를 새 추천으로 바꿨다(나빠짐 9, 좋아짐 0). 후속 요청의 제외 칸은 바뀐 것만
    표시하는 경로(interp-change-v1.2, FOLLOWUP_MARKS_ENABLED)가 맡고, 이 경로에서는 코드가 이전 제외 칸을 이어받는다.
    """
    return settings.exclusion_filters_enabled and request.previousInterpretation is None


def prompt_parts(with_exclusions: bool, plot: bool = False) -> tuple[str, str, dict]:
    """(버전, 지시문, 응답 형식). 제외 칸을 쓰지 않으면 지금 해석(interp-v3.2.1) 그대로다.

    `plot`은 줄거리 찾기 스위치다. 제외 칸 프롬프트를 쓰는 요청에서만 v3.5로 바꾼다(응답 형식에 `find_by` 칸이 더 있다).
    """
    if with_exclusions and plot:
        return PLOT_PROMPT_VERSION, PLOT_SYSTEM, PLOT_RESPONSE_SCHEMA
    if with_exclusions:
        return EXCLUSION_PROMPT_VERSION, EXCLUSION_SYSTEM, EXCLUSION_RESPONSE_SCHEMA
    return PROMPT_VERSION, SYSTEM, RESPONSE_SCHEMA


@dataclass
class Interpreted:
    interpretation: dict
    clarify_question: str
    ignored: list[dict]
    metrics: dict | None  # 해석(Gemini)을 하지 않은 요청(장르 추천)은 None. 응답에 interpret 기록을 남기지 않는다
    # 이번 변경을 적용하지 않고 끝내는 안내(CONDITION_LIMIT_EXCEEDED·CONDITION_TARGET_UNSPECIFIED).
    # 이때 interpretation은 요청의 previousInterpretation 그대로다(5.1절)
    change_code: str | None = None
    prompt_version: str = PROMPT_VERSION  # 이 해석에 쓴 프롬프트(응답의 promptVersions.interpret)
    # 아래는 후속 요청의 변경 표시 경로(app/followup.py)만 채운다. 응답에는 싣지 않고 가산점 명시 판정 등에 쓴다.
    detail_intent: str | None = None  # 모델이 표시한 세부 의도(코드가 표시에 맞춘 뒤 값)
    changes: dict | None = None  # 이번 문장이 바꾼 것(released·added·changed·held)
    mark_errors: list[str] | None = None  # 표시 오류로 변경을 보류한 사유
    explicit: frozenset[str] | None = None  # 이번 문장이 말한 조건의 표시 필드 이름
    outer_intent: str | None = None  # 이번 문장의 최종 intent(이전 해석을 그대로 돌려준 응답에서도 정확하다)
    find_by: str | None = None  # 줄거리 찾기 스위치를 켠 응답의 `find_by`(title·plot·none). 칸이 없으면 None
    after_find: str | None = None  # 같은 스위치의 후속 응답 `after_find`(find·recommend·none). 칸이 없으면 None
    previous_subject: str | None = None  # 이전 인물·기준 작품을 이어 가는지(keep·drop). 답이 없으면 None(#125)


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


def previous_text(previous: Interpretation, with_exclusions: bool = False) -> str:
    """이전 해석을 프롬프트 출력과 같은 snake_case JSON으로(프롬프트 전략 3-1 `<이전 조건>`).

    `with_exclusions`는 제외 칸이 있는 프롬프트에 보낼 때다. 그때만, 값이 있는 제외 칸을 country · lang 뒤에 넣는다.
    빈 칸은 넣지 않는다: 회귀(#90 7단계)에서 빈 두 칸이 늘 붙은 입력이 "같은 조건 다시"를 새 추천으로 바꿨다. 제외가
    없는 대화의 입력은 스위치가 꺼졌을 때와 글자 하나 다르지 않다.
    """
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
    if with_exclusions:
        for wire, name in exclusions.WIRE.items():
            if data.get(name):
                filters[wire] = data[name]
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


def user_input(request: RagRequest, labels: dict[str, dict[str, str]], with_exclusions: bool = False) -> str:
    selected = {
        **request.conditions.model_dump(exclude_unset=True),
        **request.finalOverrides.model_dump(exclude_unset=True),
    }
    lines = [f"<사용자 요청>{request.query}</사용자 요청>"]
    screen = screen_text(selected, labels)
    if screen:
        lines.append(f"<선택 조건>{screen}</선택 조건>")
    if request.previousInterpretation is not None:
        lines.append(f"<이전 조건>{previous_text(request.previousInterpretation, with_exclusions)}</이전 조건>")
    return "\n".join(lines)


def _within_limit(values: list) -> list:
    """목록을 자르지 않는다. 상한(각 100개·해석 32,768바이트)은 정리·중복 제거·해제·병합·정책 적용을 모두 마친
    최종 조건에서 한 번만 잰다(공통 스키마 5.1절 처리 순서 ③, `exceeds_limits`). 중간 목록이 길어도 끝내지 않는다."""
    return values


def _names(values: object, limit: bool = True) -> list[str]:
    """문자열 목록을 정리한다. `limit=False`는 허용값 필터를 거친 뒤 `_within_limit`로 직접 검사할 때 쓴다."""
    if not isinstance(values, list):
        return []
    out = [unicodedata.normalize("NFC", value).strip() for value in values if isinstance(value, str)]
    names = list(dict.fromkeys(x for x in out if x))
    return _within_limit(names) if limit else names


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
        # 제외 칸은 그 칸이 있는 응답 형식에서만 온다. 있으면 문자열 배열이어야 한다
        and all(key not in source or _is_string_list(source[key]) for key in exclusions.WIRE)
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
        names = _within_limit([x for x in _names(source.get(key), limit=False) if x in genres.COMMON_GENRES])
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
    countries = _within_limit(
        list(
            dict.fromkeys(
                x.upper()
                for x in _names(source.get("country"), limit=False)
                if len(x) == 2 and x.isascii() and x.isalpha()
            )
        )
    )
    languages = _within_limit(
        list(
            dict.fromkeys(
                x.lower()
                for x in _names(source.get("lang"), limit=False)
                if len(x) == 2 and x.isascii() and x.isalpha()
            )
        )
    )
    if countries:
        filters["countries"] = list(dict.fromkeys(countries))
    if languages:
        filters["languages"] = list(dict.fromkeys(languages))
    for wire, name in exclusions.WIRE.items():
        values = exclusions.codes(source.get(wire), upper=name == "countriesNone")
        if values:
            filters[name] = values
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
    semantic = unicodedata.normalize("NFC", query).strip() if isinstance(query, str) else ""
    if len(semantic) > SEMANTIC_MAX:
        # 잘린 뒷부분에 핵심 요청·부정 조건이 있으면 검색 의도가 달라진다. 자르지 않고 형식 오류로 끝낸다.
        raise SearchError(502, "AI_UPSTREAM_ERROR")
    question = raw.get("clarify_question")
    question = question.strip() if isinstance(question, str) else ""
    return intent, filters, semantic, question


def exceeds_limits(interpretation: dict) -> bool:
    """해석의 목록이 100개를 넘거나 해석 전체(compact UTF-8 JSON)가 32,768바이트를 넘는가(공통 스키마 3절·5.1절)."""
    lists = [*interpretation.get("filters", {}).values(), *interpretation.get("effectiveConditions", {}).values()]
    try:
        size = len(json.dumps(interpretation, ensure_ascii=False, separators=(",", ":")).encode())
    except UnicodeEncodeError:
        return False  # 바이트 수를 잴 수 없는 값은 상한 문제가 아니다. 기존 모델 오류(502)로 끝낸다
    return any(isinstance(v, list) and len(v) > TITLE_LIST_MAX for v in lists) or size > INTERPRETATION_MAX_BYTES


def only_limits_fail(interpretation: dict) -> bool:
    """해석 검증 실패가 상한 때문뿐인가. 목록을 100개로 줄인 사본이 통과하거나 크기 검사에서만 실패해야 한다.

    상한과 별개인 오류(뒤집힌 범위, 맞지 않는 출처 등)가 함께 있으면 상한 안내로 바꾸지 않고 기존 502로 끝낸다
    (5.1절: 상한과 무관한 해석 검증 오류는 기존 분기). 사본은 판정에만 쓰고 응답에 쓰지 않는다(값을 자르지 않는다).
    """
    trimmed = {
        **interpretation,
        **{
            group: {
                key: value[:TITLE_LIST_MAX] if isinstance(value, list) else value
                for key, value in interpretation.get(group, {}).items()
            }
            for group in ("filters", "effectiveConditions")
        },
    }
    try:
        Interpretation.model_validate(trimmed)
    except ValueError as error:
        return "Interpretation too large" in str(error)
    return True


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
RELEASE_VERB = re.compile(r"빼|해제|취소|풀어|풀고|지워|지우|없애|없이|무시|상관\s*없|필요\s*없")
# 해제 동사(RELEASE_VERB)와 같은 낱말 집합이어야 한다("필요 없지 않아요", "없애지 말고")
NEGATED_RELEASE = re.compile(
    r"(빼|해제|취소|풀|지우|지워|없애|무시|필요\s*없|상관\s*없)\S{0,3}\s*(지\s*마|지\s*말|지\s*않|면\s*안)"
)
# 제외를 말하는 낱말. 기준 작품 해제 문장에 이 낱말이 있으면 모델이 낸 제외는 진짜 요청일 수 있다
EXCLUSION_WORDS = re.compile(r"제외|말고|걸러")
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
    """이번 문장이 풀겠다고 분명히 말한 미지원 조건의 종류. 코드가 없거나 확실하지 않으면 비어 있다(`release_plan`)."""
    return release_plan(request)[1]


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
RELEASE_STRICT = re.compile(r"빼|해제|취소|풀어|풀고|지워|지우|없애|무시|상관\s*없|필요\s*없")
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
    return (
        bool(CONTINUATION.fullmatch(query))
        or bool(RELEASE_STRICT.search(query) and not NEGATED_RELEASE.search(query))
        or release_plan(request)[0] in ("named", "type")
    )


# 해제 동사가 받는 대상: "제목 제외는 빼줘", "시간 제한과 제목 제외 둘 다 빼줘", "비슷한 작품을 찾는 조건은 빼고".
# 대상과 동사 사이에는 조사·"조건/제한" 같은 말만 올 수 있다. "분량 부담 없이"처럼 다른 말이 끼면 대상이 아니다.
_TYPE_ANY = "(?:" + "|".join(f"(?:{p.pattern})" for p in (*TYPE_WORDS.values(), PEOPLE_WORDS)) + ")"
_OBJECT_FILL = (
    r"(?:\s*(?:제한|조건|지정|제외|표현|작품|영화|드라마|찾는|하는|했던|있는|에\s*대한|에\s*관한|으로|로"
    r"|만|은|는|을|를|도|이랑|랑|와|과|하고|및|이|가|,))*+"
)
_ALL = r"(?:(?:둘|모두|전부)\s*(?:다)?\s*)?"
# 대상 낱말과 채우는 낱말("제외", "작품" 등)이 겹쳐서 되돌아가며 다시 읽으면 입력 길이에 지수로 늘어난다.
# 소유 한정자(`*+`, `++`)로 한 번 읽은 것을 한 시작 위치에서 다시 나누지 않는다(시간은 시험으로 확인했다).
RELEASE_TARGET = re.compile(rf"(?P<objs>(?:{_TYPE_ANY}{_OBJECT_FILL}\s*)++){_ALL}(?P<verb>{RELEASE_VERB.pattern})")
# "그 조건은 빼줘": 지시어도 해제 동사가 받을 때만 대상이다("그 조건은 유지하고 무서운 장면은 빼줘"는 아니다)
DEMONSTRATIVE_TARGET = re.compile(
    rf"(?:그|해당|이|저)\s*(?:조건|제한|제외|것|거|건)(?:은|는|을|를|만)?\s*{_ALL}(?P<verb>{RELEASE_STRICT.pattern})"
)
CONDITION_WORD_END = re.compile(r"(?:제한|조건|제외|지정)\s*$")
# 제목으로 제외하는 조건을 가리키는 말(일반 "제목"만으로는 제외 조건이 아니다)
EXCLUDE_CONDITION = re.compile(r"제외|제목\s*(?:조건|지정|제한)")


def _release_matches(pattern: re.Pattern, query: str):
    """해제 동사가 받는 대상을 찾는다. "빼지 말고"처럼 그 동사가 부정이면 제외한다."""
    if len(query) > RELEASE_QUERY_MAX:
        return
    for match in pattern.finditer(query):
        if NEGATED_RELEASE.match(query, match.start("verb")):
            continue  # 이 동사는 풀지 말라는 말이다
        if (
            match.group("verb") == "없이"
            and pattern is RELEASE_TARGET
            and not CONDITION_WORD_END.search(match.group("objs"))
        ):
            continue  # "제목 없이 줄거리만"처럼 조건을 푼다는 말이 아니다
        yield match


RELEASE_QUERY_MAX = 300  # 해제를 말하는 문장은 짧다. 이보다 긴 문장은 해제로 읽지 않고 이전 조건을 모두 유지한다


def named_targets(query: str) -> tuple[set[str], bool]:
    """해제 동사가 받는 미지원 조건의 종류와 인물 조건(지원 조건) 해제 여부."""
    kinds: set[str] = set()
    people = False
    if len(query) > RELEASE_QUERY_MAX or not RELEASE_VERB.search(query):
        return kinds, people
    for match in _release_matches(RELEASE_TARGET, query):
        objs = match.group("objs")
        found = {kind for kind, pattern in TYPE_WORDS.items() if pattern.search(objs)}
        if not EXCLUDE_CONDITION.search(objs):
            found.discard("EXCLUDE_TITLE_UNSUPPORTED")  # "제목은 빼고 줄거리만 보고"의 제목은 제외 조건이 아니다
        kinds |= found
        people = people or bool(PEOPLE_WORDS.search(objs))
    return kinds, people


def release_plan(request: RagRequest) -> tuple[str, set[str], bool]:
    """직전 안내를 이어받는 요청에서 코드가 무엇을 푸는가: (방식, 풀 미지원 조건 종류, 인물 조건을 풀지).

    코드는 풀겠다는 것이 확실할 때만 풀고, 그 밖에는 이전 조건을 모두 유지한다(5.1절 156·159행). 모델이 이전 조건을
    빠뜨려도 되돌린다. 대상·지시어·부정은 모두 같은 해제 동사에 묶어 판정한다.
    - "model": 코드가 없는 요청과 재시작. 모델 출력을 그대로 따른다.
    - "hold": 풀겠다는 말이 없거나("응", "코미디로 추천해 줘"), 풀지 말라고 했거나, 대상이 불분명하다. 이전 조건을
      모두 유지한다.
    - "type": "그 조건은 빼줘". 직전 안내 코드의 종류만 푼다.
    - "named": 해제 동사가 받는 대상을 직접 말했다. 그 종류만 푼다(같은 문장에서 유지하겠다고 한 조건은 풀지 않는다).
    """
    query = unicodedata.normalize("NFKC", request.query or "").strip()
    code = request.previousConditionNoticeCode
    if request.previousChangeNotApplied and not restarts(request):
        # 상한 초과·대상 불명 안내 뒤: 대상이 불분명하면 해석 단계가 이미 대상 불명 안내로 끝냈다. 여기 오는 요청은
        # 대상을 직접 말한 해제(그 종류만 푼다)이거나 해제 없는 조건 추가(모두 유지)다(5.1절)
        kinds, people = named_targets(query)
        return ("named", kinds, people) if kinds or people else ("hold", set(), False)
    if code is None or restarts(request):
        return "model", set(), False
    if CONTINUATION.fullmatch(query):
        return "hold", set(), False
    kinds, people = named_targets(query)
    demonstrative = any(True for _ in _release_matches(DEMONSTRATIVE_TARGET, query))
    if demonstrative:
        kinds = kinds | {code}  # "그 조건은 빼고 시간 제한도 빼줘": 지시어가 가리킨 직전 안내 종류도 푼다
    if kinds or people:
        mode = "type" if demonstrative and kinds == {code} and not people else "named"
        return mode, kinds, people  # "시간 제한은 유지하고 제목 제외만 빼줘"도 동사가 받는 제목 제외만 푼다
    return "hold", set(), False


# "그 조건 없이 코미디로": 지시어가 받는 "없이"도 해제로 본다(이 판정에서만. 일반 "없이"는 새 조건일 수 있다)
DEMONSTRATIVE_WITHOUT = re.compile(r"(?:그|해당|이|저)\s*(?:조건|제한|제외|것|거|건)\s*(?:은|는|을|를|도|만)?\s*없이")


def target_unspecified(request: RagRequest) -> bool:
    """상한 초과·대상 불명 안내 뒤의 요청이 짧은 동의이거나, 해제를 말했지만 대상을 특정하지 않았는가(5.1절).

    부정되지 않은 해제 동사마다 받는 대상을 찾는다. 대상으로 인정하는 것은 두 가지뿐이다:
    이전 해석에 실제로 남아 있는 미지원 조건 종류("제목 제외는 빼줘"), 그리고 장르 이름·저장된 인물 이름
    ("코미디는 빼고", "배우 가는 빼줘"). 대상이 없는 동사가 하나라도 있거나, 지시어가 대상이거나, 제목 제외·기준 작품을
    풀 때 가리킨 제목이 저장된 제목과 맞지 않으면 불명이다. 부정은 그 동사에만 적용한다.
    시간·연도·국가·장르 전체·인물 전체처럼 지원 조건을 이름으로 푸는 말은 아직 대상으로 인정하지 않아 불명이다
    (조건을 바꾸지 않는 쪽. 문장 해석을 모델에 맡기는 방식은 #53에서 평가한다). 길이 상한을 넘는 문장은 대상 판정을
    하지 않으므로(`_release_matches`) 해제 동사가 있으면 모두 대상 없는 동사가 되어 불명이다.
    해제 없이 조건만 더하면 아니다.
    """
    query = unicodedata.normalize("NFKC", request.query or "").strip()
    if restarts(request):
        return False
    if CONTINUATION.fullmatch(query) or DEMONSTRATIVE_WITHOUT.search(query):
        return True
    verbs = [m.start() for m in RELEASE_STRICT.finditer(query) if not NEGATED_RELEASE.match(query, m.start())]
    if not verbs:
        return False
    if any(True for _ in _release_matches(DEMONSTRATIVE_TARGET, query)):
        return True
    previous = request.previousInterpretation
    saved = previous.filters.model_dump(exclude_unset=True) if previous else {}
    # TV 시간 해제도 지원 조건 해제와 같이 아직 대상으로 인정하지 않는다(검색 문장에 시간 표현이 남는 문제를 피한다)
    present = set(condition_notice.unsupported_codes(previous)) - {"TV_RUNTIME_UNSUPPORTED"} if previous else set()
    bound: set[int] = set()
    for match in _release_matches(RELEASE_TARGET, query):
        objs = match.group("objs")
        found = {kind for kind, pattern in TYPE_WORDS.items() if pattern.search(objs)}
        if not EXCLUDE_CONDITION.search(objs):
            found.discard("EXCLUDE_TITLE_UNSUPPORTED")  # "제목은 빼고"의 제목은 제외 조건이 아니다
        # 한 동사가 받는 대상이 모두 인정 대상이어야 한다("배우 조건과 시간 제한을 둘 다 빼고"는 일부만 인정해도 불명)
        if found and found <= present and not PEOPLE_WORDS.search(objs):
            bound.add(match.start("verb"))
    for kind, key in (
        ("EXCLUDE_TITLE_UNSUPPORTED", "excludeTitles"),
        ("REFERENCE_TITLE_UNSUPPORTED", "referenceTitles"),
    ):
        if kind in present and kind in named_targets(query)[0]:
            named, whole = title_release(query, saved.get(key, []), kind)
            if not named and not whole:
                return True  # 저장되지 않은 제목을 가리켰다
    for name in (*genres.COMMON_GENRES, *saved.get("people", [])):
        bound |= _release_verbs(query, name)
    return any(verb not in bound for verb in verbs)


def follow_up_mode(request: RagRequest) -> str:
    return release_plan(request)[0]


def _tv_times(before: dict, effective: dict) -> dict:
    """직전 해석에 남은 TV 시간 경계(filters 또는 effectiveConditions). 값이 없으면 빈 값이다."""
    return {camel: before.get(camel, effective.get(public)) for camel, public in RUNTIME_PAIRS}


def _had_tv_time(before: dict, effective: dict) -> bool:
    return before.get("media") == "tv" and any(value is not None for value in _tv_times(before, effective).values())


# 사용자가 매체를 영화로 바꾸겠다고 말한 것으로 볼 낱말과 부정("영화는 빼고", "TV 말고")
MOVIE_WORDS = re.compile(r"영화|극장|무비|시네마|movie|film", re.IGNORECASE)
NEGATED_AFTER_WORD = re.compile(r"[은는을를도만]?\s*(?:빼|말고|제외|아니|싫|제하)")
NOT_TV = re.compile(
    r"(?:tv|티비|텔레비전|드라마|시리즈|예능)\s*[은는을를]?\s*(?:말고|빼고|제외|아니고|아닌)", re.IGNORECASE
)


def says_movie(query: str) -> bool:
    """문장이 매체를 영화로 바꾸겠다고 분명히 말했는가("영화로 바꿔서", "TV 말고 …"). "영화는 빼고"는 아니다.

    불확실하면 False이고, 호출한 쪽은 TV를 유지한다(조건을 유지하는 쪽).
    """
    query = unicodedata.normalize("NFKC", query or "")
    if NOT_TV.search(query):
        return True
    return any(not NEGATED_AFTER_WORD.match(query, match.end()) for match in MOVIE_WORDS.finditer(query))


GENRE_KEYS = ("genresAny", "genresAll", "genresNone")
# 값 이름 바로 뒤에서 그 값을 풀겠다고 하는 말("코미디는 이제 빼고", "배우 가는 빼줘", "장르 조건은 전부 빼고").
# 이름과 해제 동사 사이에는 조사·"조건/제한/지정"·부사·"전부/모두"만 올 수 있다.
# "계속 넣고"처럼 유지하는 말이 끼면 해제가 아니다
_AFTER_NAME = (
    r"(?:\s*(?:만[은는이을를도]|[은는이가을를도만]))?(?:\s*(?:조건|제한|지정)(?:\s*(?:만[은는이을를도]|[은는이가을를도만]))?)?"
    r"(?:\s*(?:이제|이젠|그만|더는|더\s*이상|좀|그냥))*"
    r"(?:\s*(?:전부|모두|다|싹))?\s*(?P<verb>" + RELEASE_STRICT.pattern + ")"
)


def _release_starts(query: str, name: str) -> set[int]:
    """문장에서 이 이름을 풀겠다고 말한 자리(이름이 시작하는 위치)들. 없으면 빈 집합(조건은 유지한다)."""
    if not name or name not in query:
        return set()  # 문장에 없는 이름은 정규식을 만들지 않는다(긴 이름 목록에서도 비용이 작다)
    # 이름이 더 긴 이름의 일부면("윤가람"의 "가람") 그 이름을 푼 것이 아니다.
    # 띄어 쓰지 않은 직함("배우윤가람")은 허용한다
    start = rf"(?:(?<![{HANGUL_WORD}])|(?<=배우)|(?<=감독)|(?<=출연))"
    return {
        match.start()
        for match in re.finditer(start + re.escape(name) + _AFTER_NAME, query)
        if not NEGATED_RELEASE.match(query, match.start("verb"))
    }


def _release_verbs(query: str, name: str) -> set[int]:
    """이 이름을 풀겠다는 해제 동사의 위치들(`_release_starts`와 같은 규칙)."""
    if not name or name not in query:
        return set()  # 문장에 없는 이름은 정규식을 만들지 않는다(긴 이름 목록에서도 비용이 작다)
    start = rf"(?:(?<![{HANGUL_WORD}])|(?<=배우)|(?<=감독)|(?<=출연))"
    return {
        match.start("verb")
        for match in re.finditer(start + re.escape(name) + _AFTER_NAME, query)
        if not NEGATED_RELEASE.match(query, match.start("verb"))
    }


def name_released(query: str, name: str) -> bool:
    """문장이 이 이름의 조건을 풀겠다고 분명히 말했는가. 확실하지 않으면 False(조건은 유지한다)."""
    return bool(_release_starts(query, name))


def released_names(query: str, names) -> set[str]:
    """이름들 중 문장이 풀겠다고 말한 것. 같은 자리에서 더 긴 이름이 함께 읽히면 그 긴 이름만 푼 것이다.

    "윤서은 빼고"는 "윤서"에 조사 "은"이 붙은 말로도 읽히지만 같은 자리에서 "윤서은"이 읽히면 긴 이름 하나만 푼다.
    """
    starts = {name: _release_starts(query, name) for name in dict.fromkeys(names)}
    found = {name for name, spots in starts.items() if spots}
    return {
        name
        for name in found
        if not any(
            len(other) > len(name) and other.startswith(name) and starts[name] & starts[other] for other in found
        )
    }


# 제목을 감싸는 따옴표. 제목 사이·앞뒤의 말을 비교할 때 공백과 함께 지운다
TITLE_QUOTES = "'\"‘’“”「」『』"
_GAP_NOISE = re.compile(rf"[\s{TITLE_QUOTES}]+")
# 해제 대상 앞에 이어지는 제목 사이의 말(공백·따옴표를 지운 뒤): 조사·"만"·겹조사·나열("와/과/이랑/하고/및/,")만
TITLE_LINK = re.compile(r"(?:만[은는을를이가도]?|[은는을를이가도의])?(?:와|과|이랑|랑|하고|및|,|·)?")
# 해제 대상 앞에 와도 특정 제목을 가리키지 않는 말("그럼 제외 조건은 빼줘", "기존 제외 조건은 다 빼줘")
WHOLE_FILLER = frozenset(
    "그럼 그리고 이제 이젠 일단 그냥 음 아 그래 좋아 응 네 이번엔 이번에는".split()
    + "모든 전부 다 기존 이전 아까 앞의 저장된".split()
)
# 앞 문장과 나누는 문장부호. "유지하고"·"말고" 같은 절 끝은 경계로 보지 않는다("시카고 제외…"의 "고"를 절 끝으로
# 오인하면 전체 해제가 된다). 같은 문장에 다른 말이 있으면 대상이 불분명한 것으로 보고 보존한다
SENTENCE_END = re.compile(r"[.!?\n]")
# 다른 조건을 유지하겠다는 앞 절의 끝("시간 제한은 유지하고", "장르는 그대로 두고", "배우 가는 계속 넣고",
# "시간 제한은 빼지 말고"). 이 앞 절은 해제 대상과 따로 읽는다. 단, 그 절에 이 종류의 저장된 제목이 있으면
# ("듄은 유지하고 …") 대상이 불분명한 것으로 본다
KEEP_CLAUSE_END = re.compile(r"(?:유지하|두|넣|놔두|남기|살리|지키|말)고\s*,?\s*$")


TITLE_GAP_MAX = 12  # 제목과 대상 사이 원문 길이 상한(공백·따옴표 포함)


def _compact(text: str) -> str:
    return _GAP_NOISE.sub("", text)


def _quoted(query: str, start: int, end: int) -> bool:
    return start > 0 and end < len(query) and query[start - 1] in TITLE_QUOTES and query[end] in TITLE_QUOTES


def _release_points(query: str, kind: str) -> list[int]:
    """이 종류의 조건을 받는 해제 대상이 시작하는 자리: "제외하는 조건은 빼줘"의 "제외", "그 조건은 빼줘"의 "그"."""
    points = []
    for match in _release_matches(RELEASE_TARGET, query):
        objs = match.group("objs")
        if not TYPE_WORDS[kind].search(objs):
            continue
        if kind == "EXCLUDE_TITLE_UNSUPPORTED" and not EXCLUDE_CONDITION.search(objs):
            continue
        points.append(match.start("objs"))
    points += [match.start() for match in _release_matches(DEMONSTRATIVE_TARGET, query)]
    return points


def title_release(query: str, titles: list[str], kind: str) -> tuple[set[str], bool]:
    """해제 동사가 받는 조건 앞에서 가리킨 저장된 제목과, 제목 없이 그 종류 전체를 풀었는지.

    - ({"듄"}, False): "듄만 제외하는 조건은 빼줘", "‘듄’을 제외하는 조건은 빼줘". 그 제목만 푼다.
    - (set(), True): "제외 조건은 빼줘", "그 조건은 빼줘". 해제 대상 앞(같은 문장)에 아무 말이 없거나 "그럼·기존"
      같은 말뿐이다. 종류 전체를 푼다.
    - (set(), False): 대상이 불분명하다. 아무것도 풀지 않는다(공통 스키마 5.1절: 대상이 분명한 해제만 적용).
      "아바타만 제외하는 조건은 빼줘"(저장되지 않은 제목), "듄을 제외하는 그 조건은 빼줘"(지시어 앞의 말),
      "듄만 제외하는 조건은 빼줘"에서 "듄"과 "듄만"이 둘 다 저장된 경우(따옴표가 없으면 어느 쪽인지 모른다).
    같은 문장에서 해제 대상 앞의 말은 제목·조사·나열·"그럼" 같은 말로 모두 설명되어야 한다. 하나라도 남으면 불분명이다
    ("듄은 유지하고 인터스텔라 제외는 빼줘"도 보존한다. 문장 해석은 #53에서 프롬프트로 옮기는 것을 평가한다).
    """
    query = unicodedata.normalize("NFKC", query or "")
    if len(query) > RELEASE_QUERY_MAX:
        return set(), False
    points = _release_points(query, kind)
    if not points:
        return set(), True  # 이 종류를 받는 해제 대상이 없다(호출하는 쪽은 이 종류를 풀지 않는다)
    spots = [
        (found.start(), found.end(), title)
        for title in dict.fromkeys(titles)
        if title and unicodedata.normalize("NFKC", title) in query
        for found in re.finditer(rf"(?<![{HANGUL_WORD}]){re.escape(unicodedata.normalize('NFKC', title))}", query)
    ]
    named: set[str] = set()
    whole = False
    for point in points:
        chain: set[str] = set()
        while True:  # 대상 바로 앞의 제목, 그 앞의 제목… 순서로 넓힌다
            linked = [  # 제목과 대상 사이는 조사·나열·따옴표뿐이라 짧다. 가까운 제목만 본다(긴 목록에서도 비용이 작다)
                spot
                for spot in spots
                if point - TITLE_GAP_MAX <= spot[1] <= point and TITLE_LINK.fullmatch(_compact(query[spot[1] : point]))
            ]
            if not linked:
                break
            first = min(spot[0] for spot in linked)  # 더 앞에서 시작하는(긴) 제목: "나의 듄"과 "듄"이면 "나의 듄"
            same_start = [spot for spot in linked if spot[0] == first]
            if len({spot[2] for spot in same_start}) > 1:  # "듄만"과 "듄"처럼 같은 자리에서 시작하는 제목이 여럿
                exact = [spot for spot in same_start if _quoted(query, spot[0], spot[1])]
                if len(exact) != 1:
                    return set(), False
                same_start = exact
            start, _, title = same_start[0]
            chain.add(title)
            point = start
        boundary = max((m.end() for m in SENTENCE_END.finditer(query, 0, point)), default=0)
        before = query[boundary:point]
        words = before.translate(str.maketrans(",·", "  ", TITLE_QUOTES)).split()
        kept_clause = KEEP_CLAUSE_END.search(before) and not any(
            start < point for start, _, _ in spots if start >= boundary
        )
        if not (all(word in WHOLE_FILLER for word in words) or kept_clause):
            return set(), False  # 대상 앞에 설명되지 않는 말이 남았다(저장되지 않은 제목, 지시어 앞의 말 등)
        named |= chain
        whole = whole or not chain
    return named, whole and not named


def _genre_name(genre_id: int) -> str | None:
    names = genre_names([genre_id])
    return names[0] if names else None


def restore_dropped(request: RagRequest, before: dict, held: dict, people_released: bool) -> None:
    """이전 해석의 인물·장르를, 이번 문장이 풀겠다고 분명히 말한 것만 풀고 나머지는 모델이 빠뜨렸어도 되돌린다.

    푼다고 보는 경우는 이름 바로 뒤에 해제 동사가 오는 때뿐이다("코미디는 빼고", "배우 가는 빼줘"). 이때는 모델이 남겨
    냈어도 그 값을 뺀다. 이름만 문장에 나오거나("배우 가는 계속 넣고 제목 제외만 빼줘") 해제인지 불확실하면 되돌린다.
    "장르 조건은 빼고"는 장르 전체를, "배우 조건은 빼줘"(people_released)는 인물 전체를 푼 것으로 보고
    모델 출력을 따른다.
    """
    query = unicodedata.normalize("NFKC", request.query or "")
    genre_all_released = name_released(query, "장르")
    released_genres = released_names(query, genres.COMMON_GENRES)
    for key in GENRE_KEYS:
        saved = before.get(key)
        have = [
            g for g in held.get(key, []) if _genre_name(g) not in released_genres
        ]  # 명시한 장르는 모델이 남겨도 뺀다
        if isinstance(saved, list) and saved and not genre_all_released:
            have_names = {name for name in map(_genre_name, have) if name}
            lost = [
                genre
                for genre in saved
                if genre not in have
                and (_genre_name(genre) is None or _genre_name(genre) not in have_names)
                and _genre_name(genre) not in released_genres
            ]
            have = list(dict.fromkeys([*have, *lost]))
        have = _within_limit(have)
        if have:
            held[key] = have
        else:
            held.pop(key, None)
    saved_people = before.get("people")
    named = released_names(query, [*(saved_people or []), *held.get("people", [])])
    have = [name for name in held.get("people", []) if name not in named]
    if isinstance(saved_people, list) and saved_people and not (people_released and not named):
        lost = [name for name in saved_people if name not in have and name not in named]
        have = [*[n for n in saved_people if n in have or n in lost], *have]
    have = _within_limit(list(dict.fromkeys(have)))
    if have:
        held["people"] = have
    elif "people" in held or named:
        held.pop("people", None)


SUPPORTED_LIST_KEYS = ("countries", "languages")


def _keep_supported(request: RagRequest, before: dict, effective: dict, held: dict, released: set[str]) -> None:
    """상한 초과·대상 불명 안내 뒤(previousChangeNotApplied)에는 지원 조건을 모두 보존한다(5.1절).

    모델이 빠뜨린 값은 되돌리고, 국가·언어 목록은 원소 단위로 합친다(모델이 일부만 내도 나머지를 잃지 않는다).
    시간 경계는 filters와 effectiveConditions 어느 쪽에 있었어도 되돌린다(TV 시간을 풀었으면 아래 TV 처리가 맡는다).
    이 요청에서 지원 조건을 이름으로 풀겠다는 말은 대상 불명 안내로 끝나 여기까지 오지 않는다(`target_unspecified`).
    장르·인물 이름 해제와 미지원 조건 종류는 hold_unsupported·restore_dropped가 앞에서 처리했다.
    """
    # 이번 질문이 제외 칸에 새로 넣은 코드는 포함 목록에 다시 합치지 않는다(공통 스키마 5.1절, docs #160).
    # 제외 칸 자체도 지원 조건이라 이전 값을 원소 단위로 보존한다.
    # 지금은 실행되지 않는 방어 코드다(리뷰 F-97-003): 이 함수는 이전 해석이 있는 요청에서만 돌고, 그런 요청은
    # 제외 칸이 있는 프롬프트를 쓰지 않는다(`uses_exclusion_prompt`). 그래서 모델 출력에 이번 질문의 제외 칸이 없고,
    # 이전 제외 칸은 `_interpreted`의 `exclusions.carry`가 붙인다.
    # 이 경로에도 제외 칸 프롬프트를 쓰게 되면 그때 동작한다
    said_out = {
        included: {code for code in held.get(excluded, []) if code not in (before.get(excluded) or [])}
        for included, excluded in exclusions.PAIRS
    }
    for key in SUPPORTED_LIST_KEYS:
        if before.get(key):
            kept = [code for code in before[key] if code not in said_out[key]]
            merged = list(dict.fromkeys([*kept, *held.get(key, [])]))
            if merged:
                held[key] = merged
            else:
                held.pop(key, None)
    for key in exclusions.FIELDS:
        if before.get(key):
            held[key] = list(dict.fromkeys([*before[key], *held.get(key, [])]))
    if "TV_RUNTIME_UNSUPPORTED" not in released:
        # 화면 선택·최종 수정의 시간은 이전 값보다 앞선다(공통 스키마 3절). 모델이 시간을 빠뜨려도 그 값을 쓴다
        # (combine은 시간을 모델 출력 기준으로 합친다). 최종 수정은 combine이 마지막에 다시 덮는다
        chosen = {
            **request.conditions.model_dump(exclude_unset=True),
            **request.finalOverrides.model_dump(exclude_unset=True),
        }
        for camel, public in RUNTIME_PAIRS:
            if camel in held:
                continue
            value = chosen.get(public, before.get(camel, effective.get(public)))
            if value is not None:
                held[camel] = value
    handled = {"scopeNote", "referenceTitles", "excludeTitles", "people", *GENRE_KEYS, "runtimeMin", "runtimeMax"}
    for key, value in before.items():
        if key in handled or key in SUPPORTED_LIST_KEYS or key in exclusions.FIELDS:
            continue
        if key == "media" and "TV_RUNTIME_UNSUPPORTED" in released:
            continue  # TV 시간을 푼 요청의 매체 처리는 hold_unsupported가 한다
        # 이미 있던 조건의 값을 모델이 바꿔도(빠뜨린 것이 아니라) 이전 값을 유지한다. 바꾸겠다는 말인지 모델의 변덕인지
        # 낱말로는 가를 수 없어서 조건을 유지하는 쪽을 택한다(알려진 한계, 문장 해석은 #53에서 평가)
        held[key] = value


def hold_unsupported(request: RagRequest, filters: dict) -> dict:
    """직전 안내를 이어받는 요청의 미지원 조건을 코드가 바로잡는다(공통 스키마 5.1절, `release_plan` 참고).

    풀겠다고 확실히 말한 종류만 풀고(이전 값만 지우고 이번에 새로 말한 값은 남긴다), 나머지 이전 조건은 모델이
    빠뜨렸으면 되돌린다. "model"과 코드가 없는 요청은 모델 출력을 그대로 둔다.
    매체를 드라마·예능으로 바꾸면 시간 조건은 쓰지 않으므로 되돌리지 않고(정책), 영화로 바꾸면 시간은 영화에도 적용된다.
    """
    previous = request.previousInterpretation
    mode, released, people_released = release_plan(request)
    if previous is None or mode == "model":
        return filters
    before = previous.filters.model_dump(exclude_unset=True)
    effective = previous.effectiveConditions.model_dump(exclude_unset=True)
    held = dict(filters)
    for kind, key in (
        ("EPISODE_TARGET_UNSUPPORTED", "scopeNote"),
        ("REFERENCE_TITLE_UNSUPPORTED", "referenceTitles"),
        ("EXCLUDE_TITLE_UNSUPPORTED", "excludeTitles"),
    ):
        if kind in released:
            if key == "scopeNote":
                fresh = ["episode"] if new_episode_requested(request) else []  # 새로 지정한 회차는 풀지 않는다
            else:
                saved = before.get(key, [])
                fresh = [v for v in held.get(key, []) if v not in saved]
                named, whole = title_release(request.query, saved, kind)
                if named or not whole:
                    # 제목을 가리킨 해제("듄만 제외하는 조건은 빼줘")는 그 제목만 푼다. 나머지 저장된 제목은 모델이
                    # 빠뜨렸어도 유지하고, 남은 조건의 안내도 이어진다(박준우 님 리뷰). 가리킨 제목이 저장된 제목과
                    # 맞지 않으면 대상이 불분명하므로 아무것도 풀지 않는다
                    fresh = [*[v for v in saved if v not in named], *fresh]
            if fresh and key == "scopeNote":
                held[key] = "episode"
            elif fresh:
                held[key] = fresh  # 이번에 새로 말한 값은 풀지 않는다
            else:
                held.pop(key, None)
        elif key in before and key not in held:
            held[key] = before[key]
        elif key in before and isinstance(before[key], list):
            # 모델이 목록의 일부만 돌려줘도 저장된 값은 풀겠다는 말이 없으면 유지한다(새로 말한 값은 더한다)
            # 저장된 값을 앞에 둔다. 합친 목록이 상한을 넘으면 자르지 않고 검색 전에 오류로 끝낸다(아래 검증)
            held[key] = list(dict.fromkeys([*before[key], *held[key]]))
    if (
        "REFERENCE_TITLE_UNSUPPORTED" in released
        and isinstance(held.get("excludeTitles"), list)
        and not EXCLUSION_WORDS.search(unicodedata.normalize("NFKC", request.query or ""))
    ):
        # 기준 작품을 풀겠다고 했는데 모델이 그 작품을 새 제외 제목으로 바꿔 냈다("빼"를 제외로 읽은 오해).
        # 문장에 제외를 말하는 낱말("제외", "말고", "걸러")이 없을 때만 보정한다. 있으면 진짜 제외 요청일 수 있어 둔다.
        reference = before.get("referenceTitles", [])
        kept = [t for t in held["excludeTitles"] if t in before.get("excludeTitles", []) or t not in reference]
        if kept:
            held["excludeTitles"] = kept
        else:
            held.pop("excludeTitles", None)
    # 지원 조건인 인물·장르는 이전에 있던 값이 모델 출력에서 빠졌어도, 문장이 그 값을 가리키며 풀겠다고 하지 않았으면
    # 되돌린다(5.1절: 지원 조건은 기존 규칙대로 유지). 인물 조건 전체를 풀겠다고 하면 모델 출력을 따른다
    restore_dropped(request, before, held, people_released)
    if request.previousChangeNotApplied:
        _keep_supported(request, before, effective, held, released)
    times = _tv_times(before, effective)
    if _had_tv_time(before, effective):
        if "TV_RUNTIME_UNSUPPORTED" in released:
            for camel, value in times.items():
                if held.get(camel) == value:
                    held.pop(camel, None)  # 이전 시간 경계만 푼다. 이번에 새로 말한 시간은 남긴다
        elif held.get("media") in (None, "tv", "movie"):
            if held.get("media") is None or (held["media"] == "movie" and not says_movie(request.query)):
                # 매체를 빠뜨렸거나, 영화를 말하지 않았는데 모델이 영화로 바꿔 냈다(시간만 바꾼 문장). TV를 유지한다
                held["media"] = "tv"
            for camel, value in times.items():
                if value is not None and camel not in held:
                    held[camel] = value
    return held


# 회차 지정 표현("3화", "제3회", "에피소드 2", "회차"). 해제한 표현이 이전 의미 검색 문장에서 되살아나지 않게 한다
EPISODE_EXPRESSION = re.compile(r"제?\s*[0-9]+\s*(?:화|회차|회)|에피소드\s*[0-9]*|회차")


# 풀겠다고 한 회차 표현을 뺀 나머지 문장에서 새 회차를 지정하는 말("5화", "제3회", "에피소드 2", "다음 회차", "최신화")
NEW_EPISODE = re.compile(
    r"[0-9]+\s*(?:화|회차)|제\s*[0-9]+\s*회|에피소드\s*[0-9]+|(?:첫|마지막|최신|다음|이번)\s*(?:회차|에피소드)|(?:첫|마지막|최신|다음)\s*화(?!면)"
)
# 회차 표현 바로 뒤에 붙어 새 회차를 고르는 말이 아니게 하는 말("5화 이상 본 작품", "5화 말고 시즌 전체")
NOT_AN_EPISODE_PICK = re.compile(r"\s*(?:이상|이하|이내|넘|째|미만)|[은는을를이가]?\s*(?:말고|제외|빼|아니)")


def new_episode_requested(request: RagRequest) -> bool:
    """이전 회차를 풀면서 새 회차를 지정했는가("이전 회차는 빼고 이번엔 5화로"). 새 회차 조건은 남아 안내로 이어진다."""
    query = unicodedata.normalize("NFKC", request.query or "").strip()
    if len(query) > RELEASE_QUERY_MAX:
        return False
    spans = [
        match.span()
        for match in _release_matches(RELEASE_TARGET, query)
        if TYPE_WORDS["EPISODE_TARGET_UNSUPPORTED"].search(match.group("objs"))
    ]
    rest = query
    for start, end in sorted(spans, reverse=True):
        rest = rest[:start] + " " + rest[end:]
    return any(not NOT_AN_EPISODE_PICK.match(rest, match.end()) for match in NEW_EPISODE.finditer(rest))


def strip_episode(semantic: str) -> str:
    cleaned = EPISODE_EXPRESSION.sub(" ", semantic)
    cleaned = re.sub(rf"(?:^|\s)[{PARTICLES}](?=\s|$)", " ", cleaned)  # 표현을 지우고 남은 조사
    return re.sub(r"\s+", " ", cleaned).strip()


def without_person_refs(request: RagRequest) -> RagRequest:
    """이전 해석에서 `personRefs`(ID를 아는 인물의 짝)를 떼어 낸 요청.

    해석 단계의 기존 코드는 이 칸을 보지 않는다. 짝은 조건이 아니라 `people`에 딸린 표시라서, 해석이 끝난 뒤
    `with_person_refs`가 최종 인물 조건에 맞춰 다시 붙인다. 짝이 없는 요청은 그대로 돌려준다.

    짝이 있는 이름은 해석 동안만 NFC로 맞춘다. 해석은 모델이 낸 이름을 NFC로 정리해 이전 이름과 글자 그대로
    견주므로, 자모가 풀려 저장된 이름(NFD)을 그대로 두면 "그 사람은 빼줘"가 대상을 찾지 못한다. 받은 글자는
    `with_person_refs`가 끝에서 되돌린다.
    """
    previous = request.previousInterpretation
    if previous is None or previous.filters.personRefs is None:
        return request
    data = previous.model_dump(exclude_unset=True)
    paired = {ref["name"] for ref in data["filters"].pop("personRefs")}
    people = data["filters"].get("people") or []
    composed = [unicodedata.normalize("NFC", name) if name in paired else name for name in people]
    if len(set(composed)) == len(people):  # 표기만 다른 같은 이름이 따로 있으면 겹치므로 그대로 둔다
        data["filters"]["people"] = composed
    data["conditionSources"].pop("filters.personRefs", None)
    return request.model_copy(update={"previousInterpretation": Interpretation.model_validate(data)})


def with_person_refs(request: RagRequest, result: "Interpreted") -> "Interpreted":
    """해석 결과에 `personRefs`를 정해 붙인다(공통 스키마 2절 "정해진 인물 전달", 3절). `request`는 떼기 전 요청이다.

    짝의 출처는 둘뿐이다: 이번 요청의 `person`(첫 요청, 추천으로 해석됐을 때만) 또는 이전 해석의 `personRefs`.
    최종 `people`에 이름이 남은 짝만 남긴다. 그래서 인물 조건을 유지하거나 더하면 남고, 풀거나 바꾸면 빠진다.
    유지·해제·교체·추가의 판단은 그 환경의 후속 해석이 정한 `people`을 그대로 따른다.

    이름은 받은 글자 그대로 둔다. 이어받는 길에 이름 정리(NFC)를 거쳐 표기만 달라진 같은 이름은 짝의 이름으로
    되돌린다(검색 함수는 글자를 정규화하지 않아, 달라진 표기로는 그 인물을 찾지 못한다).
    이번 변경을 적용하지 않는 안내(상한 초과·대상 불명)는 이전 해석을 그대로 돌려주므로 짝도 그대로다.
    """
    previous = request.previousInterpretation
    if result.change_code is not None and previous is not None:
        result.interpretation = previous.model_dump(exclude_unset=True)
        return result
    state = result.interpretation
    before = previous.filters.model_dump(exclude_unset=True) if previous else {}
    fresh = request.person is not None
    if fresh:
        refs = [request.person.model_dump(exclude_unset=True)] if state["intent"] in ("recommend", "refine") else []
    else:
        refs = list(before.get("personRefs") or [])
    if not refs:
        return result
    filters, sources = state["filters"], state["conditionSources"]
    people = filters.get("people") or []
    as_given = {unicodedata.normalize("NFC", ref["name"]): ref["name"] for ref in refs}
    restored = list(dict.fromkeys(as_given.get(unicodedata.normalize("NFC", name), name) for name in people))
    if restored != people:
        filters["people"] = restored
        if not fresh and before.get("people") == restored:
            sources["filters.people"] = "PREVIOUS_INTERPRETATION"
    kept = [ref for ref in refs if ref["name"] in restored]
    if not kept:
        return result
    filters["personRefs"] = kept
    inherited = not fresh and kept == before.get("personRefs")
    sources["filters.personRefs"] = "PREVIOUS_INTERPRETATION" if inherited else "CURRENT_TEXT"
    try:
        Interpretation.model_validate(state)  # 짝을 붙인 뒤의 모양과 크기 상한을 다시 본다
    except ValueError:
        raise SearchError(502, "AI_UPSTREAM_ERROR") from None
    return result


def released_titles(request: RagRequest, filters: dict) -> list[str]:
    """직전 안내를 받은 뒤 이번 해석에서 기준 작품·제외 작품 어느 쪽에도 남지 않은 제목(해제된 조건)."""
    previous = request.previousInterpretation
    if (request.previousConditionNoticeCode is None and not request.previousChangeNotApplied) or previous is None:
        return []
    data = previous.filters.model_dump(exclude_unset=True)
    kept = {title for key in ("referenceTitles", "excludeTitles", "people") for title in filters.get(key, [])}
    return [
        title
        for key in ("referenceTitles", "excludeTitles", "people")
        for title in data.get(key, [])
        if title not in kept
    ]


def strip_titles(semantic: str, titles: list[str], keep: list[str] = ()) -> str:
    """해제한 조건의 제목이 이전 의미 검색 문장에 남아 조건이 되살아나지 않게, 같은 표현만 지운다.

    더 긴 낱말의 일부(예: 제목 "봄"과 "봄날")는 지우지 않는다. 제목 뒤의 조사는 함께 지운다. 남아 있는 조건의 제목
    (keep)이 해제한 제목을 품으면(남은 "듄: 파트 2"와 푼 "듄") 원문에서 그 긴 제목이 차지한 구간은 지우지 않는다.
    """
    released = sorted({t for t in titles if t}, key=len, reverse=True)
    if not released:
        return " ".join(semantic.split())
    guarded = [t for t in keep if t not in released and any(r in t for r in released)]
    protected = [(m.start(), m.end()) for title in guarded for m in re.finditer(re.escape(title), semantic)]
    pattern = re.compile(
        rf"(?<![{HANGUL_WORD}])(?:{'|'.join(map(re.escape, released))})[{PARTICLES}]*(?![{HANGUL_WORD}])"
    )

    def drop(match: re.Match) -> str:
        inside = any(start < match.end() and match.start() < end for start, end in protected)
        return match.group(0) if inside else " "

    return " ".join(pattern.sub(drop, semantic).split())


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
        and (request.previousConditionNoticeCode is not None or bool(request.previousChangeNotApplied))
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


async def interpret(
    app: FastAPI, settings: Settings, request: RagRequest, labels: dict, deadline: datetime, after_find: bool = False
) -> Interpreted:
    """해석 단계. ID를 아는 인물의 짝(`personRefs`)은 떼어 두었다가 해석이 끝난 뒤 최종 인물 조건에 맞춰 붙인다.

    `after_find`는 직전이 줄거리 찾기 결과인 요청이다(스위치가 켜졌을 때만 참으로 온다, `app/pipeline.py`).
    """
    result = await _interpret(app, settings, without_person_refs(request), labels, deadline, after_find)
    return with_person_refs(request, result)


async def _interpret(
    app: FastAPI, settings: Settings, request: RagRequest, labels: dict, deadline: datetime, after_find: bool = False
) -> Interpreted:
    from app import followup  # 변경 표시 경로. 이 모듈이 interpret를 가져다 쓰므로 여기서 가져온다

    if followup.applies(request, settings):
        # 이전 추천·수정 해석이 있는 후속 요청: 모델은 바뀐 것만 표시하고 코드가 이전 조건에 적용한다
        return await followup.interpret(app, settings, request, labels, deadline, after_find)
    with_exclusions = uses_exclusion_prompt(settings, request)
    version, system, schema = prompt_parts(with_exclusions, settings.plot_search_enabled)
    raw, metrics = await generate_json(
        app,
        settings,
        system,
        user_input(request, labels, with_exclusions),
        schema,
        deadline,
        label=("interpret", version),
        trace_output=True,  # 모델 출력 원문은 LANGFUSE_CAPTURE_TEXT가 켜진 로컬·평가에서만 추적에 실린다
    )
    track = {"intent": None}  # 상한을 잰 시점의 최종 intent(되묻기를 refine으로 바꾼 뒤 값)
    try:
        result = _interpreted(request, raw, metrics, track, with_exclusions)
    except LimitExceeded:
        if _limit_notice_allowed(settings, request, track["intent"]):
            notice = _change_notice(request, metrics, condition_notice.LIMIT_EXCEEDED)
            notice.prompt_version = version
            return notice
        raise  # 그 밖의 상한 초과는 값을 자르거나 검색하지 않고 검색 전 502(5.1절)
    result.prompt_version = version
    return result


def _limit_notice_allowed(settings: Settings, request: RagRequest, intent: object) -> bool:
    """상한 초과를 안내로 끝낼 수 있는가: 유효한 recommend/refine 이전 해석이 있는 CHAT이고 최종 intent도 그렇다.

    previousChangeNotApplied가 없는 요청(이 흐름에 처음 들어오는 경로)은 스위치가 켜져 있을 때만 새 안내를 만든다.
    필드가 있는 요청은 이미 안내를 받은 대화라 스위치와 상관없이 처리한다(5.1절 롤백 순서 1·2단계).
    """
    previous = request.previousInterpretation
    return (
        request.requestKind == "CHAT"
        and previous is not None
        and previous.intent in ("recommend", "refine")
        and intent in ("recommend", "refine")
        and (settings.condition_limit_notice_enabled or bool(request.previousChangeNotApplied))
    )


def _change_notice(request: RagRequest, metrics: dict | None, code: str) -> Interpreted:
    """이번 변경을 적용하지 않는 안내. 해석은 요청의 이전 해석 그대로다(누락과 빈 배열을 구분해 보존)."""
    previous = request.previousInterpretation
    assert previous is not None  # 호출하는 쪽이 확인한다
    return Interpreted(previous.model_dump(exclude_unset=True), "", [], metrics, change_code=code)


def _interpreted(
    request: RagRequest, raw: dict, metrics: dict | None, track: dict, with_exclusions: bool = False
) -> Interpreted:
    # 형식·필드 검증(502)은 여기서 먼저 끝난다. 목록 길이는 세지 않는다(상한은 최종 조건에서 잰다)
    intent, filters, semantic, question = clean(raw, zero_runtime_keys(request))
    track["intent"] = intent
    if (
        request.previousChangeNotApplied
        and intent in ("recommend", "refine", "clarify")
        and target_unspecified(request)
    ):
        # 짧은 동의·대상 불명 해제: 새 조건을 적용하지 않고 상한도 검사하지 않는다. 되묻기여도 이 안내가 먼저다
        return _change_notice(request, metrics, condition_notice.TARGET_UNSPECIFIED)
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
    track["intent"] = intent
    if request.person is not None and intent in ("recommend", "refine"):
        # 정해진 인물(공통 스키마 2절): 해석이 뽑은 이름은 쓰지 않고 받은 이름 하나로 정한다. 모델 출력의 이름 정리
        # (`_names`: NFC·공백)를 거치지 않게 여기서 넣는다. 검색 문장은 고치지 않는다
        filters = {**filters, "people": [request.person.name]}
    if intent in ("recommend", "refine"):
        filters = hold_unsupported(request, filters)
    released = released_titles(request, filters)
    kept_titles = [title for key in ("referenceTitles", "excludeTitles", "people") for title in filters.get(key, [])]
    semantic = strip_titles(semantic, released, kept_titles)
    if "EPISODE_TARGET_UNSUPPORTED" in released_types(request) and not new_episode_requested(request):
        semantic = strip_episode(semantic)  # 새로 지정한 회차는 저장 문장에서도 지우지 않는다
    if intent in ("recommend", "refine") and not semantic:
        # 해제한 조건 표현이 다시 들어가지 않게, 이어받는 요청의 빈 문장은 이전 문장(제목 제거)으로 채운다
        episode_released = "EPISODE_TARGET_UNSUPPORTED" in released_types(request)
        fallback = ""
        if previous and (released or episode_released):
            fallback = strip_titles(previous.semanticQuery, released, kept_titles)
            fallback = strip_episode(fallback) if episode_released else fallback
        semantic = fallback or (DEFAULT_SEMANTIC if (released or episode_released) else request.query or "")
    previous_filters = previous.filters.model_dump(exclude_unset=True) if previous else {}
    if not with_exclusions and intent == "refine":
        # 모델이 제외 칸을 보지 못했다(스위치 꺼짐). 이전 해석에 있던 제외 칸은 사용자가 풀 때까지 이어진다(3절)
        filters = exclusions.carry(filters, previous_filters)
    # 겹침 정리와 빈 칸 생략(5.1절 처리 순서 ②). 제외 칸 프롬프트는 첫 요청에만 쓴다(`uses_exclusion_prompt`)
    filters = exclusions.resolve(filters, previous_filters, model_sees_exclusions=with_exclusions)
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
        if exceeds_limits(interpretation) and only_limits_fail(interpretation):
            # 저장된 값과 새 값을 합쳐 목록·해석 크기 상한을 넘었다. 새 값을 버리고 이어가지 않는다
            raise LimitExceeded() from None
        raise SearchError(502, "AI_UPSTREAM_ERROR") from None
    return Interpreted(interpretation, question, ignored, metrics, find_by=find_by(raw))
