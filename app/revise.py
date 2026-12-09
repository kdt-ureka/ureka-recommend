"""모델이 표시한 조건 변경의 적용·검사 (이슈 #53, 후속 요청의 변경 표시 경로 `app/followup.py`가 쓴다).

이 모듈은 문장을 읽지 않는다. 모델이 낸 `detail_intent`·`set`·`release`와 요청 문맥(직전 안내 코드, 변경 미적용
플래그)만 보고 이전 조건에 변경을 적용한다. 조건은 프롬프트 출력과 같은 snake_case 평탄 사전이다(장르는 이름).

- 형식 오류(스키마·자료형·허용 밖 enum): `SearchError(502)`.
- 표시 오류(의미가 어긋난 표시): 이번 변경 전체를 보류하고 `mark_errors`에 사유를 남긴다.
- 적용 순서: release 먼저, 그다음 set. 문맥(직전 안내 코드·변경 미적용 플래그)별 규칙은 `apply`에 있다.
"""

import copy
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app import genres
from app.errors import SearchError

LIST_FIELDS = (
    "genres_any",
    "genres_all",
    "genres_none",
    "country",
    "lang",
    "reference_titles",
    "exclude_titles",
    "people",
    "countries_none",
    "lang_none",
)
# 질문에서 뺀 나라·원어(해석의 제외 칸 `countriesNone`·`languagesNone`, 이슈 #90). 다른 목록 필드와 같은 경로로 파싱·
# 검사·적용한다(L-267). 응답 형식에는 `EXCLUSION_FILTERS_ENABLED`가 켜졌을 때만 들어간다(`followup`이 정한다).
# 다른 목록 필드와 다른 점: 값은 코드로 정리하고(나라 대문자·원어 소문자), replace도 더하기로 적용한다(L-262: 근거
# 구절이 없는 replace가 사용자가 풀지 않은 이전 제외를 지우면 안 된다. 이전 제외는 근거 있는 release로만 풀린다)
EXCLUSION_FIELDS = ("countries_none", "lang_none")
CODE_FIELDS = ("country", "lang", "countries_none", "lang_none")  # 두 글자 코드 목록(나라는 대문자, 원어는 소문자)
UPPER_CODE_FIELDS = ("country", "countries_none")
SCALAR_FIELDS = (
    "media",
    "runtime_min",
    "runtime_max",
    "seasons_min",
    "seasons_max",
    "episodes_min",
    "episodes_max",
    "kids_safe",
    "rating_max",
    "release_year_min",
    "release_year_max",
    "scope_note",
)
ALL_FIELDS = LIST_FIELDS + SCALAR_FIELDS
# 풀 수만 있는 목록 필드(set에는 쓰지 못한다). 화면에서 고른 장르: 문장으로 정한 장르 필터와 같은 이름이
# 양쪽에 있을 수 있어, 어느 쪽을 푸는지 표시가 구분해야 한다. 이전 값은 부르는 쪽이 평탄 조건에 넣어 준다
RELEASE_ONLY_FIELDS = ("selected_genres",)
GROUPS = {
    "genres": ("genres_any", "genres_all", "genres_none"),
    "runtime": ("runtime_min", "runtime_max"),
    "release_year": ("release_year_min", "release_year_max"),
    "episodes": ("episodes_min", "episodes_max"),
    "seasons": ("seasons_min", "seasons_max"),
}
RUNTIME_FIELDS = GROUPS["runtime"]
DETAIL_INTENTS = (
    "new",
    "restart",
    "change",
    "release",
    "same_again",
    "agree_unclear",
    "clarify",
    "title_search",
    "out_of_scope",
)
OPS = ("add", "replace")
OUTER = {
    "new": ("recommend",),
    "restart": ("recommend",),
    "change": ("refine", "recommend"),
    "release": ("refine",),
    "same_again": ("refine",),
    "agree_unclear": ("refine", "clarify"),
    "clarify": ("clarify",),
    "title_search": ("title_search",),
    "out_of_scope": ("out_of_scope",),
}
# 직전 안내 코드가 가리키는 조건(`ref: unspecified`를 푸는 대상, 5.1절). 회차는 scopeNote 한 필드뿐이다.
NOTICE_TARGETS = {
    "EXCLUDE_TITLE_UNSUPPORTED": ("exclude_titles",),
    "REFERENCE_TITLE_UNSUPPORTED": ("reference_titles",),
    "EPISODE_TARGET_UNSUPPORTED": ("scope_note",),
    "TV_RUNTIME_UNSUPPORTED": RUNTIME_FIELDS,
}
WIRE_REF = "@unspecified"  # 응답 스키마에서 `ref: unspecified`를 나타내는 field 값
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
MEDIA_VALUES = ("movie", "series", "variety", "tv")
RATING_VALUES = ("ALL", "12", "15", "19")
# 채점·응답 슬롯 이름
SLOT = {"exclude_titles": "excludeTitles", "reference_titles": "referenceTitles", "scope_note": "scopeNote"}


@dataclass(frozen=True)
class Set:
    field: str
    op: str
    value: object


@dataclass(frozen=True)
class Release:
    field: str | None  # None이면 `ref: unspecified`
    value: object = None
    # 사용자 문장에서 옮겨 적은 근거 구절. None이면 근거를 받지 않는 형식(코드 안에서 만든 표시)이라 대조하지 않는다
    quote: str | None = None


@dataclass
class Marks:
    intent: str
    detail_intent: str
    sets: list[Set] = field(default_factory=list)
    releases: list[Release] = field(default_factory=list)
    semantic_query: str = ""
    clarify_question: str = ""


@dataclass
class Revised:
    """적용 결과. `conditions`는 최종 평탄 조건, `changes`는 채점용 변경 표시다."""

    conditions: dict
    changes: dict
    outcome: str  # "applied" | "held"(대상 불명·표시 오류 보류) | "no_change"
    hold_code: str | None = None  # "CONDITION_TARGET_UNSPECIFIED"(변경 미적용 요청의 대상 불명)일 때만
    mark_errors: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    # 이번 문장이 값을 새로 정하거나 바꾼 조건(출처·가산점 명시 판정용). 이미 있는 값을 같은 값으로 다시 적은
    # 표시는 변화 없음이라 여기에 없다. 보류한 결과에서는 표시에 적힌 필드 그대로다(쓰는 쪽이 보류를 먼저 본다)
    explicit: set[str] = field(default_factory=set)
    replaced: set[str] = field(default_factory=set)  # 값 검사를 통과한 set 가운데 값 전체를 바꾼(replace) 필드
    semantic_changed: bool = False
    # 풀라는 표시가 대상·값 확인을 거쳐 실제로 푼 필드. 범위가 뒤집혀 밀린 경계(`changes.released`에만 있다)와 구분한다
    freed: set[str] = field(default_factory=set)
    # 이번 문장이 결과에서 빼라고 새로 정한 장르 이름. 손대기 전부터 제외였던 이름을 다시 적은 것은 여기에 없다
    excluded: set[str] = field(default_factory=set)


# ---------------------------------------------------------------- 파싱(형식 오류 = 502)


def _bad() -> SearchError:
    return SearchError(502, "AI_UPSTREAM_ERROR")


def _norm(value: object) -> object:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value).strip()
    return value


def _norm_list(values: object) -> list:
    if not isinstance(values, list):
        raise _bad()
    out = []
    for item in values:
        if not isinstance(item, str):
            raise _bad()
        item = _norm(item)
        if item and item not in out:
            out.append(item)
    return out


def codes(name: str, values: list) -> list:
    """코드 목록 필드의 값을 정리한다: 두 글자 영문만, 나라는 대문자·원어는 소문자, 중복 없이."""
    upper = name in UPPER_CODE_FIELDS
    kept = [v.upper() if upper else v.lower() for v in values if isinstance(v, str) and len(v) == 2 and v.isascii()]
    return list(dict.fromkeys(v for v in kept if v.isalpha()))


def parse(raw: dict) -> Marks:
    """모델 원 출력에서 표시를 꺼낸다. 스키마·자료형·허용 밖 enum은 502다."""
    if not isinstance(raw, dict):
        raise _bad()
    detail, intent = raw.get("detail_intent"), raw.get("intent")
    if detail not in DETAIL_INTENTS or intent not in ("recommend", "refine", "clarify", "title_search", "out_of_scope"):
        raise _bad()
    sets, releases = raw.get("set"), raw.get("release")
    if not isinstance(sets, list) or not isinstance(releases, list):
        raise _bad()
    marks = Marks(intent=intent, detail_intent=detail)
    for item in sets:
        if not isinstance(item, dict) or set(item) != {"field", "op", "value"}:
            raise _bad()
        name, op, value = item["field"], item["op"], item["value"]
        if name not in ALL_FIELDS or op not in OPS:
            raise _bad()
        if name in LIST_FIELDS:
            value = _norm_list(value) if isinstance(value, list) else value
            if not isinstance(value, list):
                raise _bad()
            if name in EXCLUSION_FIELDS:
                # 해제 값과 같은 규칙으로 먼저 정리한다: 표기만 다른 코드끼리 충돌을 보고(F-90-008), 남는 코드가
                # 없으면 빈 값으로 보류한다(F-90-004)
                value = codes(name, value)
        elif isinstance(value, (list, dict)):
            raise _bad()
        else:
            value = _norm(value)
        marks.sets.append(Set(name, op, value))
    for item in releases:
        if not isinstance(item, dict):
            raise _bad()
        quote = item.get("quote")
        if "quote" in item and not isinstance(quote, str):
            raise _bad()
        if set(item) - {"quote"} == {"ref"}:
            if item["ref"] != "unspecified":
                raise _bad()
            marks.releases.append(Release(None, quote=quote))
            continue
        if set(item) - {"quote"} != {"field", "value"}:
            raise _bad()
        name = item["field"]
        if name not in ALL_FIELDS and name not in GROUPS and name not in RELEASE_ONLY_FIELDS:
            raise _bad()
        value = item["value"]
        if isinstance(value, list):
            value = _norm_list(value)
            if name in EXCLUSION_FIELDS and value:
                # 이전 제외(정리된 코드)와 견줄 수 있게 같은 규칙으로 정리한다. 남는 코드가 없으면 원래 값을 둔다: 빈
                # 목록으로 바꾸면 칸 전체 해제가 된다. 원래 값은 이전 제외에 없어 없는 대상으로 무시된다
                value = codes(name, value) or value
        elif isinstance(value, dict):
            raise _bad()
        else:
            value = _norm(value)
        marks.releases.append(Release(name, value, quote))
    query, question = raw.get("semantic_query"), raw.get("clarify_question")
    if not isinstance(query, str) or not isinstance(question, str):
        raise _bad()
    marks.semantic_query = _norm(query)
    marks.clarify_question = _norm(question)
    return marks


def _wire_value(name: str, items: object):
    """응답 스키마의 값(문자열 배열)을 필드 종류에 맞는 값으로. 빈 배열은 None(빈 값)이다."""
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise _bad()
    if name in LIST_FIELDS or name in RELEASE_ONLY_FIELDS:
        return items
    if not items:
        return None
    if len(items) != 1:
        raise _bad()
    text = items[0].strip()
    if name in INT_FIELDS:
        try:
            return int(text)
        except ValueError:
            raise _bad() from None
    if name == "kids_safe":
        if text.lower() not in ("true", "false"):
            raise _bad()
        return text.lower() == "true"
    return text


def parse_wire(raw: dict) -> Marks:
    """Gemini 응답 스키마 형식(값이 항상 문자열 배열, `@unspecified`)을 표시 형식으로 바꿔 `parse`한다."""
    if not isinstance(raw, dict) or not isinstance(raw.get("set"), list) or not isinstance(raw.get("release"), list):
        raise _bad()
    sets, releases = [], []
    for item in raw["set"]:
        if not isinstance(item, dict) or set(item) != {"field", "op", "value"} or item["field"] not in ALL_FIELDS:
            raise _bad()
        sets.append({**item, "value": _wire_value(item["field"], item["value"])})
    for item in raw["release"]:
        if not isinstance(item, dict) or set(item) != {"field", "value", "quote"} or not isinstance(item["quote"], str):
            raise _bad()  # 모델 출력에는 근거 구절이 반드시 있다(없으면 형식 오류)
        name, quote = item["field"], item["quote"]
        if name == WIRE_REF:
            if item["value"] != []:
                raise _bad()
            releases.append({"ref": "unspecified", "quote": quote})
            continue
        if name not in ALL_FIELDS and name not in GROUPS and name not in RELEASE_ONLY_FIELDS:
            raise _bad()
        if name in GROUPS and item["value"] != []:
            raise _bad()
        value = _wire_value(name, item["value"]) if name not in GROUPS else None
        releases.append({"field": name, "value": value if value != [] else None, "quote": quote})
    return parse({**raw, "set": sets, "release": releases})


# ---------------------------------------------------------------- 표시 오류 검사


def _empty(value: object) -> bool:
    return value is None or value == [] or value == ""


def check_marks(marks: Marks) -> list[str]:
    """표시 오류(보류 사유) 목록. 비어 있으면 일관된 표시다. 문맥과 무관한 검사만 한다."""
    errors = []
    detail = marks.detail_intent
    if any(_empty(s.value) for s in marks.sets):
        errors.append("EMPTY_SET_VALUE")
    for s in marks.sets:
        for r in marks.releases:
            if detail in ("new", "restart"):
                # 새로 시작에서 이름을 적은 해제는 적용하지 않으므로(아래) 이번 문장의 set과 부딪칠 것이 없다.
                # 화면 장르 해제(`RELEASE_ONLY_FIELDS`)는 set에 쓸 수 없는 이름이라 애초에 겹치지 않는다
                continue
            if (
                r.field == s.field
                and s.field in LIST_FIELDS
                and isinstance(r.value, list)
                and isinstance(s.value, list)
            ):
                if set(r.value) & set(s.value):
                    errors.append("RELEASE_SET_CONFLICT")
    if detail in ("new", "restart") and any(r.field is None for r in marks.releases):
        # 새로 시작에는 가리킬 직전 안내가 없다. 이름을 적은 해제는 어긋난 표시로 보지 않는다. 실제 모델이 새로
        # 시작하면서 버려질 이전 조건을 release에 적는 일이 있는데, 어차피 버려지는 조건이라 적용할 때 무시한다
        errors.append("DETAIL_STRUCTURE")
    elif detail == "release" and not marks.releases:
        errors.append("DETAIL_STRUCTURE")
    elif detail == "same_again" and marks.releases:
        errors.append("DETAIL_STRUCTURE")
    elif detail == "agree_unclear" and marks.sets and not marks.releases:
        errors.append("DETAIL_STRUCTURE")
    elif detail == "change" and not marks.sets and not marks.semantic_query:
        errors.append("DETAIL_STRUCTURE")
    if marks.intent not in OUTER[detail]:
        errors.append("INTENT_MISMATCH")
    return list(dict.fromkeys(errors))


# ---------------------------------------------------------------- 적용


def _expand(name: str) -> tuple[str, ...]:
    return GROUPS.get(name, (name,))


def _present(cond: dict, name: str) -> bool:
    return not _empty(cond.get(name)) and not (name == "kids_safe" and cond.get(name) is False)


def _slot(name: str) -> str:
    return SLOT.get(name, name)


def _target_present(cond: dict, release: "Release") -> bool:
    """명시 해제의 대상이 지금 조건에 실제로 있는가.

    적용하는 쪽(`apply`, `followup.selected_release`)과 같은 범위로 본다.

    - 값을 고르지 않은 해제: 그 필드(묶음이면 그 가운데 하나)에 값이 있으면 있다. 장르 조건 전체(`genres`)는
      화면에서 고른 장르도 함께 푸므로, 화면 장르만 있어도 있다.
    - 값을 고른 해제: 고른 값이 **모두** 있어야 한다(묶음 이름에는 값을 고를 수 없다, `parse_wire`).
      하나라도 없으면 무엇을 가리킨 것인지 정할 수 없다. 있는 값만 풀면 요청의 일부만 적용된다.
    """
    names = _expand(release.field)
    if release.value is None:
        if release.field == "genres" and any(_present(cond, name) for name in RELEASE_ONLY_FIELDS):
            return True
        return any(_present(cond, name) for name in names)
    wanted = release.value if isinstance(release.value, list) else [release.value]

    def held_in(name: str, value: object) -> bool:
        if not _present(cond, name):
            return False
        if name in LIST_FIELDS or name in RELEASE_ONLY_FIELDS:
            return value in cond[name]
        return cond[name] == value

    return bool(wanted) and all(any(held_in(name, value) for name in names) for value in wanted)


def _valid_set(item: Set) -> tuple[Set | None, str | None]:
    """적용 전 값 검사. 서비스가 허용하지 않는 값은 버리고, 남는 값이 없으면 이 변경은 무효다(이전 값 유지).

    허용 범위는 `interpret.clean`과 같다. 적용 뒤에 버리면 이전 값만 사라지고 변경 표시는 남기 때문에 먼저 거른다.
    """
    name, value = item.field, item.value
    if name in ("genres_any", "genres_all", "genres_none"):
        kept = [v for v in value if v in genres.COMMON_GENRES]
    elif name in CODE_FIELDS:
        kept = codes(name, value)
    elif name in LIST_FIELDS:
        kept = [v for v in value if isinstance(v, str) and v]
    elif name == "media":
        kept = value if value in MEDIA_VALUES else None
    elif name in INT_FIELDS:
        ok = type(value) is int and value >= 0 and (value > 0 or name in RUNTIME_FIELDS)
        if ok and name.startswith("runtime") and value > 600:
            ok = False
        if ok and name == "release_year_max" and value > datetime.now(UTC).year:
            ok = False  # "2020년대"(~2029) = 상한 없음
        if ok and name.startswith("release_year") and value > 9999:
            ok = False
        kept = value if ok else None
    elif name == "kids_safe":
        kept = value if isinstance(value, bool) else None
    elif name == "rating_max":
        kept = value if value in RATING_VALUES else None
    elif name == "scope_note":
        kept = value if value == "episode" else None
    else:
        kept = value
    if kept is None or kept == []:
        return None, f"INVALID_SET:{name}"
    return Set(name, item.op, kept), None


def _held_new(marks: Marks) -> dict:
    out: dict = {}
    for s in marks.sets:
        if not _empty(s.value):
            out[_slot(s.field)] = copy.deepcopy(s.value)
    return out


def apply(previous: dict, marks: Marks, *, notice_code: str | None = None, change_not_applied: bool = False) -> Revised:
    """이전 평탄 조건(`previous`, 없으면 {})에 표시를 적용한다.

    `new`·`restart`와 이전 해석이 없는 요청은 `set`만으로 새 조건을 만든다(이전 문장의 조건은 쓰지 않는다).
    화면에서 고른 장르(`RELEASE_ONLY_FIELDS`)는 새로 시작해도 이어지므로 남겨 두어 풀 수 있게 한다. 그 밖의 해제
    표시는 대상(이전 문장의 조건)이 이미 버려졌으므로 없는 대상으로 무시된다.
    """
    errors = check_marks(marks)
    if marks.detail_intent in ("new", "restart"):
        start = {name: copy.deepcopy(previous[name]) for name in RELEASE_ONLY_FIELDS if name in previous}
    else:
        start = copy.deepcopy(previous)
    explicit = {s.field for s in marks.sets}
    if errors:
        return Revised(
            copy.deepcopy(previous),
            {"held": {"all": True, "newConditions": _held_new(marks)}} if marks.sets else {},
            "held",
            None,
            errors,
            [],
            explicit,
        )

    context = "F" if change_not_applied else ("C" if notice_code else "N")
    refs = [r for r in marks.releases if r.field is None]
    explicit_releases = [r for r in marks.releases if r.field is not None]

    # ---- F: 문맥 단락 규칙(상한·미지원 판정보다 먼저, 5.1절 "previousChangeNotApplied 요청의 해제·변경 판정")
    # 직전 응답이 특정 조건을 가리킨 안내가 아니라서, 짧은 동의와 대상을 가리키기만 한 해제는 무엇을 바꿀지 정할
    # 수 없다. 같은 문장에 새 조건이 있어도 이번 변경 전체를 보류한다. 대상을 이름으로 말한 해제는 조건의 종류와
    # 관계없이(묶음 이름 포함) 아래에서 적용하고, 값을 바꾸는 표시도 다른 문맥과 똑같이 적용한다.
    # 새로 시작(new·restart)은 이전 조건을 버리는 말이라 이 규칙의 대상이 아니다(이름을 적은 해제는 아래에서 무시된다)
    if context == "F" and marks.detail_intent not in ("new", "restart"):
        agree = marks.detail_intent == "agree_unclear" and not marks.releases
        # 지금 조건에 없는 대상을 풀겠다는 말은 대상을 특정할 수 없는 것이라 보류한다.
        # 같은 말도 C·N에서는 무효 연산으로 무시한다
        absent = [r for r in explicit_releases if not _target_present(previous, r)]
        # 이번 표시가 한 범위의 두 경계를 함께 정했는데 뒤집혔다. 한쪽이 이전 값과 같아도(다시 적은 경계) 뜻이 서지
        # 않는 것은 같다. 값이 바뀌었는지가 아니라 표시가 양쪽을 정했는지로 본다(같은 필드는 마지막 표시)
        said = {s.field: s.value for s in marks.sets if _valid_set(s)[0] is not None}
        upside_down = [
            stem
            for stem in ("runtime", "release_year", "seasons", "episodes")
            if f"{stem}_min" in said and f"{stem}_max" in said and said[f"{stem}_min"] > said[f"{stem}_max"]
        ]
        if agree or refs or absent or upside_down:
            held = {"all": True}
            new = _held_new(marks)
            if new:
                held["newConditions"] = new
            return Revised(
                copy.deepcopy(previous), {"held": held}, "held", "CONDITION_TARGET_UNSPECIFIED", [], [], explicit
            )

    origin = copy.deepcopy(start)  # 이번 문장이 손대기 전의 값(명시 판정의 기준)
    noted: list[str] = []
    valid_sets: list[Set] = []
    for item in marks.sets:
        valid, why = _valid_set(item)
        if valid is None:
            noted.append(why)  # 무효 변경: 이전 값을 유지하고 변경 표시에도 남기지 않는다
        elif valid.field in EXCLUSION_FIELDS and valid.op == "replace":
            valid_sets.append(Set(valid.field, "add", valid.value))  # 제외 칸의 replace는 더하기다(L-262)
        else:
            valid_sets.append(valid)

    def run(sets: list[Set], lift: list[tuple[str, list]]):
        """해제 다음에 set을 차례로 적용한다. `lift`는 코드가 더하는 해제다(대상이 없으면 조용히 넘어간다)."""
        cond = copy.deepcopy(start)
        released: dict = {}
        freed: set[str] = set()
        ignored: list[str] = list(noted)

        # ---- release 먼저
        release_fields: list[tuple[str, object]] = []
        for r in marks.releases:
            if r.field is None:
                if marks.detail_intent == "agree_unclear":
                    # 동의라고 표시한 문장의 대상 없는 해제는 적용하지 않는다. 실제 모델이 안내 뒤의 짧은 동의에
                    # 이 표시를 붙여 안내받은 조건이 조용히 풀렸다. 안내된 조건을 가리켜 풀어 달라는 말에는
                    # 모델이 release·change를 적는다. 동의와 해제를 함께 적은 표시는 서로 어긋난 것이라 조건을
                    # 지키는 쪽을 따른다: 해제가 없는 동의와 같은 길이다(안내가 있으면 안내를 이어가고, 없으면 되묻는다)
                    ignored.append("AGREE_REF_IGNORED")
                elif context == "C" and notice_code in NOTICE_TARGETS:
                    release_fields += [(f, None) for f in NOTICE_TARGETS[notice_code]]
                else:
                    ignored.append("REF_WITHOUT_CONTEXT")
                continue
            release_fields += [(f, r.value) for f in _expand(r.field)]
        for name, value, quiet in [*((n, v, False) for n, v in release_fields), *((n, v, True) for n, v in lift)]:
            if not _present(cond, name):
                if not quiet:
                    ignored.append(f"RELEASE_ABSENT:{name}")  # 이전에 없는 대상은 무효 연산
                continue
            current = cond[name]
            if value is None:
                removed = current
                cond.pop(name)
            elif name in LIST_FIELDS or name in RELEASE_ONLY_FIELDS:
                wanted = [v for v in (value if isinstance(value, list) else [value]) if v in current]
                if not wanted:
                    if not quiet:
                        ignored.append(f"RELEASE_ABSENT:{name}")
                    continue
                removed = wanted
                rest = [v for v in current if v not in wanted]  # 남은 원소의 원래 순서를 지킨다
                if rest:
                    cond[name] = rest
                else:
                    cond.pop(name)
            else:
                if current != value:
                    ignored.append(f"RELEASE_ABSENT:{name}")
                    continue
                removed = current
                cond.pop(name)
            freed.add(name)
            prev_removed = released.get(name)
            released[name] = (
                removed if prev_removed is None else (prev_removed + removed if isinstance(removed, list) else removed)
            )

        # ---- set
        s1 = copy.deepcopy(cond)
        added: dict = {}
        changed: dict = {}
        for s in sets:
            name, op, value = s.field, s.op, s.value
            if name in LIST_FIELDS:
                before = s1.get(name)
                if op == "add":
                    base = list(cond.get(name, []))
                    new_items = [v for v in value if v not in base]
                    cond[name] = base + new_items
                    if new_items:
                        added[name] = added.get(name, []) + new_items
                else:
                    if before and value != before:
                        changed[name] = list(value)
                    elif not before:
                        added[name] = list(value)
                    cond[name] = list(value)
            else:
                before = s1.get(name)
                if _present(s1, name) and before == value:
                    cond[name] = value
                    continue  # 같은 값 재명시: 변화 없음
                if _present(s1, name):
                    changed[name] = value
                else:
                    added[name] = value
                cond[name] = value
        return cond, s1, released, freed, added, changed, ignored

    # 이전에 포함이던 장르를 이번 문장이 제외에 더한 표시는 "그 장르를 풀어 달라"로 적용한다: 포함에서 풀기만 하고
    # 제외는 만들지 않는다. "있던 값을 빼라는 말"의 표시를 실제 모델이 해제가 아니라 제외 추가로 적기 때문이다.
    # 이전에 그 장르가 포함이었는지는 말뜻이 아니라 상태라서 여기서 정한다. 풀 이름은 해제와 set을 차례로 모두
    # 적용한 **마지막 값**으로 정한다(앞선 표시를 덮은 표시, 풀고 다시 적은 목록이 순서대로 반영된 뒤다).
    # 풀 이름이 있으면 **모델이 그 이름의 해제를 적은 것과 같은 표시로 바꿔 한 번 더 적용한다**: 이전에 그 이름이
    # 있던 포함 필드의 해제를 더하고, 그 필드의 set에 다시 적힌 그 이름은 옮겨 적은 것이라 지운다. 다른 포함 필드에
    # 새로 적은 같은 이름은 이번 문장의 포함이라 남는다. 해제 기록·출처·검색 문장 정리가 해제 표시와 같은 길을 탄다.
    # 화면에서만 고른 장르와 새로 시작(이전 포함 장르가 버려진다)에는 적용하지 않는다: 거기서는 제외가 남고 화면의
    # 같은 장르가 밀려난다(`excluded`). 손대기 전부터 제외였던 이름을 다시 적은 것은 이번 문장의 제외가 아니다.
    # 제외 표시에서는 풀 이름만 지운다: 다른 이름이 남으면 그 표시의 결과 그대로다
    sets = valid_sets
    cond, s1, released, freed, added, changed, ignored = run(sets, [])
    held_in = ("genres_any", "genres_all")
    said_out = [v for v in cond.get("genres_none", []) if v not in origin.get("genres_none", [])]
    lifted = [v for v in said_out if any(v in origin.get(name, []) for name in held_in)]
    if context == "F":
        # 변경 미적용 뒤 요청에서는 이전 조건을 명시한 해제나 값 변경으로만 바꾼다(5.1절). 결과에서 빼 달라는 표시는
        # 제외를 더할 뿐 이전의 포함 조건을 풀지 않는다. 같은 장르가 포함과 제외에 함께 남으면 검색이 그 둘을 모두
        # 지킨다("모두 포함"이었으면 결과가 없다). 포함 조건을 풀려면 사용자가 풀어 달라고 말해야 한다
        lifted = []
    pushed: set[str] = set()  # 이번 문장의 다른 조건에 밀려 값이 줄기만 한 필드(이번 문장이 정한 값이 아니다)
    rewritten: set[str] = set()  # 그 가운데 표시가 목록을 다시 적어 풀 이름을 지운 필드(보류 결과의 기록용)
    if lifted:
        # 화면에서 고른 장르에 같은 이름이 있으면 함께 푼다(두면 풀어 달라는 장르가 화면 선택으로 검색에 남는다)
        lift = [(name, [v for v in origin.get(name, []) if v in lifted]) for name in (*held_in, *RELEASE_ONLY_FIELDS)]
        lift = [(name, mine) for name, mine in lift if mine]
        gone = dict(lift)
        first = cond
        sets = []
        for s in valid_sets:
            if s.field == "genres_none":
                own = [v for v in s.value if v not in lifted]
            elif s.field in gone:
                own = [v for v in s.value if v not in gone[s.field]]
            else:
                sets.append(s)
                continue
            if own:
                sets.append(Set(s.field, s.op, own))
            elif s.op == "replace":
                # 풀 이름만 적은 표시는 없던 것이다. 통째로 바꾸는 표시였으면 같은 필드의 앞선 표시도 함께 덮인
                # 것이라 되살리지 않는다(이전 값에서 풀 이름만 빠진다)
                sets = [kept for kept in sets if kept.field != s.field]
        cond, s1, released, freed, added, changed, ignored = run(sets, lift)
    replaced = {s.field for s in sets if s.op == "replace"}
    if lifted:
        # 포함: 마지막 값이 "풀고 남은 이전 값" 그대로면, 같은 응답이 그 목록을 다시 적었어도 옮겨 적은 것이라 이번
        # 문장이 정한 포함이 아니다. 풀린 이름만 기록에 남기고 값 전체를 바꾼 표시로도 세지 않는다(가산점이 꺼지지
        # 않고 이름 없는 이전 번호가 남는다). 그보다 좁히거나 다른 목록으로 바꾼 것은 실제 교체라 표시의 결과 그대로다
        for name, mine in lift:
            remain = [v for v in origin[name] if v not in mine]
            if set(cond.get(name, [])) != set(remain):
                continue
            if remain:
                cond[name] = remain
            added.pop(name, None)
            changed.pop(name, None)
            replaced.discard(name)
            pushed.add(name)
            if not any(v in first.get(name, []) for v in mine):
                rewritten.add(name)  # 표시가 목록을 다시 적으며 풀 이름을 지웠다
    # 정산: 표시를 차례로 적용하며 쌓은 기록에서, 마지막 값이 손대기 전과 같은 필드를 지운다. 바꿨다가 되돌린 값,
    # 순서만 바꾼 목록, 풀었다가 같은 값으로 다시 넣은 조건은 바뀐 것이 아니다. 중간 기록이 남으면 뒤의 판정
    # (범위 검사·`same_again` 보류·출처)이 손대지 않은 조건을 이번 문장이 바꾼 것으로 본다. 값도 원래 순서로 되돌린다
    for name in {*added, *changed, *released}:
        if _differs(cond.get(name), origin.get(name)):
            continue
        added.pop(name, None)
        changed.pop(name, None)
        released.pop(name, None)
        if name in origin:
            cond[name] = copy.deepcopy(origin[name])
    # 범위 조합 검사: 이번 문장이 정한 경계 때문에 최소 > 최대가 됐을 때.
    # - 한쪽만 이번 문장이 정했으면 그 값이 이긴다(현재 문장 > 이전 조건). 부딪치는 반대쪽 이전 경계를 푼다.
    # - 양쪽을 이번 문장이 함께 정했는데 뒤집혔으면 뜻을 알 수 없으므로 둘 다 무효로 하고 이전 값을 유지한다.
    # 적용 뒤 `clean`이 뒤집힌 범위를 통째로 버리면 기존 조건까지 사라지고 변경 표시만 남기 때문에 여기서 정리한다
    for stem in ("runtime", "release_year", "seasons", "episodes"):
        pair = (f"{stem}_min", f"{stem}_max")
        low, high = cond.get(pair[0]), cond.get(pair[1])
        if low is None or high is None or low <= high:
            continue
        touched = [f for f in pair if f in added or f in changed]
        if not touched:
            continue  # 이전 조건이 이미 뒤집혀 있었던 경우는 이번 변경의 책임이 아니다
        if len(touched) == 1:
            other = pair[1] if touched[0] == pair[0] else pair[0]
            released[other] = cond.pop(other)
            pushed.add(other)
            ignored.append(f"RANGE_OTHER_BOUND_RELEASED:{stem}")
            continue
        for f in touched:
            if f in s1:
                cond[f] = s1[f]
            else:
                cond.pop(f, None)
            added.pop(f, None)
            changed.pop(f, None)
            replaced.discard(f)
        ignored.append(f"INVALID_RANGE:{stem}")
    if context == "F" and any(note.startswith("INVALID_RANGE") for note in ignored):
        # 변경 미적용 뒤 요청(F)에서 이번 문장이 정한 두 경계가 서로 뒤집혔다. 뜻이 서지 않는 값만 버리고 같은 문장의
        # 다른 변경을 적용하면 요청의 일부만 적용된다. 이번 변경 전체를 보류한다(5.1절 "확실하지 않으면 풀지 않는다")
        held = {"all": True}
        new = _held_new(marks)
        if new:
            held["newConditions"] = new
        return Revised(
            copy.deepcopy(previous), {"held": held}, "held", "CONDITION_TARGET_UNSPECIFIED", [], ignored, explicit
        )
    # 스칼라 슬롯을 풀고 같은 값으로 다시 지정하면(예: 지난 회차는 빼고 이번엔 9화로) 변화 없음
    for name in list(released):
        if name in SCALAR_FIELDS and name in added and released[name] == added[name]:
            released.pop(name)
            added.pop(name)

    # 이번 문장이 정한 조건: set으로 표시했고 **마지막 값**이 손대기 전과 다른 필드. 같은 값을 다시 적은 표시는
    # 값을 바꾸지 않으므로 세지 않는다(모델이 이전 조건을 옮겨 적은 것과 사용자가 다시 말한 것을 표시만으로는 가를
    # 수 없다. 운영 경로의 `explicit_flags`와 같은 기준). 한 응답 안에서 바꿨다가 되돌린 값도 바뀐 것이 아니다
    explicit = {s.field for s in sets if _differs(cond.get(s.field), origin.get(s.field))} - pushed
    changes: dict = {}
    if released:
        changes["released"] = {_slot(k): v for k, v in released.items()}
    if added:
        changes["added"] = {_slot(k): v for k, v in added.items()}
    if changed:
        changes["changed"] = {_slot(k): v for k, v in changed.items()}
    errors = []
    if marks.detail_intent == "same_again" and (changes.get("added") or changes.get("changed") or lifted):
        errors.append("DETAIL_STRUCTURE")  # 같은 조건이라면서 조건을 바꾼 표시(제외로 적힌 이전 포함 장르 포함)
    if errors:
        return Revised(
            copy.deepcopy(previous),
            {"held": {"all": True, "newConditions": _held_new(marks)}},
            "held",
            None,
            errors,
            ignored,
            explicit | ({"genres_none", *rewritten} if lifted else set()),  # 보류한 결과에는 표시에 적힌 필드 그대로
        )
    if marks.detail_intent in ("new", "restart"):
        # 이전 문장의 조건을 쓰지 않는 새 조건이므로 "바뀐 것"이 없다(채점의 변경 표시는 비어 있다).
        # 새로 시작해도 이어지는 화면 장르를 푼 것만 남긴다
        carried = {_slot(name) for name in RELEASE_ONLY_FIELDS}
        kept = {key: value for key, value in changes.get("released", {}).items() if key in carried}
        changes = {"released": kept} if kept else {}
    no_change = not changes
    outcome = "no_change" if no_change else "applied"
    excluded = set(cond.get("genres_none", [])) - set(origin.get("genres_none", []))
    return Revised(cond, changes, outcome, None, [], ignored, explicit, replaced, freed=freed, excluded=excluded)


def _differs(after: object, before: object) -> bool:
    """두 조건 값이 다른가. 목록은 원소로 견주고(순서 무시), 빈 목록과 없음은 같다."""

    def norm(value: object) -> object:
        if isinstance(value, list):
            return sorted(value, key=repr) or None
        return value

    return norm(after) != norm(before)


def flatten_previous(filters_snake: dict, effective_runtime: dict | None = None) -> dict:
    """프롬프트의 `<이전 조건>` 형식(snake_case, 장르는 이름)을 평탄 조건으로. 빈 값은 뺀다."""
    out: dict = {}
    for name in LIST_FIELDS:
        value = filters_snake.get(name)
        if isinstance(value, list) and value:
            out[name] = list(value)
    for name in SCALAR_FIELDS:
        value = filters_snake.get(name)
        if value is None or value == "" or value is False:  # 0은 값이다(0분 경계). False와 섞어 버리지 않는다
            continue
        out[name] = value
    for name, key in zip(RUNTIME_FIELDS, ("minRuntimeMinutes", "maxRuntimeMinutes"), strict=True):
        if name not in out and effective_runtime and effective_runtime.get(key) is not None:
            out[name] = effective_runtime[key]
    return out


def is_common_genre(name: str) -> bool:
    return name in genres.COMMON_GENRES
