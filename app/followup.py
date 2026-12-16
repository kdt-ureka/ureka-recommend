"""후속 요청의 변경 표시 경로: 모델은 이번 문장이 바꾼 것만 표시하고, 코드가 이전 조건에 적용한다(이슈 #53).

스위치 `FOLLOWUP_MARKS_ENABLED`(기본 꺼짐)가 켜져 있을 때만 쓴다. 계약(공통 스키마 5.1절)과 응답 모양은
그대로다. 어느 요청이 이 경로를 타는지는 모델이 아니라 스위치와 요청의 칸으로 정한다(`applies`).

| 요청 | 경로 |
|---|---|
| 첫 요청, 이전 해석이 추천이 아닌 요청, 화면 장르 요청 | `interpret.py`의 지금 해석 그대로 |
| 후속·일반, 후속·직전 미지원 안내, 후속·직전 변경 미적용(`previousChangeNotApplied`) | **여기** |

직전 변경이 적용되지 않은 요청은 규칙 뒤에 그 상황을 알리는 문단(`NOT_APPLIED_NOTE`)을 덧붙여 보낸다. 다른 두
요청에 가는 지시문은 그 문단이 없는 그대로다. 이 요청에서 짧은 동의나 대상을 가리키기만 한 해제처럼 무엇을
바꿀지 정할 수 없으면, 이번 변경 전체를 보류하고 대상 불명 안내로 끝낸다(5.1절).

이 모듈은 사용자 문장을 해석하지 않는다. 모델이 낸 표시(`set`·`release`·`detail_intent`)와 요청의 칸만 본다.
문장은 한 군데에서만 쓴다: 모델이 해제마다 적은 근거 구절(`quote`)이 문장에 글자 그대로 있는지 대조한다
(`quoted`). 없으면 그 해제만 버리고 이전 값을 지킨다. 말에 없는 조건을 모델이 스스로 푸는 일을 막는다.
표시가 서로 어긋나면 이번 변경 전체를 보류하고 이전 조건을 지킨다(`revise.apply`).
"""

import asyncio
import copy
import functools
import itertools
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI

from app import condition_notice, conditions, exclusions, genres, llm_metrics, prompt_examples, revise
from app import interpret as base
from app.config import Settings
from app.errors import SearchError
from app.genai import generate_json
from app.mapping import load_rules
from app.schemas import Interpretation, RagRequest

PROMPT_VERSION = "interp-change-v1"
# 모델이 해제 대상으로 고를 수 있는 묶음 이름. 시간(`runtime`)은 뺀다: 실제 모델이 최대 시간만 풀어 달라는 말에 시간
# 전체를 풀어 최소 시간이 함께 빠졌다. 최소·최대를 따로 고르게 하면 말한 경계만 풀린다(둘 다 풀려면 둘 다 적는다).
# 코드 안에서는 묶음을 그대로 쓴다(직전 TV 시간 안내의 대상 없는 해제는 두 경계를 푼다)
WIRE_GROUPS = tuple(name for name in revise.GROUPS if name != "runtime")
# 프롬프트 파일에는 규칙만 있다. 예시는 원본(yaml)에서 요청 상황에 맞는 것만 골라 규칙 뒤에 붙인다
PROMPT = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
RULES = PROMPT.replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
EXAMPLES = prompt_examples.load(PROMPT_VERSION)
# 직전 변경이 적용되지 않은 요청의 지시문은 위 규칙·예시 끝에 문단 하나를 덧붙인 것이다. 지시문이 다르므로 버전
# 이름도 따로 둔다(프롬프트 대장). 파일에는 덧붙이는 문단만 있다. NOT_APPLIED는 그 요청의 <직전 안내> 값이다
NOT_APPLIED_VERSION = "interp-change-v1.0.1"
NOT_APPLIED_NOTE = (Path(__file__).parent / "prompts" / f"{NOT_APPLIED_VERSION}.txt").read_text(encoding="utf-8")
NOT_APPLIED = "CHANGE_NOT_APPLIED"
# 제외 칸(countries_none · lang_none)이 있는 규칙. EXCLUSION_FILTERS_ENABLED가 켜졌을 때만 쓴다(이슈 #90).
# v1.2는 v1.1에 제외 대상을 바꾸는 말("중국 말고 일본 걸 빼 줘")의 표시를 더했다(L-263).
# 예시(`interp-change-v1.examples.yaml`)와 덧붙이는 문단(`interp-change-v1.0.1.txt`)은 v1의 것을 그대로 쓴다
EXCLUSION_PROMPT_VERSION = "interp-change-v1.2"
EXCLUSION_RULES = (
    (Path(__file__).parent / "prompts" / f"{EXCLUSION_PROMPT_VERSION}.txt")
    .read_text(encoding="utf-8")
    .replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
)
EXCLUSION_NOT_APPLIED_VERSION = "interp-change-v1.2.1"  # v1.2의 규칙·예시 + v1.0.1의 문단
# 줄거리 찾기(공통 스키마 5.2절)를 켠 환경의 규칙. v1.2에 응답 칸 `find_by`(제목으로 찾는지 줄거리로 찾는지)의 설명
# 한 줄만 더했다(L-296). 배경 규칙은 두지 않는다: 이 프롬프트에 넣으면 나라·언어·제목 조건의 표시가 흔들렸다
# (12/13 회귀). PLOT_SEARCH_ENABLED가 켜졌을 때만 쓴다(예시·문단은 같다)
PLOT_PROMPT_VERSION = "interp-change-v1.5"
PLOT_RULES = (
    (Path(__file__).parent / "prompts" / f"{PLOT_PROMPT_VERSION}.txt")
    .read_text(encoding="utf-8")
    .replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
)
PLOT_NOT_APPLIED_VERSION = "interp-change-v1.5.1"  # v1.5의 규칙·예시 + v1.0.1의 문단
# 직전이 줄거리 찾기 결과인 요청에만 쓰는 규칙. v1.3에 응답 칸 `after_find`(찾기 뒤의 말이 찾기를 이어 가는지 추천을
# 받으려는지)의 설명 한 줄만 더했다(L-307). 직전이 찾기가 아닌 후속 요청에는 쓰지 않는다: 모든 후속 요청에 칸과
# 설명을 더했더니 찾기와 관계없는 문항의 표시가 바뀌었다(12/14 회귀 740행에서 6문항). 그 요청들은 v1.3 그대로다
AFTER_FIND_PROMPT_VERSION = "interp-change-v1.6"
AFTER_FIND_RULES = (
    (Path(__file__).parent / "prompts" / f"{AFTER_FIND_PROMPT_VERSION}.txt")
    .read_text(encoding="utf-8")
    .replace("{GENRES}", ", ".join(genres.COMMON_GENRES))
)
AFTER_FIND_NOT_APPLIED_VERSION = "interp-change-v1.6.1"  # v1.6의 규칙·예시 + v1.0.1의 문단
# 직전이 줄거리 찾기 결과인 요청에만 모델 입력에 더하는 줄. 이전 해석을 수정 해석으로 보여 주므로
# (`plot_search.as_refine`) 이 줄이 없으면 모델은 직전이 찾기였다는 것을 모른다
AFTER_FIND_NOTE = "<이전 요청>줄거리로 작품 찾기</이전 요청>"
# 이전 조건에 인물·기준 작품이 있는 일반 후속 요청에서, 이번 말이 그것을 이어 가는지를 해석과 따로 묻는 짧은 호출
# (이슈 #125, L-355). 해석 지시문 안의 칸으로 물었을 때는(`interp-change-v1.9`, 비채택) 모델이 문장의 글자가 아니라
# 자기가 읽은 세부 의도를 따라 답했다. 같은 모델에 이 질문만 물으면 맞힌다(12/16 진단 711회)
SUBJECT_CHECK_VERSION = "subject-v1"
SUBJECT_CHECK_SYSTEM = (
    (Path(__file__).parent / "prompts" / f"{SUBJECT_CHECK_VERSION}.txt").read_text(encoding="utf-8").rstrip("\n")
)
SUBJECT_CHECK_SCHEMA = {
    "type": "OBJECT",
    "properties": {"answer": dict(base.PREVIOUS_SUBJECT_SCHEMA)},
    "required": ["answer"],
}
# 해석 호출이 끝난 뒤 이 호출을 더 기다리는 시간. 넘으면 답이 없는 것으로 본다(이전 인물·작품을 유지)
SUBJECT_CHECK_GRACE_SECONDS = 1.0
# 거둔 호출이 취소를 받고 끝나기를 기다리는 시간. 통신 취소는 바로 끝나므로 평소에는 닿지 않는다
SUBJECT_CHECK_CLEANUP_SECONDS = 1.0
# 모델이 "이어 가지 않는다"고 답했을 때 코드가 푸는 조건. 함께 말했던 다른 조건(시간·나라·제외 제목 등)은 그대로 둔다
SUBJECT_FIELDS = ("people", "reference_titles")
# 그 답을 적용하는 세부 의도: 조건을 바꾸거나 풀거나 다시 추천해 달라는 말. 이전과 같은 종류·장르만 다시 말한
# 완결된 요청("영화 추천해줘")은 해석이 '같은 조건 다시'로 읽으므로 그것도 넣는다(L-353). 새 요청·새로 시작은 이전
# 조건을 이미 버리고, 동의·되묻기·서비스 밖·작품 찾기는 추천을 다시 구하는 말이 아니다
SUBJECT_DETAILS = ("change", "release", "same_again")
# 찾기를 떠나 일반 추천으로 돌아갈 수 있는 세부 의도(조건을 바꾸거나 그대로 다시 달라는 말). 새 요청·새로 시작은
# 원래 돌아가고, 되묻기·서비스 밖·작품 찾기는 이 판정의 대상이 아니다
LEAVES_FIND = ("change", "release", "same_again")


def asks_subject(
    request: RagRequest, with_exclusions: bool = False, plot: bool = False, after_find: bool = False
) -> bool:
    """이 요청에 이전 인물·기준 작품을 이어 가는지 묻는 호출을 보내는가(이슈 #125). 요청의 칸만 보고 문장은 보지 않는다.

    이전 조건에 인물이나 기준 작품이 있는 일반 후속 요청만이다. 직전이 줄거리 찾기 결과인 요청, 미지원 조건 안내
    직후와 직전 변경이 적용되지 않은 요청에는 보내지 않는다(뒤의 둘은 5.1절이 말하지 않은 조건을 유지하라고 정한다).
    """
    previous = request.previousInterpretation
    if not (with_exclusions and plot) or after_find or previous is None:
        return False
    if request.previousChangeNotApplied or request.previousConditionNoticeCode:
        return False
    return bool(previous.filters.people or previous.filters.referenceTitles)


def subject_input(request: RagRequest) -> str:
    """이어 가는지 묻는 호출의 입력: 이전 조건의 인물·기준 작품과 이번 말뿐이다."""
    previous = request.previousInterpretation
    assert previous is not None
    people = ", ".join(previous.filters.people or []) or "없음"
    titles = ", ".join(previous.filters.referenceTitles or []) or "없음"
    subject = f"<이전 대상>인물: {people} | 기준 작품: {titles}</이전 대상>"
    return f"{subject}\n<이번 말>{request.query}</이번 말>"


async def subject_check(
    app: FastAPI, settings: Settings, request: RagRequest, deadline: datetime
) -> tuple[str | None, dict | None]:
    """이번 말이 이전 인물·기준 작품을 이어 가는지 모델에 묻는다. (답, 실행 기록)을 돌려준다.

    한 번만 보낸다(재시도 없음). 실패하거나 허용 밖 값이면 답은 None이고, 부른 쪽은 지금처럼 유지한다. 이 호출에서
    무슨 오류가 나도(모델 오류가 아닌 예외 포함) 추천을 실패시키지 않는다. 취소(`CancelledError`)는 잡지 않는다.
    지표에서는 해석과 다른 단계(`subject_check`)로 세고, 답을 기다리지 않고 거둔 호출은 실패가 아닌 `discarded`로 센다.
    """
    try:
        once = settings.model_copy(update={"max_attempts": 1})
        raw, metrics = await generate_json(
            app,
            once,
            SUBJECT_CHECK_SYSTEM,
            subject_input(request),
            SUBJECT_CHECK_SCHEMA,
            deadline,
            label=(llm_metrics.SUBJECT_CHECK, SUBJECT_CHECK_VERSION),
            trace_output=True,
            unanswered_outcome=llm_metrics.DISCARDED,
        )
    except SearchError as exc:
        return None, exc.metrics
    except Exception:  # noqa: BLE001 보조 호출의 어떤 오류도 추천을 실패시키지 않는다(답 없음으로 본다)
        return None, None
    return base.previous_subject(raw), metrics


def uses_subject_answer(raw: object) -> bool:
    """해석 결과가 이어 가는지 묻는 호출의 답을 쓸 수 있는 꼴인가. 아니면 그 답을 기다리지 않는다.

    답을 적용하는 세부 의도는 `SUBJECT_DETAILS`뿐이다(`without_subject`). 해석이 그 밖의 알려진 세부 의도로 답했으면
    뒤에서 이름이 `SUBJECT_DETAILS` 안으로 바뀌는 길이 없다(`settle`·`ignore_absent_exclusions`는 그 셋 사이에서만
    바꾼다). 값이 없거나 모르는 값이면 기다린다(적용 여부는 `without_subject`가 정한다).
    """
    detail = raw.get("detail_intent") if isinstance(raw, dict) else None
    return not (isinstance(detail, str) and detail in revise.OUTER and detail not in SUBJECT_DETAILS)


async def subject_answer(task: asyncio.Task | None, deadline: datetime | None = None) -> tuple[str | None, dict | None]:
    """해석 호출이 끝난 뒤 이어 가는지 묻는 호출의 답을 받는다. 정한 시간 안에 오지 않으면 답 없음으로 본다.

    늦은 호출은 여기서 거두지 않는다. 부른 쪽이 `finally`에서 `discard`로 거둔다(요청이 취소돼도 같은 길로 정리된다).
    이 호출이 낸 예외는 답 없음으로 본다. 기다리는 동안 요청이 취소되면 그 취소는 그대로 올라간다.
    기다리는 시간은 요청 마감(`deadline`)을 넘지 않는다.
    """
    if task is None:
        return None, None
    grace = SUBJECT_CHECK_GRACE_SECONDS
    if deadline is not None:
        grace = max(0.0, min(grace, (deadline - datetime.now(UTC)).total_seconds()))
    done, _ = await asyncio.wait({task}, timeout=grace)
    if not done or task.cancelled():
        return None, None
    try:
        return task.result()
    except Exception:  # noqa: BLE001
        return None, None


def _retrieve(task: asyncio.Task) -> None:
    """끝난 작업의 예외를 읽어 둔다(읽지 않으면 '회수되지 않은 예외' 경고가 남는다). 취소된 작업에는 예외가 없다."""
    if not task.cancelled():
        task.exception()


async def discard(task: asyncio.Task | None) -> None:
    """이어 가는지 묻는 호출을 정리한다. 끝나지 않았으면 거두고 끝나기를 기다리며, 예외는 회수한다.

    - `asyncio.wait`로 기다린다. `await task`와 달리 거둔 작업의 취소·예외가 올라오지 않으므로, 여기서 올라오는
      `CancelledError`는 이 요청 자체의 취소(클라이언트 끊김, 요청 마감 `asyncio.timeout`)뿐이다. 삼키지 않는다.
    - 해석과 이 호출이 함께 실패하면 결과를 읽는 곳이 없다. 끝난 작업의 예외를 여기서 읽어 둔다.
    - 거둔 작업이 취소를 받고도 정한 시간 안에 끝나지 않으면 더 기다리지 않는다(응답을 붙잡지 않는다). 예외는 그
      작업이 끝날 때 회수된다.
    """
    if task is None:
        return
    task.add_done_callback(_retrieve)  # 기다리는 중에 요청이 취소돼 아래를 건너뛰어도 예외는 회수된다
    if not task.done():
        task.cancel()
        await asyncio.wait({task}, timeout=SUBJECT_CHECK_CLEANUP_SECONDS)
    if task.done():
        _retrieve(task)


def with_check_tokens(metrics: dict, extra: dict | None) -> dict:
    """해석 단계의 실행 기록에 이어 가는지 묻는 호출의 토큰을 더한다(비용 추정용). 시도 횟수·지연은 해석 호출 것이다."""
    if not extra:
        return metrics
    merged = dict(metrics)
    for key in ("inputTokens", "outputTokens"):
        if merged.get(key) is not None and extra.get(key) is not None:
            merged[key] += extra[key]
    return merged


def response_schema(with_exclusions: bool = False, plot: bool = False, after_find: bool = False) -> dict:
    """모델 응답 형식. 줄거리 찾기 스위치는 제외 칸 형식을 쓰는 요청에서만 `find_by` 칸을 더한다.

    `after_find`(직전이 찾기 결과인 요청)에는 `after_find` 칸이 하나 더 있다. 다른 후속 요청의 형식은 그대로다.
    """
    if with_exclusions and plot and after_find:
        return AFTER_FIND_RESPONSE_SCHEMA
    if with_exclusions:
        return PLOT_RESPONSE_SCHEMA if plot else EXCLUSION_RESPONSE_SCHEMA
    return RESPONSE_SCHEMA


def prompt_version(
    request: RagRequest, with_exclusions: bool = False, plot: bool = False, after_find: bool = False
) -> str:
    """이 요청의 해석에 쓰는 지시문의 버전 이름(응답의 promptVersions.interpret와 호출 기록에 남는다)."""
    if with_exclusions and plot and after_find:
        return AFTER_FIND_NOT_APPLIED_VERSION if request.previousChangeNotApplied else AFTER_FIND_PROMPT_VERSION
    if with_exclusions and plot:
        return PLOT_NOT_APPLIED_VERSION if request.previousChangeNotApplied else PLOT_PROMPT_VERSION
    if with_exclusions:
        return EXCLUSION_NOT_APPLIED_VERSION if request.previousChangeNotApplied else EXCLUSION_PROMPT_VERSION
    return NOT_APPLIED_VERSION if request.previousChangeNotApplied else PROMPT_VERSION


# 값은 항상 문자열 배열이다(단일 값은 원소 하나). Gemini 응답 스키마가 공용체 값을 받지 못해서다.
# 정수·불리언은 revise.parse_wire가 필드 종류에 따라 바꾼다.
_STRINGS = {"type": "ARRAY", "items": {"type": "STRING"}}
# 스위치가 꺼진 응답 형식의 필드 이름(제외 칸 두 이름은 `EXCLUSION_RESPONSE_SCHEMA`에서만 더한다)
_FIELDS = [name for name in revise.ALL_FIELDS if name not in revise.EXCLUSION_FIELDS]
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "intent": {"type": "STRING", "enum": list(base.INTENTS)},
        "detail_intent": {"type": "STRING", "enum": list(revise.DETAIL_INTENTS)},
        "set": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "field": {"type": "STRING", "enum": list(_FIELDS)},
                    "op": {"type": "STRING", "enum": list(revise.OPS)},
                    "value": _STRINGS,
                },
                "required": ["field", "op", "value"],
            },
        },
        "release": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "field": {
                        "type": "STRING",
                        "enum": [*_FIELDS, *revise.RELEASE_ONLY_FIELDS, *WIRE_GROUPS, revise.WIRE_REF],
                    },
                    "value": _STRINGS,
                    "quote": {"type": "STRING"},
                },
                "required": ["field", "value", "quote"],
            },
        },
        "semantic_query": {"type": "STRING"},
        "clarify_question": {"type": "STRING"},
    },
}
RESPONSE_SCHEMA["required"] = list(RESPONSE_SCHEMA["properties"])
# 제외 칸이 있는 응답 형식: set과 release의 필드 이름에 두 칸을 더한다(값은 다른 목록 필드와 같은 문자열 배열)
EXCLUSION_RESPONSE_SCHEMA = copy.deepcopy(RESPONSE_SCHEMA)
for _part in ("set", "release"):
    _field = EXCLUSION_RESPONSE_SCHEMA["properties"][_part]["items"]["properties"]["field"]
    _field["enum"] = [*_field["enum"], *exclusions.WIRE]
# 줄거리 찾기를 켠 응답 형식: 제외 칸 형식에 `find_by` 한 칸을 더한다(첫 요청 형식과 같은 칸)
PLOT_RESPONSE_SCHEMA = copy.deepcopy(EXCLUSION_RESPONSE_SCHEMA)
PLOT_RESPONSE_SCHEMA["properties"]["find_by"] = dict(base.FIND_BY_SCHEMA)
if "required" in PLOT_RESPONSE_SCHEMA:
    PLOT_RESPONSE_SCHEMA["required"] = [*PLOT_RESPONSE_SCHEMA["required"], "find_by"]
# 직전이 찾기 결과인 요청의 응답 형식: 위 형식에 `after_find` 한 칸을 더한다(L-307)
AFTER_FIND_RESPONSE_SCHEMA = copy.deepcopy(PLOT_RESPONSE_SCHEMA)
AFTER_FIND_RESPONSE_SCHEMA["properties"]["after_find"] = dict(base.AFTER_FIND_SCHEMA)
if "required" in AFTER_FIND_RESPONSE_SCHEMA:
    AFTER_FIND_RESPONSE_SCHEMA["required"] = [*AFTER_FIND_RESPONSE_SCHEMA["required"], "after_find"]

RUNTIME_PAIRS = (("runtimeMin", "minRuntimeMinutes"), ("runtimeMax", "maxRuntimeMinutes"))
# 응답 필터 이름(camelCase) → 표시 필드 이름(snake_case)
CAMEL_TO_SNAKE = {
    "media": "media",
    "genresAny": "genres_any",
    "genresAll": "genres_all",
    "genresNone": "genres_none",
    "kidsSafe": "kids_safe",
    "ratingMax": "rating_max",
    "countries": "country",
    "languages": "lang",
    "countriesNone": "countries_none",
    "languagesNone": "lang_none",
    "people": "people",
    "referenceTitles": "reference_titles",
    "excludeTitles": "exclude_titles",
    "scopeNote": "scope_note",
    **{camel: snake for snake, camel in base.CAMEL.items()},
}
NON_SEARCH_DETAILS = ("out_of_scope", "title_search", "clarify")
KEEPS_PREVIOUS = ("same_again", "agree_unclear")  # 조건을 바꾸지 않는 세부 의도
# 풀면 검색 문장에서도 지우는 표현: 작품·인물 이름과 장르 이름(변경 표시의 칸 이름)
RELEASED_WORDS = ("referenceTitles", "excludeTitles", "people", "genres_any", "genres_all", "genres_none")
REMAINING_WORDS = ("reference_titles", "exclude_titles", "people", "genres_any", "genres_all", "genres_none")
GENRE_KEYS = (("genresAny", "genres_any"), ("genresAll", "genres_all"), ("genresNone", "genres_none"))
SLOT_TO_SNAKE = {slot: snake for snake, slot in revise.SLOT.items()}
SELECTED = "selected_genres"  # 화면에서 고른 장르(공개 조건 genreIds)를 푸는 표시 필드
# 검색 문장(모델이 쓴 문장이나 이전 문장)에 남은 시간 **제한** 표현. 사용자 문장에는 쓰지 않는다.
# 제한을 뜻하는 말이 붙은 것만 읽는다("75분 이내", "2시간짜리"). 말이 붙지 않은 시간("75분 뒤 문이 열리는")은 줄거리다.
# 낱말의 일부("불안한 시간 여행"의 '한 시간', "175분"의 '75분', "3분기")도 시간 표현으로 읽지 않는다
MAX_WORDS = r"이내|이하|미만|안쪽|넘지\s*않는|안에\s*끝나는"
MIN_WORDS = r"이상|넘는"
ANY_WORDS = r"안팎|내외|정도|짜리|분량|길이"
_AMOUNT = (
    r"(?:(?:(?<![\d.~\-])(?P<h>\d+)|(?<![가-힣])(?P<hw>한|두|세|네|다섯))\s*시간"
    r"(?:\s*(?:(?P<half>반)|(?P<hm>\d+)\s*분))?"
    r"|(?<![\d.~\-])(?P<m>\d+)\s*분)"
)
# "1~2시간", "60~120분 사이", "1시간에서 2시간 분량": 범위로 쓴 길이. 형태가 제한이므로 뒤따르는 말이 없어도 읽는다
_RANGE = (
    r"(?<![\d.])(?P<a>\d+)\s*(?P<au>시간|분)?\s*(?:~|∼|-|에서)\s*(?P<b>\d+)\s*(?P<bu>시간|분)(?!기)"
    rf"(?:\s*(?P<rw>사이|{ANY_WORDS}))?"
)
# 범위를 먼저 읽는다. 지우지 않기로 한 범위("1시간에서 2시간짜리")의 일부를 낱개 표현으로 다시 읽지 않기 위해서다
RUNTIME_EXPRESSION = re.compile(
    rf"(?:(?P<range>{_RANGE})|{_AMOUNT}\s*(?:(?P<max>{MAX_WORDS})|(?P<min>{MIN_WORDS})|(?P<any>{ANY_WORDS})))"
    rf"(?P<tail>으로|[{base.PARTICLES}]*)"
)
HOUR_WORDS = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5}


def applies(request: RagRequest, settings: Settings) -> bool:
    """이 요청을 변경 표시 경로(이전 추천·수정 해석이 있는 후속 요청)로 해석하는가. 스위치와 요청의 칸만 본다."""
    previous = request.previousInterpretation
    return (
        settings.followup_marks_enabled
        and request.requestKind == "CHAT"
        and previous is not None
        and previous.intent in ("recommend", "refine")
    )


def notice_text(request: RagRequest) -> str:
    """모델 입력의 <직전 안내> 값. 미지원 조건 안내의 코드, 변경 미적용 안내의 표시, 둘 다 아니면 "없음"."""
    if request.previousChangeNotApplied:
        return NOT_APPLIED
    return request.previousConditionNoticeCode or "없음"


def user_input(
    request: RagRequest, labels: dict[str, dict[str, str]], with_exclusions: bool = False, after_find: bool = False
) -> str:
    """모델 입력. `after_find`(직전이 줄거리 찾기 결과)일 때만 끝에 한 줄을 더한다. 다른 요청의 입력은 그대로다."""
    selected = {
        **request.conditions.model_dump(exclude_unset=True),
        **request.finalOverrides.model_dump(exclude_unset=True),
    }
    lines = [f"<사용자 요청>{request.query}</사용자 요청>"]
    screen = base.screen_text(selected, labels)
    if screen:
        lines.append(f"<선택 조건>{screen}</선택 조건>")
    assert request.previousInterpretation is not None  # applies가 확인한다
    lines.append(f"<이전 조건>{previous_text(request.previousInterpretation, with_exclusions)}</이전 조건>")
    carried = carried_genre_names(request, labels)
    if carried:
        # 이전 공개 조건에만 있는 장르는 <이전 조건>의 필터에도 <선택 조건>에도 없다. 보여 주지 않으면 모델이
        # "없는 것은 풀지 않는다"는 규칙에 따라 그 장르의 해제를 표시하지 못한다
        lines.append(f"<이전 선택 조건>장르: {', '.join(carried)}</이전 선택 조건>")
    lines.append(f"<직전 안내>{notice_text(request)}</직전 안내>")
    if after_find:
        lines.append(AFTER_FIND_NOTE)
    return "\n".join(lines)


def situations(request: RagRequest, labels: dict[str, dict[str, str]]) -> frozenset[str]:
    """예시를 고르는 데 쓰는 요청 상황. 요청의 칸만 보고 사용자 문장은 보지 않는다."""
    found = set()
    if request.previousConditionNoticeCode or request.previousChangeNotApplied:
        found.add("notice")  # 직전 응답이 안내였다. 안내를 가리키는 말의 표시 약속(@unspecified)을 보인다
    if shown_genres(request, labels):
        found.add("selected")
    return frozenset(found)


def shown_genres(request: RagRequest, labels: dict[str, dict[str, str]]) -> list[str]:
    """모델 입력(<선택 조건> · <이전 선택 조건>)에 실제로 보이는 화면 장르의 이름.

    `user_input`과 같은 값으로 정한다: 이번 화면 선택에 최종 수정을 덮은 값이 먼저이고, 둘 다 장르를 말하지
    않았을 때만 이전 공개 조건의 장르가 보인다. 예시는 모델이 보는 입력에 맞춰 고른다.
    """
    chosen = {
        **request.conditions.model_dump(exclude_unset=True),
        **request.finalOverrides.model_dump(exclude_unset=True),
    }
    names = [labels.get("genres", {}).get(genre_id) for genre_id in chosen.get("genreIds") or []]
    return [name for name in names if name] or carried_genre_names(request, labels)


@functools.cache
def system(
    found: frozenset[str] = frozenset(prompt_examples.SITUATIONS),
    not_applied: bool = False,
    with_exclusions: bool = False,
    plot: bool = False,
    after_find: bool = False,
) -> str:
    """모델에 보내는 지시문: 규칙 + 이 상황의 예시. 상황을 주지 않으면 예시를 모두 붙인 글이다.

    `not_applied`는 직전 변경이 적용되지 않은 요청이다. 그 요청에만 끝에 문단 하나를 덧붙인다. 다른 요청의 지시문은
    글자 하나 바뀌지 않는다. `with_exclusions`는 규칙만 제외 칸이 있는 버전으로 바꾼다(예시·문단은 같다).
    """
    # `plot`(줄거리 찾기 스위치)은 제외 칸 규칙을 쓰는 요청에서만 v1.3으로 바꾼다. 그중 직전이 찾기 결과인 요청만 v1.4다
    plot_rules = AFTER_FIND_RULES if after_find else PLOT_RULES
    rules = (plot_rules if plot else EXCLUSION_RULES) if with_exclusions else RULES
    text = rules + "\n" + prompt_examples.render(prompt_examples.pick(EXAMPLES, found))
    return text + "\n" + NOT_APPLIED_NOTE if not_applied else text


def carried_genre_names(request: RagRequest, labels: dict[str, dict[str, str]]) -> list[str]:
    """이전 공개 조건의 장르 가운데 이번 요청에서도 효력이 있는 것의 이름.

    이번 요청이 화면에서 장르를 다시 고르거나 최종 수정으로 정하면 그 값이 이전 값을 덮으므로(계약의 우선순위)
    보여 주지 않는다.
    """
    previous = request.previousInterpretation
    assert previous is not None
    chosen = {
        **request.conditions.model_dump(exclude_unset=True),
        **request.finalOverrides.model_dump(exclude_unset=True),
    }
    if "genreIds" in chosen:
        return []
    ids = previous.effectiveConditions.model_dump(exclude_unset=True).get("genreIds") or []
    names = [labels.get("genres", {}).get(genre_id) for genre_id in ids]
    return list(dict.fromkeys(name for name in names if name))


def previous_runtime(previous: Interpretation) -> dict:
    """이전 요청에서 효력이 있던 시간 경계(표시 필드 이름 → 분). 공개 조건의 값이 먼저고, 없으면 필터의 값이다.

    모델 입력(`<이전 조건>`), 표시의 대상 판정(`lower_view`), 층 병합(`combine`)이 모두 이 값을 읽는다. 셋이 다른
    값을 읽으면 모델이 본 값을 풀라고 한 표시가 "없는 대상"으로 버려진다.
    """
    filters = previous.filters.model_dump(exclude_unset=True)
    effective = previous.effectiveConditions.model_dump(exclude_unset=True)
    out = {}
    for (camel, public), snake in zip(RUNTIME_PAIRS, revise.RUNTIME_FIELDS, strict=True):
        value = effective.get(public) if effective.get(public) is not None else filters.get(camel)
        if value is not None:
            out[snake] = value
    return out


def previous_text(previous: Interpretation, with_exclusions: bool = False) -> str:
    """`<이전 조건>` 입력. 지금 해석과 같은 형식이고, 시간 경계만 효력이 있던 값(`previous_runtime`)으로 맞춘다."""
    state = json.loads(base.previous_text(previous, with_exclusions))
    runtime = previous_runtime(previous)
    for snake in revise.RUNTIME_FIELDS:
        state["filters"][snake] = runtime.get(snake)
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def selected_ids(request: RagRequest) -> list[int]:
    """이번 문장이 풀 수 있는 '화면에서 고른 장르': 이번 화면 선택이 있으면 그것, 없으면 이전 공개 조건의 장르."""
    previous = request.previousInterpretation
    assert previous is not None
    screen = request.conditions.model_dump(exclude_unset=True)
    lower = previous.effectiveConditions.model_dump(exclude_unset=True)
    return list(dict.fromkeys(screen["genreIds"] if "genreIds" in screen else lower.get("genreIds") or []))


def selected_names(request: RagRequest, labels: dict) -> list[str]:
    names = [labels.get("genres", {}).get(genre_id) for genre_id in selected_ids(request)]
    return list(dict.fromkeys(name for name in names if name))


def previous_flat(previous: Interpretation) -> dict:
    """이전 해석을 표시 필드 이름의 평탄 조건(장르는 이름)으로. `<이전 조건>` 입력과 같은 변환을 쓴다.

    제외 칸은 값이 있으면 넣는다(스위치와 무관). 스위치가 꺼져 있으면 제외 칸 표시가 형식 오류라 손대지 않고, 이전
    값은 표시하지 않은 필드로 이어받는다(`carry_filters`).
    """
    state = json.loads(previous_text(previous, with_exclusions=True))
    flat = dict(state["filters"])
    for key in ("reference_titles", "exclude_titles", "people"):
        flat[key] = state.get(key, [])
    flat["scope_note"] = state.get("scope_note", "")
    return revise.flatten_previous(flat)


def _letters(text: str) -> str:
    """대조용 글자열: 유니코드 정규화, 소문자, 공백·문장 부호 제거. 뜻은 보지 않는다."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


QUOTE_MIN = 2  # 한 글자("만", "도")는 어느 문장에나 있어 근거가 되지 못한다


def quoted(marks: revise.Marks, query: str) -> revise.Marks:
    """근거 구절이 사용자 문장에 없는 해제를 버린다. 구절이 있는지만 보고 뜻은 판단하지 않는다.

    모델이 문장에 없는 조건을 스스로 푸는 일이 있다(장르와 연대만 바꾸자는 말에 국가 해제를 표시). 버린 해제의
    조건은 이전 값이 그대로 남는다. 같은 문장의 다른 표시(set, 근거가 있는 해제)는 그대로 적용한다. 근거를 받지
    않는 형식(`quote`가 None)은 대조하지 않는다.

    새로 시작(new·restart)에 지시어 해제가 함께 온 표시는 근거와 무관하게 그대로 둔다. 뜻이 하나로 정해지지 않는
    표시라 `revise.check_marks`가 보류해야 하는데, 지시어를 여기서 버리면 어긋남이 사라져 이전 조건과 안내를 버리는
    재시작이 적용된다.
    """
    sentence = _letters(query)
    fresh = marks.detail_intent in ("new", "restart")
    kept = []
    for release in marks.releases:
        if release.quote is not None and not (fresh and release.field is None):
            quote = _letters(release.quote)
            if len(quote) < QUOTE_MIN or quote not in sentence:
                continue
        kept.append(release)
    if len(kept) == len(marks.releases):
        return marks
    checked = copy.copy(marks)
    checked.releases = kept
    return checked


# 인용 부호의 여는 짝과 닫는 짝. 같은 부호로 여닫는 것(" ' `)은 차례로 짝을 짓는다
QUOTE_PAIRS = {"‘": "’", "“": "”", "「": "」", "『": "』", "《": "》", "〈": "〉", '"': '"', "'": "'", "`": "`"}


# 낱말 끝 부호의 읽기는 2의 거듭제곱으로 늘어난다. 경계에 영향을 주는 부호가 이보다 많으면 읽기를 다 펼치지 않고
# 첫 자리 뒤 전부를 인용 구간으로 본다(256가지까지 펼친다)
AMBIGUOUS_MAX = 8
# 낱말 안에 아포스트로피를 쓰지 않는 문자. 이 문자에 붙은 ' ’는 인용 부호다("영화'어느 날'")
NO_APOSTROPHE_SCRIPTS = ("HANGUL", "CJK", "HIRAGANA", "KATAKANA")


def _word_char(char: str) -> bool:
    """아포스트로피가 낱말 안에 올 수 있는 글자·숫자인가. 라틴 글자는 악센트가 있어도 해당한다("Café's", "L'été")."""
    return char.isalnum() and not unicodedata.name(char, "").startswith(NO_APOSTROPHE_SCRIPTS)


def _flanks(query: str, index: int) -> tuple[bool, bool]:
    """이 자리의 앞·뒤 글자가 낱말 글자인가."""
    return index > 0 and _word_char(query[index - 1]), index + 1 < len(query) and _word_char(query[index + 1])


def _inside_word(query: str, index: int) -> bool:
    """낱말 글자 사이에 낀 ' 또는 ’. 낱말의 아포스트로피다("Don't", "O'Brien", "90's"). 인용 부호로 보지 않는다."""
    return query[index] in "'’" and all(_flanks(query, index))


def _settled(query: str) -> list[range]:
    """' ‘ ’가 아닌 부호로 짝이 지어진 인용 구간의 자리들. 그 안의 ' ’는 구간의 경계에 영향을 주지 않는다."""
    found, index = [], 0
    while index < len(query):
        close = QUOTE_PAIRS.get(query[index])
        end = query.find(close, index + 1) if close and query[index] not in "'‘" else -1
        if end < 0:
            index += 1
            continue
        found.append(range(index, end + 1))
        index = end + 1
    return found


def _word_final(query: str) -> list[int]:
    """아포스트로피로도 인용 부호로도 읽히는 자리: 낱말 끝에 붙은 ' 또는 ’("Fans' Choice", "'Up'은"의 뒤쪽).

    읽기가 갈리지 않는 것은 뺀다(Codex F-088-011).
    - 다른 부호로 이미 짝이 지어진 인용 구간 안의 것("Fans' Choice"를 큰따옴표로 싼 경우)
    - 앞에 여는 ‘가 없는 ’. 닫을 것이 없으니 인용 부호로 읽어도 달라지지 않는다
    """
    settled = _settled(query)
    return [
        i
        for i, ch in enumerate(query)
        if ch in "'’"
        and _flanks(query, i) == (True, False)
        and not any(i in span for span in settled)
        and (ch == "'" or "‘" in query[:i])
    ]


def _marks(query: str) -> tuple[list[int], frozenset[int]]:
    """(인용 부호로 읽을 수 있는 자리들, 그 가운데 읽기가 갈리는 자리들). 문장은 여기서 한 번만 훑는다.

    낱말 안의 아포스트로피와, 읽기가 갈리지 않는 낱말 끝 부호(다른 부호의 인용 구간 안, 닫을 것이 없는 ’)는 인용
    부호가 아니므로 뺀다.
    """
    unsure = frozenset(_word_final(query))
    signs = set(QUOTE_PAIRS) | set(QUOTE_PAIRS.values())
    found = []
    for index, char in enumerate(query):
        if char not in signs or _inside_word(query, index):
            continue
        if char in "'’" and _flanks(query, index) == (True, False) and index not in unsure:
            continue
        found.append(index)
    return found, unsure


def _spans(
    query: str, marks: list[int], unsure: frozenset[int], ignored: frozenset[int]
) -> tuple[list[str], list[str]] | None:
    """`ignored` 자리의 부호를 아포스트로피로 읽었을 때의 (인용 구간들, 그 밖의 구간들). 성립하지 않는 읽기면 None.

    성립하지 않는 읽기
    - 아포스트로피일 수도 있는 부호를 인용 부호로 읽었는데 닫히지 않는다
      ("Fans' Choice는 빼고"를 인용의 시작으로 읽는 것)
    - 여는 부호가 닫히지 않는데, 닫는 짝이 될 수 있는 부호를 뒤에서 아포스트로피로 읽고 지나쳤다("'Don't Look Up'은"의
      끝 부호를 아포스트로피로 읽는 것). 짝이 지어지는 읽기가 따로 있다
    """
    live = [index for index in marks if index not in ignored]
    inside, outside, start, at = [], [], 0, 0
    while at < len(live):
        index = live[at]
        close = QUOTE_PAIRS.get(query[index])
        if close is None:  # 닫는 부호만 있는 자리(’ ” 」): 열린 구간이 없으면 뜻이 없다
            at += 1
            continue
        # 구간 안의 다른 부호와 "Don't" 같은 말은 구간을 끊지 않는다
        pair = next((k for k in range(at + 1, len(live)) if query[live[k]] == close), None)
        outside.append(query[start:index])
        if pair is None:
            if index in unsure or any(i > index and query[i] == close for i in ignored):
                return None
            inside.append(query[index + 1 :])
            return inside, outside
        inside.append(query[index + 1 : live[pair]])
        start, at = live[pair] + 1, pair + 1
    outside.append(query[start:])
    return inside, outside


def quote_readings(query: str) -> list[tuple[list[str], list[str]]]:
    """문장을 (인용 부호로 싼 구간들, 그 밖의 구간들)로 나눈 읽기들. 뜻은 보지 않고 부호의 자리만 본다.

    - 여는 부호가 닫히지 않으면 그 뒤 전부를 인용 구간으로 본다. 어디까지가 옮겨 온 글인지 알 수 없을 때 사용자의 말로
      보지 않는 쪽이다(확실하지 않으면 풀지 않는다, 5.1절). 인용 구간 안의 다른 부호는 구간을 끊지 않는다.
    - 낱말 글자 사이의 ' ’는 아포스트로피다(`_inside_word`). 제목 "Don't Look Up", "Café's Window"가 닫히지 않은
      인용으로 읽혀 뒤의 직접 요청을 삼키면 안 된다(Codex F-088-010). 한글·한자·가나에 붙은 부호는 인용 부호다.
    - 낱말 끝의 ' ’는 아포스트로피로도 인용 부호로도 읽힌다("Fans' Choice", "memo'장르는 빼'"). 부호만으로는 가를
      수 없으므로 **성립하는 읽기를 모두** 돌려준다. `own_words`는 어느 읽기에서든 인용 안에만 있는 근거를 버린다.

    가리지 못하는 것: 옮겨 온 글이 자기 부호와 같은 부호를 안에 또 쓰면("'장르는 '전부' 없애'") 구간이 거기서 끊겨
    뒤쪽이 밖으로 보인다. 겹친 인용과 나란한 인용은 부호만으로 가를 수 없어 지시문 규칙 8에 맡긴다.
    """
    marks, unsure = _marks(query)
    if len(unsure) > AMBIGUOUS_MAX:
        first = min(unsure)
        return [([query[first + 1 :]], [query[:first]])]
    found = []
    for size in range(len(unsure) + 1):
        for ignored in itertools.combinations(sorted(unsure), size):
            reading = _spans(query, marks, unsure, frozenset(ignored))
            if reading is not None and reading not in found:
                found.append(reading)
    return found


def quoted_spans(query: str) -> tuple[list[str], list[str]]:
    """낱말 끝의 ' ’를 모두 아포스트로피로 읽었을 때의 (인용 구간들, 그 밖의 구간들).

    그 읽기가 성립하지 않으면 성립하는 첫 읽기.
    """
    marks, unsure = _marks(query)
    return _spans(query, marks, unsure, unsure) or quote_readings(query)[0]


def own_words(marks: revise.Marks, query: str) -> revise.Marks:
    """근거 구절이 인용 부호로 싼 구간 **안에만** 있는 해제를 버린다. 구절의 자리만 보고 뜻은 판단하지 않는다.

    사용자가 남의 글로 옮겨 온 문장("받은 쪽지: ‘장르 칸은 전부 비울 것’")은 사용자의 요청이 아니다(지시문 규칙 8).
    모델이 그 문장을 근거로 조건을 풀면, 근거 구절은 문장에 실제로 있으므로 `quoted`를 통과한다. 여기서 그 해제만
    버리고 같은 문장의 다른 표시(사용자가 직접 한 말의 변경)는 그대로 적용한다.

    버리지 않는 것
    - 인용 구간이 푸는 값의 이름 그 자체인 해제("'어느 날'은 빼줘"에서 근거 구절이 제목만인 경우).
      사용자가 값을 따옴표로 쓴 것이다
    - 근거 구절이 인용 구간 밖의 말에도 걸치거나 밖에도 있는 해제. 사용자가 직접 한 말이 들어 있다
    - 근거를 받지 않는 형식(`quote`가 None)
    """
    readings = [
        ([_letters(span) for span in inside], [_letters(part) for part in outside])
        for inside, outside in quote_readings(query)
        if inside
    ]
    if not readings:
        return marks

    def pasted(release: revise.Release) -> bool:
        quote = _letters(release.quote) if release.quote is not None else ""
        if len(quote) < QUOTE_MIN:
            return False
        values = release.value if isinstance(release.value, list) else [release.value]
        # 제외 칸은 값 이름 예외를 쓰지 않는다: 값이 코드라 메모 속 `‘JP’`를 근거로 낸 해제가 이 예외로 통과한다.
        # 따옴표 안 나라 이름·코드만 근거로 적은 해제는 버려져 제외가 남는다(더 빠지는 쪽, L-260)
        own_name = release.field not in revise.EXCLUSION_FIELDS
        names = {_letters(value) for value in values if isinstance(value, str)} if own_name else set()
        # 어느 한 읽기에서라도 인용 안에만 있으면 옮겨 온 글로 본다(읽기가 갈리면 풀지 않는 쪽)
        return any(
            not any(quote in part for part in rest) and any(quote in span and span not in names for span in spans)
            for spans, rest in readings
        )

    kept = [release for release in marks.releases if not pasted(release)]
    if len(kept) == len(marks.releases):
        return marks
    checked = copy.copy(marks)
    checked.releases = kept
    return checked


def record_exclusions(changes: dict, before: dict, after: dict) -> None:
    """제외 칸의 변경 기록을 최종 필터와의 차이로 맞춘다(평가·추적용, 응답에는 싣지 않는다). 표시 필드 이름으로 적는다.

    판정은 `revise`가 했다. 기록만 겹침 정리·광둥어 보완(`exclusions.resolve`)까지 끝난 결과로 다시 적는다:
    중국어를 빼면 더해지는 광둥어(cn)도 기록에 남는다(옛 기록과 같다).
    """
    for wire, name in exclusions.WIRE.items():
        for part in ("added", "released"):
            changes.get(part, {}).pop(wire, None)
        old, new = before.get(name) or [], after.get(name) or []
        more = [code for code in new if code not in old]
        gone = [code for code in old if code not in new]
        if more:
            changes.setdefault("added", {})[wire] = more
        if gone:
            changes.setdefault("released", {})[wire] = gone
    for part in ("added", "released"):
        if part in changes and not changes[part]:
            changes.pop(part)


def ignore_absent_exclusions(marks: revise.Marks, previous: dict, *, dropped: bool = False) -> revise.Marks:
    """직전 변경이 적용되지 않은 요청에서, 이전 제외에 없는 코드의 제외 칸 해제를 표시에서 뺀다(L-265).

    다른 칸은 같은 경우를 대상 불명으로 보류한다(`revise.apply`의 F 문맥). 제외 칸은 무시한다: 실제 모델이 포함 나라의
    해제를 제외 칸에 잘못 적는 일이 있다("독일 작품 말고 튀르키예 작품으로 바꿔줘"에서 `country replace [TR]`와
    `countries_none` 해제 [DE], 평가 x90-f88 U4-012 3회 모두). 보류하면 맞던 변경이 안내로 끝난다.
    세부 의도를 정하기(`settle`) 전에 빼므로, 무시한 해제는 다른 변경의 근거가 되지 않는다(짧은 동의·same_again에
    붙은 시간 변경은 다른 칸처럼 보류된다). 무시하는 것은 고른 코드가 **하나도** 없는 해제뿐이다. 일부만 있으면 무엇을
    가리킨 것인지 정할 수 없으므로 표시를 그대로 두어 다른 칸처럼 대상 불명으로 보류한다(PR #100 리뷰, 계약 docs #146
    "확실하지 않으면 풀지 않는다"). 무시한 해제만 있던 release는
    변경 없는 요청이다(검색 문장이 있으면 change, 없으면 same_again). `dropped`(근거가 없거나 인용문 안이라 앞에서 버린
    해제가 있다)면 이름을 바꾸지 않는다: 남은 변경이 없는 release로 다른 칸처럼 보류된다(F-90-001).
    """
    kept: list[revise.Release] = []
    ignored = False
    added = {(s.field, code) for s in marks.sets if s.field in revise.EXCLUSION_FIELDS for code in s.value}
    for release in marks.releases:
        if release.field not in revise.EXCLUSION_FIELDS:
            kept.append(release)
            continue
        if isinstance(release.value, list) and any((release.field, code) in added for code in release.value):
            kept.append(release)  # 같은 코드를 빼면서 푸는 표시는 대상 유무와 상관없이 충돌로 보류한다(F-90-009)
            continue
        current = previous.get(release.field) or []
        if release.value is None:
            present = bool(current)
        else:
            values = release.value if isinstance(release.value, list) else [release.value]
            present = any(code in current for code in values)
        if not present:
            ignored = True
        else:
            kept.append(release)  # 일부 코드만 있어도 그대로 둔다: `revise.apply`가 대상 불명으로 보류한다
    if not ignored:
        return marks
    out = copy.copy(marks)
    out.releases = kept
    if (
        out.detail_intent == "release"
        and marks.intent in revise.OUTER["release"]  # 원래 어긋난 의도는 이름을 바꿔 가리지 않는다(F-90-010)
        and not kept
        and not out.sets
        and not dropped
    ):
        out.detail_intent = "change" if out.semantic_query else "same_again"
    return out


def without_subject(marks: revise.Marks, answer: str | None, flat: dict) -> revise.Marks:
    """모델이 이전 인물·기준 작품을 이어 가지 않는다고 답했으면(`drop`) 그 둘의 해제 표시를 더한다(이슈 #125, L-351).

    사용자 문장을 해석하지 않는다. 모델의 답(`subject_check`)과 표시, 이전 조건(`flat`)만 본다. 더한 해제는 모델이 쓴
    해제와 같은 길로 적용된다(조건·출처·변경 기록·검색 문장 정리). 근거 구절이 없는 해제라 `quoted` 뒤에 더한다.
    - 조건을 바꾸거나 풀거나 다시 추천해 달라는 말(`SUBJECT_DETAILS`)에만 적용한다. '같은 조건 다시'에 해제가 붙으면
      `settle`이 세부 의도를 해제로 맞춘다.
    - 이번 문장이 그 조건을 직접 정하거나 풀었으면(set·release) 그 표시를 따르고 더하지 않는다.
    - 기준 작품이 걸어 둔 제목 제외(`exclude_titles`)는 풀지 않는다. 그 작품이 다시 추천되지 않게 남긴다.
    """
    if answer != "drop" or marks.detail_intent not in SUBJECT_DETAILS or marks.intent not in ("recommend", "refine"):
        return marks
    touched = {item.field for item in marks.sets} | {item.field for item in marks.releases}
    extra = [revise.Release(name) for name in SUBJECT_FIELDS if flat.get(name) and name not in touched]
    if not extra:
        return marks
    dropped = copy.copy(marks)
    dropped.releases = [*marks.releases, *extra]
    return dropped


def settle(marks: revise.Marks) -> revise.Marks:
    """세부 의도 이름과 표시가 어긋났지만 표시의 뜻이 하나로 정해지는 경우, 이름을 표시에 맞춘다.

    조건을 바꾸는 것은 `set`·`release`이고 세부 의도는 그 요약이다. 요약만 틀린 표시를 통째로 보류하면 분명한
    변경이 적용되지 않는다(옛 평가의 "풀고 다시 추천해 줘": 해제 표시가 있는데 이름이 '같은 조건 다시'라 보류).
    뜻이 하나로 정해지지 않는 어긋남(새 추천인데 해제가 있음, 동의인데 새 조건만 있음 등)은 건드리지 않고
    `revise.check_marks`가 보류한다.
    """
    detail = marks.detail_intent
    if detail == "same_again" and marks.releases:
        detail = "release"  # 조건을 풀면서 다시 보여 달라는 말
    elif detail == "release" and not marks.releases and marks.sets:
        detail = "change"  # 푸는 표시 없이 새 값만 있다
    elif detail == "change" and not marks.sets and marks.releases:
        detail = "release"
    elif detail == "change" and not marks.sets and not marks.releases and not marks.semantic_query:
        detail = "same_again"  # 바꾼 것이 없다
    if detail == marks.detail_intent:
        return marks
    settled = copy.copy(marks)
    settled.detail_intent = detail
    if marks.intent in ("recommend", "refine"):
        settled.intent = revise.OUTER[detail][0]
    return settled


def _raw_from_flat(flat: dict, intent: str, semantic: str, question: str) -> dict:
    """평탄 조건을 `interpret.clean`이 받는 형식으로(값의 정리·허용 목록 검사는 `clean`이 한다)."""
    filters = {
        "media": flat.get("media") or "",
        **{
            name: list(flat.get(name) or [])
            for name in ("genres_any", "genres_all", "genres_none", "country", "lang", *revise.EXCLUSION_FIELDS)
        },
        **{name: flat.get(name) for name in base.INT_FIELDS},
        "kids_safe": flat.get("kids_safe") is True,
        "rating_max": flat.get("rating_max"),
    }
    return {
        "intent": intent,
        "filters": filters,
        "semantic_query": semantic,
        "reference_titles": list(flat.get("reference_titles") or []),
        "exclude_titles": list(flat.get("exclude_titles") or []),
        "people": list(flat.get("people") or []),
        "clarify_question": question,
        "scope_note": flat.get("scope_note") or "",
    }


def lower_view(request: RagRequest, previous: Interpretation, labels: dict, screen_runtime: bool = True) -> dict:
    """이번 문장이 바꾸기 전에 효력이 있는 조건(표시 필드 이름). 표시의 대상과 값의 변화를 이 보기로 판정한다.

    - 시간 경계: 이번 화면에서 골랐으면 그 값, 아니면 이전 요청에서 효력이 있던 값(`previous_runtime`). 현재 문장은
      화면 선택보다 우선하므로(계약의 우선순위) "시간 조건은 풀어 줘"는 화면에서 고른 시간도 푼다. 값을 집어 푸는
      표시("90분 제한은 풀어 줘")는 지금 효력이 있는 값일 때만 대상이 있다.
    - 화면에서 고른 장르(`selected_genres`): 이번 화면 선택이 있으면 그것, 없으면 이전 공개 조건의 장르.

    `screen_runtime=False`는 화면의 시간을 얹지 않은 이전 조건만의 보기다(`apply_marks`가 재명시 판정에 쓴다).
    """
    view = previous_flat(previous)
    screen = request.conditions.model_dump(exclude_unset=True)
    for (_, public), snake in zip(RUNTIME_PAIRS, revise.RUNTIME_FIELDS, strict=True):
        if screen_runtime and screen.get(public) is not None:
            view[snake] = screen[public]
    selected = selected_names(request, labels)
    if selected:
        view[SELECTED] = selected
    return view


def apply_marks(request: RagRequest, marks: revise.Marks, labels: dict) -> tuple[revise.Marks, revise.Revised]:
    """표시를 지금 효력이 있는 조건에 적용한다.

    '같은 조건 다시'(same_again)는 이전 조건을 기준으로 한 말이다. 이전 값(75분)을 다시 말했는데 이번 화면에서 다른
    값(90분)을 골랐으면, 효력 있는 값과 달라 "같은 조건이라면서 값을 바꾼 표시"로 보류된다. 이전 조건만 놓고 보면
    바뀐 것이 없는 재명시일 때는 뜻이 하나다(문장의 값이 화면 값을 이긴다). 세부 의도를 값 변경(change)으로 읽는다.
    """
    previous = request.previousInterpretation
    assert previous is not None
    context = {
        "notice_code": request.previousConditionNoticeCode,
        "change_not_applied": bool(request.previousChangeNotApplied),
    }
    revised = revise.apply(lower_view(request, previous, labels), marks, **context)
    if revised.mark_errors and marks.detail_intent == "same_again":
        alone = revise.apply(lower_view(request, previous, labels, screen_runtime=False), marks, **context)
        if not alone.mark_errors and alone.outcome == "no_change":
            marks = copy.copy(marks)
            marks.detail_intent = "change"
            revised = revise.apply(lower_view(request, previous, labels), marks, **context)
    return marks, revised


def touched_fields(revised: revise.Revised) -> set[str]:
    """이번 문장이 실제로 바꾼 표시 필드 이름(풀었거나 더했거나 값을 바꾼 것)."""
    names = {name for part in ("released", "added", "changed") for name in revised.changes.get(part, {})}
    return {SLOT_TO_SNAKE.get(name, name) for name in names}


def whole_releases(marks: revise.Marks) -> set[str]:
    """값을 고르지 않고 필드나 묶음을 통째로 풀라고 표시한 필드 이름."""
    return {
        name for r in marks.releases if r.field and r.value is None for name in revise.GROUPS.get(r.field, (r.field,))
    }


def selected_release(marks: revise.Marks, released: dict) -> tuple[set[str], bool]:
    """(화면에서 고른 장르 가운데 풀 이름, 통째로 푸는가).

    문장으로 정한 장르 필터와 화면에서 고른 장르에 같은 이름이 있을 수 있으므로, 표시가 가리킨 쪽만 푼다.
    - `selected_genres` 해제: 화면에서 고른 장르에서 실제로 풀린 이름(`released`).
    - 장르 조건 전체(`genres`) 해제: 화면에서 고른 장르도 통째로.
    - 장르 필터(`genres_any`·`genres_all`·`genres_none`)의 해제는 화면에서 고른 장르와 무관하다. 지목한 필터에
      그 이름이 없으면 없는 대상이고, 같은 이름이 화면에서 고른 장르에 있어도 건드리지 않는다.
    """
    # 새로 시작에서는 `genres` 해제가 버려질 이전 문장의 장르를 가리킨다(실제 모델의 표시). 화면 장르는 두고,
    # 화면 장르를 풀려면 `selected_genres`를 쓴다
    whole = marks.detail_intent not in ("new", "restart") and any(
        r.field == "genres" and r.value is None for r in marks.releases
    )
    return set(released.get(SELECTED, [])), whole


def excluded_names(marks: revise.Marks, revised: revise.Revised) -> set[str]:
    """이번 문장이 결과에서 빼라고 새로 정했고 표시를 적용한 뒤에도 제외로 남은 장르 이름.

    한 응답이 제외에 더한 값을 뒤이은 표시가 다시 바꾸면 그 값은 최종 제외가 아니다. 이전부터 제외였던 이름을
    다시 적은 것도 이번 문장의 제외가 아니다(적지 않은 것과 결과가 같다). 화면에서 고른 같은 장르를 밀어내는 것은
    새로 정한 제외뿐이고, 이전 제외와 겹치는 화면 장르를 풀려면 `selected_genres` 해제를 쓴다.
    """
    return set(revised.excluded)


def _unnamed_ids(ids: list[int]) -> list[int]:
    """공통 장르 이름으로 되돌릴 수 없는 장르 번호(이름으로 다시 만들면 사라지는 값)."""
    names = base.genre_names(ids)
    known = {*genres.any_ids(names), *genres.all_ids(names, tv=False), *genres.all_ids(names, tv=True)}
    return [genre_id for genre_id in ids if genre_id not in known]


def carry_filters(previous_filters: dict, cleaned: dict, revised: revise.Revised, marks: revise.Marks) -> dict:
    """이전 필터에 이번 변경만 반영한 필터(시간 경계 제외, 시간은 `combine`이 층으로 정한다).

    이번 문장이 표시하지 않은 필드는 이전 값을 **그대로** 이어받는다. 이름으로 바꿨다가 되돌리면 사라지는 값
    (0, 이름 없는 장르 번호, 값 정리가 버리는 값)이 표시 없이 빠지지 않게 하기 위해서다.

    표시한 필드는 두 단계로 정한다. ① 이전 값 가운데 무엇을 버릴지: 통째로 풀었거나 값을 통째로 바꾸면(replace)
    전부, 아니면 이름을 집어 푼 것만. ② 그 위에 적용 결과(`cleaned`: 해제 뒤 set까지 반영된 값)를 얹는다. 이전 값이
    이름 없는 장르 번호라 변경 기록에 "바꿈"으로 잡히지 않아도, replace 표시가 있으면 전부 버린다.
    장르는 번호가 작품 종류에 따라 달라지므로('모두 포함'), 작품 종류가 바뀌면 표시하지 않았어도 다시 만든다.
    """
    freed = whole_releases(marks)
    # set은 값 검사를 통과한 것만 본다(`revised.explicit`·`revised.replaced`). 무효로 판정된 set이 이전 값을 지우면
    # 변경 기록 없이 조건이 사라진다
    replaced = revised.replaced
    marked = touched_fields(revised) | freed | revised.explicit | replaced
    runtime = {camel for camel, _ in RUNTIME_PAIRS}
    media_changed = cleaned.get("media") != previous_filters.get("media")
    genre_snake = dict(GENRE_KEYS)
    out: dict = {}
    for camel in dict.fromkeys([*previous_filters, *cleaned]):
        if camel in runtime:
            continue
        snake = CAMEL_TO_SNAKE.get(camel, camel)
        if camel in genre_snake and (snake in marked or (media_changed and camel == "genresAll")):
            drop_all = snake in freed or snake in replaced
            kept = [] if drop_all else _unnamed_ids(previous_filters.get(camel) or [])
            value = sorted({*(cleaned.get(camel) or []), *kept})
        elif snake in marked:
            value = cleaned.get(camel)
        else:
            value = previous_filters.get(camel)
        before = previous_filters.get(camel)
        if isinstance(value, list) and isinstance(before, list) and sorted(value) == sorted(before):
            value = before  # 원소가 같으면 이전 값 그대로다(순서만 다른 것은 바뀐 것이 아니다)
        if value not in (None, [], ""):
            out[camel] = value
    return out


def final_genre_numbers(request: RagRequest, rules: object) -> frozenset[int]:
    """최종 수정이 확정한 장르 선택지가 검색의 필수 그룹에 넣는 장르 번호(매핑의 `mustGenreIds`·`anyGenreIds`).

    매핑이 없거나 그 선택지가 매핑에 없으면 비어 있다. 여기서는 끝내지 않는다: 매핑의 결함은 검색 단계가
    계약 위반으로 끝내고, 해석 단계는 그 전과 같은 결과를 낸다.
    """
    chosen = request.finalOverrides.model_dump(exclude_unset=True).get("genreIds") or []
    entries = rules.get("genres") if isinstance(rules, dict) else None
    if not chosen or not isinstance(entries, dict):
        return frozenset()
    numbers: set[int] = set()
    for genre_id in chosen:
        entry = entries.get(genre_id)
        for key in ("mustGenreIds", "anyGenreIds"):
            values = entry.get(key) if isinstance(entry, dict) else None
            if isinstance(values, list):
                numbers |= {value for value in values if isinstance(value, int) and not isinstance(value, bool)}
    return frozenset(numbers)


def combine(
    request: RagRequest,
    filters: dict,
    cleaned: dict,
    revised: revise.Revised,
    marks: revise.Marks | None,
    restart: bool,
    labels: dict,
    confirmed: frozenset[int] = frozenset(),
) -> tuple[dict, dict, dict, list[dict]]:
    """(filters, effectiveConditions, conditionSources, ignoredConditions)

    `confirmed`는 최종 수정이 확정한 장르가 실제 검색에서 쓰는 장르 번호다(`final_genre_numbers`).

    `marks`가 None이면 이번 변경을 보류한 요청이다: 현재 문장 층이 비고, 값과 출처에 표시가 하나도 적용되지 않는다.
    화면 선택과 최종 수정은 보류와 무관하게 계약 순서대로 합친다.

    우선순위는 계약대로다: finalOverrides > 현재 문장 > 화면 선택 > 이전 해석. 층을 그대로 쌓는다.

    - 이전 해석: 이전 공개 조건. 시간 경계가 이전 filters에만 있으면 그것도 이 층이다. 새로 시작하는 요청은 지금
      해석과 같이 이전의 시간 경계만 버린다(화면에서 골라 둔 장르·시청 제외 같은 공개 조건은 이어간다).
    - 화면 선택 → 현재 문장(이번 문장이 정하거나 푼 시간 경계, 풀라고 한 장르) → 최종 수정.

    시간 경계가 뒤집히면 `conditions.merge`가 낮은 우선순위의 반대쪽 경계를 버린다. 최종 러닝타임은 filters에도
    같은 값으로 맞춘다. series·variety는 러닝타임을 없앤다.
    """
    previous = request.previousInterpretation
    assert previous is not None
    explicit = frozenset() if marks is None else frozenset(revised.explicit)
    released = {} if marks is None else revised.changes.get("released", {})
    previous_filters = previous.filters.model_dump(exclude_unset=True)
    lower = previous.effectiveConditions.model_dump(exclude_unset=True)
    for camel, public in RUNTIME_PAIRS:
        if restart:
            lower.pop(public, None)
        elif public not in lower and previous_filters.get(camel) is not None:
            lower[public] = previous_filters[camel]  # filters에만 있던 시간 경계(previous_runtime과 같다)
    screen = request.conditions.model_dump(exclude_unset=True)
    final = request.finalOverrides.model_dump(exclude_unset=True)
    text: dict = {}
    # 표시가 실제로 푼 경계만 해제로 본다. 다른 안내를 가리킨 지시어나 값이 맞지 않는 해제는 여기에 없다
    freed = set() if marks is None else revised.freed
    for (camel, public), snake in zip(RUNTIME_PAIRS, revise.RUNTIME_FIELDS, strict=True):
        said = snake in explicit and cleaned.get(camel) is not None
        if said and cleaned[camel] != screen.get(public):
            text[public] = cleaned[camel]  # 이번 문장이 정한 시간 경계
        elif snake in released and not said and snake in freed:
            text[public] = []  # 이번 문장이 풀라고 한 시간 경계: 이전·화면 값을 모두 없앤다
        # 풀라는 표시 없이 `released`에만 있는 경계는 이번 문장의 반대쪽 값과 뒤집혀 밀린 것이다. 여기서 지우지 않는다.
        # 최종 수정이 그 반대쪽 값을 바꾸면 뒤집힘이 없어지므로, 승자를 고른 뒤에도 뒤집힐 때만 병합이 버린다
        # 표시한 값이 화면에서 고른 값과 같으면 화면 선택으로 둔다(모델이 화면 값을 옮겨 쓴 경우. 값은 같다)
    names, whole = (set(), False) if marks is None else selected_release(marks, released)
    # 직전 변경이 적용되지 않은 요청에서 이전 요청부터 이어진 화면 장르는 이전 조건이다. 결과에서 빼 달라는 말로는
    # 풀지 않는다(이전 조건은 명시한 해제나 값 변경으로만 바뀐다, 5.1절). 이번 요청의 화면 선택은 아래 규칙 그대로다
    kept_previous = bool(request.previousChangeNotApplied) and "genreIds" not in screen
    if marks is not None and not kept_previous:
        # 이번 문장이 결과에서 빼라고 한 장르는 화면에서 고른 같은 장르를 이긴다(현재 문장 > 화면 선택 > 이전 해석).
        # 두면 검색에 그 장르의 "필수"와 "제외"가 함께 남아 결과가 없다. 새로 시작하는 요청에도 같다
        names = names | excluded_names(marks, revised)
    if names or whole:
        # 우선순위의 승자(화면 선택이 있으면 그것, 없으면 이전 해석)에만 적용한다. 둘을 합치면 화면이 덮은 이전
        # 장르가 되살아난다. 최종 수정이 같은 장르를 확정하면 그 값이 다시 이긴다(아래 병합 순서)
        have = selected_ids(request)
        keep = [] if whole else [i for i in have if labels.get("genres", {}).get(i) not in names]
        if len(keep) != len(have):
            text["genreIds"] = keep
    layers = [lower, screen, text, final]
    # 시간 경계는 경계마다 가장 높은 층의 값(또는 해제)만 남긴 뒤 합친다. 층을 차례로 쌓기만 하면, 화면의 최대가
    # 이전 최소와 뒤집혀 이전 최소를 지운 다음 문장이나 최종 수정이 그 화면 값을 걷어내도 이전 최소가 돌아오지 않는다.
    # 승자끼리 여전히 뒤집힐 때만 `conditions.merge`가 낮은 우선순위의 경계를 버린다
    for _, public in RUNTIME_PAIRS:
        top = max((index for index, layer in enumerate(layers) if public in layer), default=None)
        if top is not None:
            layers = [
                {key: value for key, value in layer.items() if key != public or index == top}
                for index, layer in enumerate(layers)
            ]
    names_of = ("PREVIOUS_INTERPRETATION", "SCREEN_SELECTION", "CURRENT_TEXT", "FINAL_OVERRIDE")
    effective, sources = conditions.merge(list(zip(layers, names_of, strict=True)))
    # 최종 수정이 확정한 장르는 문장이나 이전 해석의 제외보다 우선한다(공통 스키마 2절). 제외에 두면 검색에 그 장르의
    # "필수"와 "제외"가 함께 가 결과가 없고, 저장된 해석으로 다음 요청에도 이어진다. 다른 제외 값은 그대로 둔다.
    # 번호는 검색이 쓰는 매핑에서 읽는다. 화면 선택지 이름은 공통 장르 이름이 아닐 수 있다("SF·판타지")
    if confirmed and filters.get("genresNone"):
        rest = [number for number in filters["genresNone"] if number not in confirmed]
        if rest:
            filters["genresNone"] = rest
        else:
            filters.pop("genresNone")
    for key, value in filters.items():
        snake = CAMEL_TO_SNAKE.get(key, key)
        inherited = not restart and snake not in explicit and previous_filters.get(key) == value
        sources[f"filters.{key}"] = "PREVIOUS_INTERPRETATION" if inherited else "CURRENT_TEXT"
    # 이전 해석이나 이번 문장에서 온 시간 경계(화면·최종 수정에서만 온 값과 구분한다)
    from_talk = {camel for camel, public in RUNTIME_PAIRS if public in lower or text.get(public) not in (None, [])}
    for camel, public in RUNTIME_PAIRS:
        if public in effective:
            filters[camel] = effective[public]
            sources[f"filters.{camel}"] = sources[f"effectiveConditions.{public}"]
    ignored: list[dict] = []
    if filters.get("media") in base.TV_MEDIA:
        chosen = {**screen, **final}
        for camel, public in RUNTIME_PAIRS:
            if camel in filters:
                filters.pop(camel, None)
                sources.pop(f"filters.{camel}", None)
                if camel in from_talk:  # 화면·최종 수정에서만 온 값은 effectiveConditions 기록만 남긴다
                    ignored.append({"field": f"filters.{camel}", "reason": "TV_RUNTIME_UNAVAILABLE"})
            if public in effective or public in chosen:
                effective.pop(public, None)
                sources.pop(f"effectiveConditions.{public}", None)
                ignored.append({"field": f"effectiveConditions.{public}", "reason": "TV_RUNTIME_UNAVAILABLE"})
    return filters, effective, sources, ignored


def _minutes(match: re.Match) -> int:
    """시간 표현 하나가 뜻하는 분."""
    if match["m"] is not None:
        return int(match["m"])
    hours = int(match["h"]) if match["h"] is not None else HOUR_WORDS[match["hw"]]
    return hours * 60 + (30 if match["half"] else 0) + int(match["hm"] or 0)


def strip_runtime(semantic: str, gone_min: set[int], gone_max: set[int], left: dict, before: dict | None = None) -> str:
    """검색 문장에서 없어진 시간 경계의 제한 표현만 지운다.

    - "75분 이내"처럼 방향이 있는 말은 같은 방향의 없어진 값일 때만 지운다(최대 75분을 풀었으면 "75분 이내").
    - "2시간짜리"처럼 방향이 없는 말은 어느 쪽이든 없어진 값이고, 남은 경계(`left`)에 같은 값이 없을 때 지운다.
    - "1~2시간"처럼 범위로 쓴 길이는 **이전 조건을 적은 범위**일 때만 손댄다. 숫자와 함께 뒤따르는 말을 본다.
      · 사건의 시간을 말하는 범위("60~120분 사이에 벌어지는", "10~30분 사이를 오가는": '사이' 뒤에 '의'가 아닌
        조사)는 숫자가 조건과 같아도 내용이다. 손대지 않는다.
      · 작품의 길이를 말하는 범위("60~120분짜리", "1~2시간 분량의": 짜리·분량·길이·안팎·내외·정도)는 작은 값이
        이전 최소이고 큰 값이 이전 최대이면 조건을 적은 것이다. 이전에 그 방향의 경계가 없었으면 그쪽은 따지지
        않는다(이전 조건이 최대 120분뿐이어도 "60~120분짜리"는 그 조건을 적은 범위다). 이전 경계와 값이 다른
        쪽이 있으면("1~3시간 분량의", 이전 최대 120분) 조건이 아니다.
      · 뜻이 갈리는 범위("60~120분 사이의", 뒤따르는 말이 없는 범위)는 작은 값이 이전 최소이고 큰 값이 이전
        최대일 때만 조건을 적은 것으로 본다(같은 표현만 지운다, 공통 스키마 5.1절).
      이전 조건을 적은 범위에서 한쪽이라도 없어졌으면, 각 값은 **같은 방향의** 남은 경계와 같을 때만 남는다.
      작은 값만 남으면 "60분 이상", 큰 값만 남으면 "120분 이내"로 바꾸고, 둘 다 남지 않으면 범위를 지운다.
      남은 경계와 값이 다른 쪽(최종 수정이 바꾼 경계 포함)이나 반대 방향의 경계와 값만 같은 쪽은 남기지 않는다.
      문장에 없던 값이나 방향의 표현을 새로 만들지 않는다.
    `left`는 남은 경계({"min": 값 또는 None, "max": 값 또는 None}), `before`는 이 요청 전에 있던 값({"min": 집합,
    "max": 집합})이다.
    """

    was = before or {"min": gone_min, "max": gone_max}

    def drop(match: re.Match) -> str:
        if match["range"]:
            unit = {"시간": 60, "분": 1}
            low_unit = match["au"] or match["bu"]
            low = int(match["a"]) * unit[low_unit]
            high = int(match["b"]) * unit[match["bu"]]
            if low not in gone_min and high not in gone_max:
                return match.group(0)  # 이번 문장이 없앤 값이 아니다
            word, tail = match["rw"], match["tail"]
            if word == "사이" and tail not in ("", "의"):
                return match.group(0)  # 사건의 시간("사이에 벌어지는", "사이를 오가는")
            # 작품의 길이를 말한 범위는 이전에 경계가 없던 쪽을 따지지 않는다. 뜻이 갈리는 범위는 양쪽 다 본다
            loose = word is not None and word != "사이"
            written = all(
                value in was[side] or (loose and not was[side]) for side, value in (("min", low), ("max", high))
            )
            if not written:
                return match.group(0)  # 이전 조건을 적은 범위가 아니다
            low_stays, high_stays = low == left.get("min"), high == left.get("max")
            if low_stays and not high_stays:
                return f" {match['a']}{low_unit} 이상{match['tail']} "
            if high_stays and not low_stays:
                return f" {match['b']}{match['bu']} 이내{match['tail']} "
            return " "
        value = _minutes(match)
        if match["max"]:
            gone = value in gone_max
        elif match["min"]:
            gone = value in gone_min
        else:
            gone = value in (gone_min | gone_max) and value not in (left.get("min"), left.get("max"))
        return " " if gone else match.group(0)

    return " ".join(RUNTIME_EXPRESSION.sub(drop, semantic).split())


def gone_expressions(
    request: RagRequest, marks: revise.Marks, revised: revise.Revised, effective: dict, labels: dict
) -> tuple[list[str], list[str], dict]:
    """(문장에서 지울 이름, 남아 있어 지우면 안 되는 이름, 없어진 시간 값). 최종 병합 **뒤**의 조건으로 정한다.

    이번 문장이 풀거나 바꾼 값 가운데 최종 조건에 실제로 남지 않은 것만 지운다(계약 5.1절 "같은 표현만").
    - 이름: 필터에서 푼 작품·인물·장르 이름과, 화면에서 고른 장르에서 풀려 최종 공개 장르에 없는 이름. 다른 조건이나
      최종 공개 장르(최종 수정이 다시 정한 장르 포함)에 남은 이름은 지우지 않는다.
    - 시간: 이번 문장이 풀거나 바꾼 경계에서, 바꾸기 전에 있던 값(이전 필터·이전 공개 조건·이번 화면 선택) 가운데
      최종 조건의 그 경계에 남지 않은 값. 경계별로 따로 모은다.
    """
    previous = request.previousInterpretation
    assert previous is not None
    released = revised.changes.get("released", {})
    genre_labels = labels.get("genres", {})
    final_genres = [genre_labels.get(genre_id) for genre_id in effective.get("genreIds") or []]
    remaining = [name for key in REMAINING_WORDS for name in revised.conditions.get(key, [])]
    remaining += [name for name in final_genres if name]
    selected = selected_names(request, labels)
    wanted, whole = selected_release(marks, released)
    names = [name for key in RELEASED_WORDS for name in released.get(key, [])]
    names += [name for name in selected if whole or name in wanted]
    names = [name for name in dict.fromkeys(names) if name not in remaining]

    screen = request.conditions.model_dump(exclude_unset=True)
    filters = previous.filters.model_dump(exclude_unset=True)
    lower = previous.effectiveConditions.model_dump(exclude_unset=True)
    left = {side: effective.get(public) for (_, public), side in zip(RUNTIME_PAIRS, ("min", "max"), strict=True)}
    gone = {"min": set(), "max": set(), "left": left, "before": {"min": set(), "max": set()}}
    for (camel, public), snake, side in zip(RUNTIME_PAIRS, revise.RUNTIME_FIELDS, ("min", "max"), strict=True):
        before = {filters.get(camel), lower.get(public), screen.get(public)} - {None}
        gone["before"][side] = before
        if snake not in released and snake not in revised.explicit:
            continue  # 이번 문장이 건드리지 않은 경계
        gone[side] = before - {effective.get(public)}
    return names, remaining, gone


def with_dropped_titles(
    gone: tuple[list[str], list[str], dict], revised: revise.Revised
) -> tuple[list[str], list[str], dict]:
    """이어 가지 않아 푼 기준 작품의 제목은 제목 제외에 남아 있어도 검색 문장에서 지운다(이슈 #125).

    제목 제외는 그 작품이 다시 추천되지 않게 남긴 것이다(`without_subject`). 검색 문장에 제목이 남으면 풀린 기준 작품과
    비슷한 작품을 계속 찾는다. 모델이 검색 문장을 새로 쓰지 않고 이전 문장이 이어지는 요청('같은 조건 다시')에서 생긴다.
    """
    names, remaining, runtime = gone
    titles = list(revised.changes.get("released", {}).get("referenceTitles") or [])
    kept = [name for name in remaining if name not in titles]
    return list(dict.fromkeys([*names, *titles])), kept, runtime


def _semantic(
    said: str,
    revised: revise.Revised,
    previous: Interpretation,
    restart: bool,
    intent: str,
    gone: tuple[list[str], list[str], dict],
) -> str:
    """이 요청 뒤에 유지할 검색 문장. 모델이 쓴 문장(`said`)을 쓰되, 아래는 코드가 정한다.

    - 푼 조건의 표현은 문장에서도 지운다(`gone_expressions`가 정한 이름·시간 값, 회차 표현).
    - 모델이 비웠으면 이전 문장을 같은 방식으로 정리해 쓴다(이전 문장의 나머지는 유지한다). 새로 시작은 제외.
    - 그래도 비어 있으면 검색하는 요청만 기본 문장을 쓴다(되묻기·서비스 밖은 비워 둔다).
    """
    names, remaining, runtime = gone

    def tidy(sentence: str) -> str:
        if names:
            sentence = base.strip_titles(sentence, names, remaining)
        if "scopeNote" in revised.changes.get("released", {}):
            sentence = base.strip_episode(sentence)
        if runtime["min"] or runtime["max"]:
            sentence = strip_runtime(sentence, runtime["min"], runtime["max"], runtime["left"], runtime["before"])
        return sentence

    semantic = tidy(said)
    if not semantic and not restart:
        semantic = tidy(previous.semanticQuery)
    if not semantic and intent in ("recommend", "refine"):
        semantic = base.DEFAULT_SEMANTIC
    return semantic


def _names_exclusions(raw: object) -> bool:
    """모델 응답의 set·release에 제외 칸 이름이 있는가(스위치가 꺼진 요청에서는 형식 오류)."""
    if not isinstance(raw, dict):
        return False
    items = [item for part in ("set", "release") if isinstance(raw.get(part), list) for item in raw[part]]
    return any(isinstance(item, dict) and item.get("field") in revise.EXCLUSION_FIELDS for item in items)


def interpreted(
    request: RagRequest,
    raw: dict,
    metrics: dict | None,
    track: dict,
    labels: dict,
    rules: dict | None = None,
    with_exclusions: bool = False,
    plot: bool = False,
    after_find: bool = False,
    subject: str | None = None,
) -> base.Interpreted:
    """`subject`는 이어 가는지 묻는 호출의 답이다(keep·drop). 묻지 않았거나 답을 받지 못했으면 None이다."""
    previous = request.previousInterpretation
    assert previous is not None
    if not with_exclusions and _names_exclusions(raw):
        raise SearchError(502, "AI_UPSTREAM_ERROR")  # 스위치가 꺼져 있으면 제외 칸 이름은 응답 형식에 없다
    # 형식 오류는 여기서 먼저 502. 근거 없는 해제를 버린 뒤 세부 의도 이름을 남은 표시에 맞춘다.
    # 제외 칸(이슈 #90)도 다른 칸과 같은 표시로 파싱·검사·적용한다(L-267)
    parsed = revise.parse_wire(raw)
    first = parsed
    if request.previousChangeNotApplied:
        # 직전 변경이 적용되지 않은 요청: 옮겨 온 인용문 안에만 근거가 있는 해제는 사용자의 요청이 아니다.
        # 그 해제만 버리고 나머지를 적용한다(근거 구절이 문장에 아예 없는 해제와 달리 변경 전체를 보류하지 않는다).
        # 다른 후속 요청의 동작은 그대로다
        parsed = own_words(parsed, request.query or "")
    checked = quoted(parsed, request.query)
    # 근거 구절이 문장에 없어 버린 해제가 있다(제외 칸 해제 포함, 리뷰 F-97-001)
    unquoted = len(checked.releases) != len(parsed.releases)
    if request.previousChangeNotApplied:
        dropped = len(checked.releases) != len(first.releases)  # 근거가 없거나 인용문 안이라 버린 해제가 있다
        checked = ignore_absent_exclusions(checked, previous_flat(previous), dropped=dropped)
    # 이전 조건의 인물·기준 작품을 이번 말이 이어 가지 않는다는 답이면 그 둘만 푼다(답이 없으면 아무것도 하지 않는다)
    before_subject = checked
    checked = without_subject(checked, subject, previous_flat(previous))
    subject_dropped = checked is not before_subject
    marks, revised = apply_marks(request, settle(checked), labels)
    if plot and marks.detail_intent == "title_search" and not revised.mark_errors:
        # 줄거리 찾기(5.2절): 다른 작품을 새로 찾는 말은 새 요청처럼 이번 문장의 조건만으로 시작한다. 조건 계산에만
        # 새 요청 표시를 쓰고, 세부 의도·intent는 모델이 쓴 그대로 둔다
        fresh = copy.copy(marks)
        fresh.detail_intent, fresh.intent = "new", "recommend"
        _, revised = apply_marks(request, fresh, labels)
    if (
        plot
        and after_find
        and base.after_find(raw) == "recommend"
        and marks.intent in ("recommend", "refine")
        and marks.detail_intent in LEAVES_FIND
    ):
        # 줄거리 찾기 뒤에 추천을 받으려는 말(5.2절 "새 요청", L-307): 모델이 조건 변경이나 다시 보여 주기로 표시했어도
        # 새 요청으로 처리한다. 이전 찾기의 조건·검색 문장을 잇지 않고 이번 문장이 말한 조건만 쓴다. 모델이 이 칸에
        # 답하면서 intent를 recommend로 쓰고 세부 의도는 다시 보여 주기로 두는 일이 있어(12/14 확인) 원래 표시의
        # 오류는 보지 않는다. 새 요청으로 다시 적용한 표시에 오류가 있으면 찾기에 둔다(지금 동작)
        fresh = copy.copy(marks)
        fresh.detail_intent, fresh.intent = "new", "recommend"
        _, again = apply_marks(request, fresh, labels)
        if not again.mark_errors:
            marks, revised = fresh, again
    held = bool(revised.mark_errors)  # 표시 오류: 이번 변경 전체를 보류한다(조건·출처·검색 문장·명시 판정 모두)
    # 조건을 바꾸지 않는 요청(같은 조건 다시·동의, 같은 값을 다시 말한 것 포함): 이전 필터와 문장을 그대로 둔다.
    # 같은 이름을 replace로 다시 말했다고 이름 없는 이전 값이 사라지면 안 된다
    unchanged = held or (marks.detail_intent in KEEPS_PREVIOUS and revised.outcome == "no_change")
    intent = marks.intent
    if marks.detail_intent in NON_SEARCH_DETAILS and intent not in revise.OUTER[marks.detail_intent]:
        # 검색하지 않는 세부 의도(서비스 밖·작품 찾기·되묻기)인데 intent가 어긋나면 검색하지 않는 쪽을 따른다.
        # 모델의 intent를 따라가면 표시 오류가 검색으로 이어진다
        intent = revise.OUTER[marks.detail_intent][0]
    elif held and intent in ("recommend", "refine"):
        intent = "refine"  # 보류한 요청은 이전 조건을 그대로 이어가는 요청이다(새로 시작이라는 표시도 보류된다)
    restart = marks.detail_intent in ("new", "restart") and not held
    if plot and intent == "title_search" and not held:
        # 줄거리 찾기(5.2절): 작품을 새로 찾는 말은 이전 조건·검색 문장을 잇지 않는다. 이전 문장을 이어 쓰면 제목만
        # 말한 요청(모델이 검색 문장을 비움)이 이전 추천 문장으로 찾기에 들어간다
        restart = True
    if marks.detail_intent == "agree_unclear" and revised.outcome == "no_change":
        # 문맥이 없는 동의는 되묻는다. 직전 안내가 있으면 이전 조건을 유지한 refine으로 안내를 이어간다(5.1절)
        intent = "refine" if request.previousConditionNoticeCode else "clarify"
    track["intent"] = intent
    extras = {
        "detail_intent": marks.detail_intent,
        "mark_errors": list(revised.mark_errors),
        "explicit": frozenset(),  # 최종 필터가 정해진 뒤 아래에서 채운다
        "outer_intent": intent,
        "prompt_version": prompt_version(request, with_exclusions, plot, after_find),
        "find_by": base.find_by(raw),
        "after_find": base.after_find(raw),
        "previous_subject": subject,
    }
    # 직전 변경이 적용되지 않은 요청에서, 근거가 없어 버린 해제가 있으면 남은 표시만 적용하지 않는다. 일반 후속
    # 요청은 그 해제만 버리고 나머지를 적용하지만, 여기서는 요청의 일부만 적용되면 무엇이 적용됐는지 알 수 없다.
    # 새로 시작은 이전 조건을 버리는 말이라 버려진 해제가 결과를 바꾸지 않는다
    partial = unquoted and marks.detail_intent not in ("new", "restart")
    undecided = revised.outcome == "held" or partial
    if request.previousChangeNotApplied and undecided and intent in ("recommend", "refine", "clarify"):
        # 직전 변경이 적용되지 않은 요청에서 이번 변경을 보류했다: 짧은 동의, 대상을 가리키기만 한 해제, 지금 조건에
        # 없는 대상의 해제, 서로 어긋난 표시, 근거 없는 해제. 조건을 풀거나 바꾸지 않고 대상 불명 안내로 끝낸다.
        # 상한 검사보다 먼저이고 되묻기여도 이 안내가 먼저다(5.1절). 해석은 요청의 이전 해석 그대로다
        notice = base._change_notice(request, metrics, condition_notice.TARGET_UNSPECIFIED)
        notice.changes = dict(revised.changes) if revised.outcome == "held" else {"held": {"all": True}}
        for name, value in extras.items():
            setattr(notice, name, value)
        return notice
    zero_ok = frozenset(name for name in revise.RUNTIME_FIELDS if revised.conditions.get(name) == 0)
    # 모델이 쓴 문장의 형식(길이 상한 등)은 쓰지 않을 문장이어도 여기서 검사한다(자르거나 넘기지 않고 502)
    _, cleaned, said, question = base.clean(
        _raw_from_flat(revised.conditions, intent, marks.semantic_query, marks.clarify_question), zero_ok
    )
    left_find = plot and after_find and restart and intent in ("recommend", "refine")
    if left_find and (not said or _letters(said) == _letters(previous.semanticQuery)):
        # 찾기를 떠나 일반 추천으로 돌아가는데 모델이 이전 줄거리를 검색 문장으로 그대로 썼거나 비웠다. 그대로
        # 추천하면 찾던 작품과 비슷한 것만 나오므로 이번 사용자 문장을 검색 문장으로 쓴다(L-307 ②). 모델이 스스로
        # 새 요청이라고 표시한 요청도 같다(12/14 처음 보는 문항에서 새 요청인데 이전 줄거리를 그대로 쓴 답이 있었다)
        said = (request.query or "").strip()
    runtime = {camel for camel, _ in RUNTIME_PAIRS}  # 시간 경계는 combine이 층으로 정한다
    kept = {key: value for key, value in previous.filters.model_dump(exclude_unset=True).items() if key not in runtime}
    if restart:
        filters = {key: value for key, value in cleaned.items() if key not in runtime}
    else:
        filters = kept if unchanged else carry_filters(kept, cleaned, revised, marks)
    before_filters = previous.filters.model_dump(exclude_unset=True)
    # 겹침 정리와 빈 칸 생략(5.1절 처리 순서 ②). 새로 시작한 요청은 이전 조건이 없는 것으로 본다.
    # 제외 칸을 보는 프롬프트면 이전 제외는 모델의 해제 표시로만 풀린다(`revise`). 남은 겹침은 제외가 이긴다
    filters = exclusions.resolve(filters, {} if restart else before_filters, model_sees_exclusions=with_exclusions)
    confirmed = final_genre_numbers(request, rules)
    filters, effective, sources, ignored = combine(
        request, filters, cleaned, revised, None if held else marks, restart, labels, confirmed
    )
    if not held:
        # 값 전체를 바꾸는 표시는 이름으로 보면 같아도 이름 없는 이전 번호를 버린다(`carry_filters`). 그 번호가
        # 최종 필터에서 실제로 빠졌으면 이번 문장이 정한 조건이다. 작품 종류가 바뀌어 번호가 다시 매겨진 것이나
        # 순서만 다른 것은 같은 장르다
        before = previous.filters.model_dump(exclude_unset=True)
        dropped = {
            snake
            for camel, snake in GENRE_KEYS
            if snake in revised.replaced and set(_unnamed_ids(before.get(camel) or [])) - set(filters.get(camel) or [])
        }
        extras["explicit"] = frozenset(revised.explicit | dropped)
    if unchanged:
        semantic = previous.semanticQuery or (base.DEFAULT_SEMANTIC if intent in ("recommend", "refine") else "")
    else:
        # 문장 정리는 최종 병합 뒤에 한다. 병합 전에 정하면 최종 수정이 남긴 값의 표현까지 지운다
        nothing = ([], [], {"min": set(), "max": set(), "left": {}, "before": {"min": set(), "max": set()}})
        gone = nothing if restart else gone_expressions(request, marks, revised, effective, labels)
        if subject_dropped:
            gone = with_dropped_titles(gone, revised)
        semantic = _semantic(said, revised, previous, restart, intent, gone)
    state = {
        "schemaVersion": "interpretation-v1",
        "intent": intent,
        "filters": filters,
        "semanticQuery": semantic,
        "effectiveConditions": effective,
        "conditionSources": sources,
    }
    _validate(state)
    changes = dict(revised.changes)
    if not held:
        # 화면에서 고른 장르의 해제 기록은 최종 공개 장르에서 실제로 빠진 것만 남긴다. 풀라는 표시가 있었든 문장의
        # 제외가 밀어냈든 기준은 같다(최종 수정이 다시 정해 남은 장르는 풀린 것이 아니다)
        left = set(effective.get("genreIds") or [])
        names_of = labels.get("genres", {})
        asked = {*changes.get("released", {}).get(SELECTED, []), *excluded_names(marks, revised)}
        if selected_release(marks, changes.get("released", {}))[1]:
            asked |= set(names_of.values())  # 장르 조건 전체를 풀면 화면에서 고른 장르도 모두 풀 대상이다
        gone = [names_of[i] for i in selected_ids(request) if i not in left and names_of.get(i) in asked]
        released_now = {key: value for key, value in changes.get("released", {}).items() if key != SELECTED}
        if gone:
            released_now[SELECTED] = list(dict.fromkeys(gone))
        if released_now:
            changes["released"] = released_now
        else:
            changes.pop("released", None)
        record_exclusions(changes, {} if restart else before_filters, filters)
    if marks.detail_intent == "change" and not changes and not held and semantic != previous.semanticQuery:
        changes["added"] = {"semanticQuery": semantic}  # 조건 변화 없이 검색 문장만 바뀐 변경(평가 기록용)
    return base.Interpreted(state, question, ignored, metrics, changes=changes, **extras)


def _validate(state: dict) -> None:
    try:
        Interpretation.model_validate(state)
    except ValueError:
        if base.exceeds_limits(state) and base.only_limits_fail(state):
            # 저장된 값과 새 값을 합쳐 목록·해석 크기 상한을 넘었다. 새 값을 버리고 이어가지 않는다
            raise base.LimitExceeded() from None
        raise SearchError(502, "AI_UPSTREAM_ERROR") from None


def mapping_rules(app: FastAPI, settings: Settings, request: RagRequest) -> dict | None:
    """검색이 쓰는 매핑(준비 점검이 고정한 스냅샷이 먼저). 최종 수정에 장르가 있는 요청에서만 읽는다.

    읽지 못하면 None이다. 해석 단계는 매핑 때문에 새로 실패하지 않는다(검색 단계가 판정한다).
    """
    if not request.finalOverrides.model_dump(exclude_unset=True).get("genreIds"):
        return None
    pinned = getattr(app.state, "mapping_rules", None)
    if pinned is not None:
        return pinned
    try:
        return load_rules(settings)
    except SearchError:
        return None


async def interpret(
    app: FastAPI,
    settings: Settings,
    request: RagRequest,
    labels: dict,
    deadline: datetime,
    after_find: bool = False,
) -> base.Interpreted:
    with_exclusions = settings.exclusion_filters_enabled
    plot = settings.plot_search_enabled
    after_find = after_find and with_exclusions and plot  # 입력의 한 줄은 `after_find` 칸이 있는 형식에서만 쓴다
    # 이어 가는지 묻는 호출은 해석 호출과 함께 보낸다(응답 시간을 늘리지 않는다). 해석이 실패하면 거둔다
    check = (
        asyncio.create_task(subject_check(app, settings, request, deadline))
        if asks_subject(request, with_exclusions, plot, after_find)
        else None
    )
    try:
        raw, metrics = await generate_json(
            app,
            settings,
            system(
                situations(request, labels), bool(request.previousChangeNotApplied), with_exclusions, plot, after_find
            ),
            user_input(request, labels, with_exclusions, after_find),
            response_schema(with_exclusions, plot, after_find),
            deadline,
            label=("interpret", prompt_version(request, with_exclusions, plot, after_find)),
            trace_output=True,
        )
        # 해석이 답을 쓰지 않을 요청(새 요청·되묻기·서비스 밖 등)으로 읽었으면 기다리지 않는다
        waited = check if uses_subject_answer(raw) else None
        subject, check_metrics = await subject_answer(waited, deadline)
    finally:
        # 해석이 실패했거나, 답이 늦었거나, 기다리는 중에 요청이 취소됐거나: 어느 길로 나가도 보조 호출을 남기지 않는다
        await discard(check)
    metrics = with_check_tokens(metrics, check_metrics)
    track = {"intent": None}  # 상한을 잰 시점의 최종 intent
    try:
        return interpreted(
            request,
            raw,
            metrics,
            track,
            labels,
            mapping_rules(app, settings, request),
            with_exclusions,
            plot,
            after_find,
            subject,
        )
    except base.LimitExceeded:
        if base._limit_notice_allowed(settings, request, track["intent"]):
            notice = base._change_notice(request, metrics, condition_notice.LIMIT_EXCEEDED)
            notice.outer_intent = track["intent"]
            notice.prompt_version = prompt_version(request, with_exclusions, plot, after_find)
            return notice
        raise  # 그 밖의 상한 초과는 값을 자르거나 검색하지 않고 검색 전 502(5.1절)
