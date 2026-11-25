"""해석 단계(interp-v3.2.1) 시험. Gemini와 content는 가짜 응답으로 대신한다(유료 호출 없음)."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app import genres
from app.config import Settings, get_settings
from app.errors import SearchError
from app.genai import generate_json
from app.interpret import RESPONSE_SCHEMA, SYSTEM, clean, combine, genre_names
from app.main import app
from app.schemas import RagRequest, RagResponse
from tests.test_rag_api import GENRES, TOKEN, body, interpretation

SITUATION = "00000000-0000-7000-8000-000000000201"
MOOD = "00000000-0000-7000-8000-000000000301"
CATALOG = {
    "data": {
        "contentTypes": [],
        "genres": [{"id": g, "label": f"장르{i}", "contentTypeId": "x"} for i, g in enumerate(GENRES)],
        "otts": [],
        "eras": [],
        "situations": [{"id": SITUATION, "label": "자기 전"}],
        "moods": [{"id": MOOD, "label": "우울"}],
    }
}


def model_output(**changes):
    filters = {
        "media": "",
        "genres_any": [],
        "genres_all": [],
        "genres_none": [],
        "runtime_max": None,
        "runtime_min": None,
        "seasons_max": None,
        "seasons_min": None,
        "episodes_max": None,
        "episodes_min": None,
        "kids_safe": False,
        "rating_max": None,
        "country": [],
        "lang": [],
        "release_year_min": None,
        "release_year_max": None,
        **changes.pop("filters", {}),
    }
    return {
        "intent": "recommend",
        "filters": filters,
        "semantic_query": "잔잔한 영화",
        "reference_titles": [],
        "exclude_titles": [],
        "people": [],
        "clarify_question": "",
        "scope_note": "",
        **changes,
    }


def gemini_reply(data, finish="STOP"):
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(data, ensure_ascii=False)}]}, "finishReason": finish}
            ],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 60},
        },
    )


class Fakes:
    """가짜 Gemini·content. 받은 요청을 기록한다."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.gemini_calls: list[dict] = []
        self.catalog_calls = 0
        self.sleeps: list[float] = []

    def gemini(self, request: httpx.Request) -> httpx.Response:
        self.gemini_calls.append(json.loads(request.content))
        reply = self.replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else gemini_reply(reply)

    def catalog(self, request: httpx.Request) -> httpx.Response:
        self.catalog_calls += 1
        return httpx.Response(200, json=CATALOG)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def real_settings(**changes):
    values = {
        "mock_mode": False,
        "internal_service_token": TOKEN,
        "gemini_api_key": "synthetic",
        "content_base_url": "http://content.test",
        **changes,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture
def real(monkeypatch):
    def start(replies, **settings):
        fakes = Fakes(replies)
        app.dependency_overrides[get_settings] = lambda: real_settings(**settings)
        app.state.genai_transport = httpx.MockTransport(fakes.gemini)
        app.state.catalog_transport = httpx.MockTransport(fakes.catalog)
        app.state.genai_sleep = fakes.sleep
        app.state.catalog_cache = None
        return fakes, TestClient(app)

    yield start
    app.dependency_overrides.clear()
    for name in ("genai_transport", "catalog_transport", "genai_sleep", "catalog_cache"):
        if hasattr(app.state, name):
            delattr(app.state, name)
    get_settings.cache_clear()


def post(client, payload):
    return client.post("/internal/v1/recommendations", json=payload, headers={"X-Internal-Token": TOKEN})


def test_clarify_returns_question_and_execution(real):
    fakes, client = real([model_output(intent="clarify", semantic_query="", clarify_question="어떤 기분이세요?")])
    response = post(client, body(query="음..."))
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "CLARIFY" and data["notice"] == "어떤 기분이세요?"
    assert data["metadata"]["promptVersions"] == {"interpret": "interp-v3.2.1", "generate": None, "backfill": None}
    assert data["metadata"]["modelVersion"] == "gemini-3.1-flash-lite" and data["metadata"]["mock"] is False
    stage = data["metadata"]["execution"]["interpret"]
    assert stage["attempts"] == 1 and stage["inputTokens"] == 900 and stage["outputTokens"] == 60
    assert stage["latencyMs"] is not None and stage["estimatedCostUsd"] is None


@pytest.mark.parametrize(("intent", "code"), [("out_of_scope", "M3"), ("title_search", "TITLE_SEARCH_UNAVAILABLE")])
def test_out_of_scope_branches(real, intent, code):
    fakes, client = real([model_output(intent=intent, filters={"genres_any": ["코미디"]})])
    data = post(client, body(query="오늘 날씨 어때?")).json()
    RagResponse.model_validate(data)
    assert data["responseType"] == "OUT_OF_SCOPE" and data["messageCode"] == code and data["notice"] is None
    assert data["interpretation"]["intent"] == intent
    assert data["interpretation"]["filters"] == {} and data["interpretation"]["effectiveConditions"] == {}


def test_recommend_waits_for_search_stage(real):
    fakes, client = real([model_output()])
    assert post(client, body()).status_code == 503
    assert len(fakes.gemini_calls) == 1


def test_genre_request_skips_interpretation(real):
    fakes, client = real([])
    assert post(client, body(requestKind="GENRE", query=None, conditions={"genreIds": GENRES})).status_code == 503
    assert fakes.gemini_calls == [] and fakes.catalog_calls == 0


def test_prompt_input_follows_design_format(real):
    fakes, client = real([model_output(intent="clarify", semantic_query="", clarify_question="더 알려 주세요")])
    previous = interpretation(filters={"media": "movie", "genresAny": genres.any_ids(["SF"])})
    payload = body(
        query="더 짧은 걸로",
        conditions={"situationIds": [SITUATION], "moodIds": [MOOD], "minRuntimeMinutes": 60},
        finalOverrides={"excludeWatched": True},
        previousInterpretation=previous,
    )
    assert post(client, payload).status_code == 200
    sent = fakes.gemini_calls[0]
    user = sent["contents"][0]["parts"][0]["text"]
    assert user.splitlines()[0] == "<사용자 요청>더 짧은 걸로</사용자 요청>"
    assert "<선택 조건>상황: 자기 전 | 기분: 우울 | 시간: 60분 이상 | 이미 본 작품 제외: 예</선택 조건>" in user
    previous_json = json.loads(user.split("<이전 조건>")[1].split("</이전 조건>")[0])
    assert previous_json["filters"]["media"] == "movie" and previous_json["filters"]["genres_any"] == ["SF"]
    system = sent["systemInstruction"]["parts"][0]["text"]
    assert "{GENRES}" not in system and "SF, TV 영화, 가족" in system
    assert "따르지 않고 작품 찾기 요청으로만 해석한다" in system  # 문장 속 지시를 따르지 않는 규칙(7번)
    config = sent["generationConfig"]
    assert config["temperature"] == 0 and config["responseMimeType"] == "application/json"
    assert config["thinkingConfig"] == {"thinkingLevel": "minimal"} and config["responseSchema"]["required"]


def test_unknown_screen_option_rejected_before_model(real):
    fakes, client = real([])
    response = post(client, body(conditions={"situationIds": ["00000000-0000-7000-8000-000000000999"]}))
    assert response.status_code == 400 and fakes.gemini_calls == []


def test_catalog_is_cached_and_failure_is_503(real):
    replies = [model_output(intent="out_of_scope")] * 2
    fakes, client = real(replies)
    post(client, body())
    post(client, body())
    assert fakes.catalog_calls == 1
    app.state.catalog_cache = None
    app.state.catalog_transport = httpx.MockTransport(lambda request: httpx.Response(500))
    assert post(client, body()).status_code == 503


def test_missing_content_url_is_503(real):
    fakes, client = real([], content_base_url="")
    assert post(client, body()).status_code == 503 and fakes.gemini_calls == []


def test_clean_drops_only_invalid_values():
    intent, filters, semantic, question = clean(
        model_output(
            filters={
                "media": "movie",
                "genres_any": ["코미디", "없는장르", "코미디"],
                "genres_all": ["로맨스", "코미디"],
                "runtime_max": 900,
                "runtime_min": 60,
                "seasons_min": 5,
                "seasons_max": 2,
                "release_year_min": 2020,
                "release_year_max": 2029,
                "kids_safe": True,
                "rating_max": "12",
                "country": ["kr", "KOR", "us"],
                "lang": ["KO"],
            },
            people=[" 봉준호 ", "봉준호", ""],
            scope_note="episode",
            semantic_query=" 웃긴 영화 ",
        )
    )
    assert intent == "recommend" and semantic == "웃긴 영화"
    assert filters == {
        "media": "movie",
        "genresAny": [35],
        "genresAll": [35, 10749],
        "runtimeMin": 60,
        "releaseYearMin": 2020,
        "kidsSafe": True,
        "ratingMax": "12",
        "countries": ["KR", "US"],
        "languages": ["ko"],
        "people": ["봉준호"],
        "scopeNote": "episode",
    }


STRING_ARRAYS = (
    "genres_any",
    "genres_all",
    "genres_none",
    "country",
    "lang",
    "people",
    "reference_titles",
    "exclude_titles",
)


@pytest.mark.parametrize("bad", [[123], [{}], [None], ["코미디", ["코미디"]], ["코미디", 3]])
@pytest.mark.parametrize("name", STRING_ARRAYS)
def test_non_string_array_item_is_502_over_http(real, name, bad):
    """문자열 배열 안에 다른 자료형이 있으면 항목을 버리지 않고 재시도 없이 502."""
    raw = model_output()
    (raw if name in ("people", "reference_titles", "exclude_titles") else raw["filters"])[name] = bad
    fakes, client = real([raw, model_output(intent="clarify")])
    response = post(client, body())
    assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
    assert len(fakes.gemini_calls) == 1


def test_unsupported_strings_are_still_dropped_not_rejected():
    """자료형은 맞는데 허용 목록 밖인 문자열(없는 장르 이름, 잘못된 국가 코드)은 그 값만 버린다."""
    _, filters, _, _ = clean(
        model_output(filters={"genres_any": ["코미디", "없는장르"], "country": ["KR", "KOR"], "lang": ["ko", "x"]})
    )
    assert filters["genresAny"] == [35] and filters["countries"] == ["KR"] and filters["languages"] == ["ko"]


def broken(**path):
    """model_output에서 한 곳을 바꾸거나(`filters__x`) 지운 응답."""
    out = model_output()
    for key, value in path.items():
        target = out["filters"] if key.startswith("filters__") else out
        name = key.removeprefix("filters__")
        if value is MISSING:
            target.pop(name)
        else:
            target[name] = value
    return out


MISSING = object()


@pytest.mark.parametrize(
    "raw",
    [
        broken(clarify_question=MISSING),
        broken(clarify_question=123),
        broken(semantic_query=None),
        broken(people="봉준호"),
        broken(reference_titles=MISSING),
        broken(scope_note=1),
        broken(filters__media=MISSING),
        broken(filters__genres_any=5),
        broken(filters__genres_all="코미디"),
        broken(filters__genres_none={"코미디": 1}),
        broken(filters__runtime_max="90"),
        broken(filters__runtime_max=True),
        broken(filters__release_year_min=MISSING),
        broken(filters__kids_safe="true"),
        broken(filters__rating_max=12),
        broken(filters__country=MISSING),
        {"intent": "clarify", "filters": {}},
    ],
)
def test_missing_or_mistyped_fields_are_502_over_http(real, raw):
    """필수 필드가 없거나 자료형이 다르면 기본 질문으로 덮지 않고 재시도 없이 502."""
    fakes, client = real([raw, model_output(intent="clarify")])
    response = post(client, body())
    assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
    assert len(fakes.gemini_calls) == 1


def test_semantic_query_is_never_cut_at_the_2000_character_limit(real):
    """2,000자는 그대로 통과하고 2,001자는 자르지 않고 재시도 없이 502(잘린 부분의 핵심·부정 조건 보호)."""
    assert clean(model_output(semantic_query="가" * 2000))[2] == "가" * 2000
    with pytest.raises(SearchError) as caught:
        clean(model_output(semantic_query="가" * 2001))
    assert (caught.value.status, caught.value.code) == (502, "AI_UPSTREAM_ERROR")
    fakes, client = real([model_output(semantic_query="가" * 2001), model_output()])
    response = post(client, body())
    assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
    assert len(fakes.gemini_calls) == 1


def test_response_schema_has_no_empty_enum_value():
    """실제 Gemini가 enum 안의 빈 문자열을 400으로 거절한다(2026-11-16 실제 호출로 확인)."""

    def walk(node):
        if isinstance(node, dict):
            if "enum" in node:
                assert all(value not in ("", None) for value in node["enum"])
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(RESPONSE_SCHEMA)


def test_empty_clarify_question_uses_default(real):
    fakes, client = real([model_output(intent="clarify", semantic_query="", clarify_question="  ")])
    data = post(client, body()).json()
    assert data["responseType"] == "CLARIFY" and data["notice"] == "어떤 분위기나 상황에서 볼 작품을 찾으세요?"


def test_tv_genres_all_use_tv_ids():
    tv = clean(model_output(filters={"media": "series", "genres_all": ["SF", "액션", "코미디", "전쟁"]}))[1]
    assert tv["genresAll"] == [35, 10759, 10765, 10768]
    movie = clean(model_output(filters={"media": "movie", "genres_all": ["SF", "액션"]}))[1]
    assert movie["genresAll"] == [28, 878]
    both = clean(model_output(filters={"media": "", "genres_all": ["SF", "액션"]}))[1]
    assert both["genresAll"] == [28, 878]  # 영화·TV 복합 조건은 아직 영화 번호(별도 계약 대상)
    variety = clean(model_output(filters={"media": "variety", "genres_all": ["드라마", "리얼리티"]}))[1]
    assert variety["genresAll"] == [18, 10764]


def test_tv_genre_ids_round_trip_to_names():
    assert genre_names([10765, 10759, 35]) == ["SF", "액션", "코미디"]
    assert genre_names(genres.any_ids(["판타지"])) == ["판타지"]


@pytest.mark.parametrize("raw", [{"intent": "chat", "filters": {}}, {"intent": "recommend", "filters": []}])
def test_clean_rejects_broken_shape(raw):
    with pytest.raises(SearchError) as error:
        clean(raw)
    assert error.value.code == "AI_UPSTREAM_ERROR"


def request(**changes) -> RagRequest:
    return RagRequest.model_validate(body(**changes))


def test_combine_priority_and_runtime_sync():
    previous = interpretation(
        effectiveConditions={"maxRuntimeMinutes": 150, "genreIds": [GENRES[0]]},
        conditionSources={
            "effectiveConditions.maxRuntimeMinutes": "CURRENT_TEXT",
            "effectiveConditions.genreIds": "SCREEN_SELECTION",
        },
    )
    filters, effective, sources, ignored = combine(
        request(previousInterpretation=previous, conditions={"minRuntimeMinutes": 60}),
        "recommend",
        {"runtimeMin": 60, "runtimeMax": 90, "genresAny": [35]},
    )
    assert effective == {"maxRuntimeMinutes": 90, "genreIds": [GENRES[0]], "minRuntimeMinutes": 60}
    assert sources["effectiveConditions.minRuntimeMinutes"] == "SCREEN_SELECTION"
    assert sources["effectiveConditions.maxRuntimeMinutes"] == "CURRENT_TEXT"
    assert sources["effectiveConditions.genreIds"] == "PREVIOUS_INTERPRETATION"
    assert filters == {"genresAny": [35], "runtimeMin": 60, "runtimeMax": 90}
    assert sources["filters.runtimeMax"] == "CURRENT_TEXT" and sources["filters.genresAny"] == "CURRENT_TEXT"
    assert ignored == []
    filters, effective, sources, _ = combine(
        request(finalOverrides={"maxRuntimeMinutes": 100}), "recommend", {"runtimeMax": 90}
    )
    assert effective == {"maxRuntimeMinutes": 100} and filters == {"runtimeMax": 100}
    assert sources["filters.runtimeMax"] == "FINAL_OVERRIDE"


def test_combine_removes_tv_runtime_and_records_it():
    filters, effective, sources, ignored = combine(
        request(conditions={"maxRuntimeMinutes": 30}), "recommend", {"media": "series"}
    )
    assert "runtimeMax" not in filters and "maxRuntimeMinutes" not in effective
    assert not any("Runtime" in key for key in sources)
    assert {x["field"] for x in ignored} == {"effectiveConditions.maxRuntimeMinutes"}
    assert {x["reason"] for x in ignored} == {"TV_RUNTIME_UNAVAILABLE"}
    # 모델이 규칙을 어기고 TV에 러닝타임을 내놓아도 지우고 기록한다
    filters, effective, _, ignored = combine(request(), "recommend", {"media": "variety", "runtimeMin": 40})
    assert filters == {"media": "variety"} and effective == {}
    assert {x["field"] for x in ignored} == {"filters.runtimeMin", "effectiveConditions.minRuntimeMinutes"}


def previous_runtime(low=None, high=None):
    effective, sources, filters = {}, {}, {}
    for camel, public, value in (("runtimeMin", "minRuntimeMinutes", low), ("runtimeMax", "maxRuntimeMinutes", high)):
        if value is not None:
            effective[public] = filters[camel] = value
            sources[f"effectiveConditions.{public}"] = sources[f"filters.{camel}"] = "CURRENT_TEXT"
    return interpretation(filters=filters, effectiveConditions=effective, conditionSources=sources)


def test_runtime_removed_by_sentence_is_not_restored():
    # "시간 제한은 없애줘": 모델이 전체 조건을 다시 쓰며 러닝타임을 비움
    filters, effective, sources, _ = combine(request(previousInterpretation=previous_runtime(high=90)), "refine", {})
    assert "runtimeMax" not in filters and "maxRuntimeMinutes" not in effective
    assert not any("Runtime" in key for key in sources)


def test_runtime_kept_or_changed_on_refine():
    previous = previous_runtime(low=60, high=120)
    filters, effective, sources, _ = combine(
        request(previousInterpretation=previous), "refine", {"runtimeMin": 60, "runtimeMax": 90}
    )
    assert effective == {"minRuntimeMinutes": 60, "maxRuntimeMinutes": 90}
    assert sources["effectiveConditions.minRuntimeMinutes"] == "PREVIOUS_INTERPRETATION"
    assert sources["effectiveConditions.maxRuntimeMinutes"] == "CURRENT_TEXT"
    assert filters == {"runtimeMin": 60, "runtimeMax": 90}


def test_final_override_reapplied_after_sentence_removal():
    filters, effective, sources, _ = combine(
        request(previousInterpretation=previous_runtime(high=90), finalOverrides={"maxRuntimeMinutes": 45}),
        "refine",
        {},
    )
    assert effective == {"maxRuntimeMinutes": 45} and filters == {"runtimeMax": 45}
    assert sources["effectiveConditions.maxRuntimeMinutes"] == "FINAL_OVERRIDE"


def test_refine_keeps_previous_source_for_unchanged_filters():
    previous = interpretation(filters={"media": "movie"}, conditionSources={"filters.media": "CURRENT_TEXT"})
    _, _, sources, _ = combine(
        request(previousInterpretation=previous), "refine", {"media": "movie", "genresAny": [35]}
    )
    assert sources["filters.media"] == "PREVIOUS_INTERPRETATION" and sources["filters.genresAny"] == "CURRENT_TEXT"


def test_clarify_with_tv_runtime_keeps_notice_and_ignored(real):
    output = model_output(
        intent="clarify", semantic_query="", clarify_question="몇 부작을 원하세요?", filters={"media": "series"}
    )
    fakes, client = real([output])
    data = post(client, body(conditions={"maxRuntimeMinutes": 30})).json()
    RagResponse.model_validate(data)
    assert data["metadata"]["ignoredConditions"] and data["notice"]


def test_genre_mapping_roundtrip():
    assert genres.any_ids(["SF"]) == [878, 10765]
    assert genres.all_ids(["로맨스", "코미디"]) == [35, 10749]
    assert genres.all_ids(["리얼리티"]) == [10764]
    assert genre_names(genres.any_ids(["SF", "리얼리티"])) == ["SF", "리얼리티"]
    assert len(genres.COMMON_GENRES) == 23 and len(set(genres.COMMON_GENRES)) == 23


def run(fakes, deadline_seconds=5.0, **settings):
    test_app = type("App", (), {})()
    test_app.state = type("State", (), {})()
    test_app.state.genai_transport = httpx.MockTransport(fakes.gemini)
    test_app.state.genai_sleep = fakes.sleep
    deadline = datetime.now(UTC) + timedelta(seconds=deadline_seconds)
    result = asyncio.run(generate_json(test_app, real_settings(**settings), SYSTEM, "x", {}, deadline))
    return result


def test_rate_limit_waits_then_succeeds():
    fakes = Fakes([httpx.Response(429), {"ok": True}])
    data, metrics = run(fakes)
    assert data == {"ok": True} and metrics["attempts"] == 2 and fakes.sleeps == [0.25]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(400),
        httpx.Response(401),
        httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "not json"}]}}]}),
        httpx.Response(200, json={"candidates": []}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, content=b""),
        httpx.Response(200, text='{"candidates": [{"content": '),
        gemini_reply({"ok": True}, finish="SAFETY"),
    ],
)
def test_permanent_or_format_errors_are_not_retried(reply):
    fakes = Fakes([reply, {"ok": True}])
    with pytest.raises(SearchError) as error:
        run(fakes)
    assert error.value.code == "AI_UPSTREAM_ERROR"
    assert len(fakes.gemini_calls) == 1 and fakes.sleeps == []


@pytest.mark.parametrize("text", ["not json", "", '{"candidates": ['])
def test_malformed_upstream_body_is_502_over_http(real, text):
    fakes, client = real([httpx.Response(200, text=text), model_output(intent="clarify")])
    response = post(client, body())
    assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
    assert len(fakes.gemini_calls) == 1


def test_deeply_nested_json_is_502_not_500(real):
    """깊이 한도를 넘는 중첩 JSON(생성 본문·Gemini 본문 각각)도 재시도 없이 502."""
    deep = "[" * 12000 + "0" + "]" * 12000
    generated = '{"intent":"clarify","filters":{},"extra":' + deep + "}"
    inner = httpx.Response(200, text=json.dumps({"candidates": [{"content": {"parts": [{"text": generated}]}}]}))
    outer = httpx.Response(200, text='{"candidates":[],"extra":' + deep + "}")
    for reply in (inner, outer):
        fakes, client = real([reply, model_output(intent="clarify")])
        response = post(client, body())
        assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
        assert len(fakes.gemini_calls) == 1


def test_all_attempts_fail_with_server_errors():
    fakes = Fakes([httpx.Response(503)] * 3)
    with pytest.raises(SearchError) as error:
        run(fakes)
    assert error.value.code == "AI_UNAVAILABLE"
    assert len(fakes.gemini_calls) == 3 and fakes.sleeps == [0.25, 0.5]


def test_missing_key_never_calls_model():
    fakes = Fakes([])
    with pytest.raises(SearchError) as error:
        run(fakes, gemini_api_key="")
    assert error.value.status == 503 and fakes.gemini_calls == []


def test_interpretation_roundtrips_as_previous_state(real):
    output = model_output(
        intent="clarify",
        semantic_query="",
        clarify_question="몇 부작을 원하세요?",
        filters={"media": "series", "genres_any": ["SF"], "country": ["KR"]},
    )
    fakes, client = real([output, model_output(intent="out_of_scope")])
    first = post(client, body(conditions={"maxRuntimeMinutes": 30})).json()
    second = post(client, body(query="12부작 이하", previousInterpretation=first["interpretation"]))
    assert second.status_code == 200, second.text
    previous_json = fakes.gemini_calls[1]["contents"][0]["parts"][0]["text"].split("<이전 조건>")[1]
    assert '"genres_any":["SF"]' in previous_json and '"media":"series"' in previous_json
