"""recommend-rag-v1 계약 시험.

기준: ureka-docs api/recommend-rag-v1_공통스키마.md, chat#36 tests/rag_fixtures.py와 같은 경우.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.schemas import RagResponse

TOKEN = "synthetic-test"
GENRES = [f"00000000-0000-7000-8000-00000000011{n}" for n in (1, 2, 5)]
IDS = [f"00000000-0000-7000-8000-00000000002{n}" for n in (0, 1, 2)]
UPPER = "AAAAAAAA-0000-7000-8000-000000000020"


def body(**changes):
    return {
        "contractVersion": "recommend-rag-v1",
        "requestId": "contract-trace",
        "deadlineAt": (datetime.now(UTC) + timedelta(seconds=12)).isoformat(),
        "requestKind": "CHAT",
        "query": "비 오는 날 잔잔한 영화",
        "preferences": {"genreIds": [], "ottProviderIds": [], "eraIds": []},
        "conditions": {},
        "finalOverrides": {},
        "previousInterpretation": None,
        "excludedContentIds": [],
        "targetCount": 3,
        **changes,
    }


def uuids(count, start=0):
    return [f"00000000-0000-7000-8000-{start + n:012d}" for n in range(count)]


def interpretation(**changes):
    return {
        "schemaVersion": "interpretation-v1",
        "intent": "recommend",
        "filters": {},
        "semanticQuery": "잔잔한 영화",
        "effectiveConditions": {},
        "conditionSources": {},
        **changes,
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN)
    get_settings.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    get_settings.cache_clear()


def post(client, payload, **headers):
    return client.post("/internal/v1/recommendations", json=payload, headers={"X-Internal-Token": TOKEN, **headers})


def ok(client, payload):
    response = post(client, payload)
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    assert data["metadata"]["mock"] is True
    return data


@pytest.mark.parametrize(
    ("marker", "kind", "count", "code", "generated"),
    [
        ("", "RECOMMEND", 3, None, True),
        ("[mock:one]", "RECOMMEND", 1, None, True),
        ("[mock:zero]", "RECOMMEND", 0, "M1", False),
        ("[mock:fallback]", "RECOMMEND", 3, "M5", False),
        ("[mock:clarify]", "CLARIFY", None, None, True),
        ("[mock:out]", "OUT_OF_SCOPE", None, "M3", False),
        ("[mock:title]", "OUT_OF_SCOPE", None, "TITLE_SEARCH_UNAVAILABLE", False),
    ],
)
def test_mock_branches_follow_contract(client, marker, kind, count, code, generated):
    data = ok(client, body(query=f"{marker} 비 오는 날 영화".strip()))
    assert data["contractVersion"] == "recommend-rag-v1"
    assert data["responseType"] == kind
    assert data["messageCode"] == code
    assert data["aiGenerated"] is generated
    assert data["suggestedGenres"] == []
    if kind == "RECOMMEND":
        assert len(data["recommendations"]) == count == data["metadata"]["resultCount"]
        assert data["shortage"] is (count < 3)
        assert (data["notice"] is None) is (count == 3)
        assert data["metadata"]["mappingVersion"] and data["metadata"]["embeddingProfile"]
    else:
        assert data["recommendations"] is None and data["shortage"] is False
        assert data["metadata"]["resultCount"] == 0
        assert data["metadata"]["mappingVersion"] is None and data["metadata"]["embeddingProfile"] is None
        assert (data["notice"] is not None) is (kind == "CLARIFY")


def test_fallback_reason_is_fixed_text(client):
    data = ok(client, body(query="[mock:fallback] 영화"))
    assert {item["reason"] for item in data["recommendations"]} == {"요청 조건에 가까운 작품이에요."}


def test_zero_notice_does_not_repeat_m1(client):
    data = ok(client, body(query="[mock:zero] 영화"))
    assert data["notice"] and "찾지 못했어요" not in data["notice"]


def test_unset_fields_are_omitted_not_null(client):
    data = ok(client, body())
    assert data["interpretation"]["filters"] == {}
    assert data["interpretation"]["effectiveConditions"] == {}
    assert set(data["recommendations"][0]) == {"contentId", "reason"}  # evidence는 계약에서 뺐다(이슈 #76)
    assert data["metadata"]["execution"] == {} and data["metadata"]["ignoredConditions"] == []


def test_genre_request_returns_three_with_screen_genres(client):
    data = ok(client, body(requestKind="GENRE", query=None, conditions={"genreIds": GENRES}))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    assert data["interpretation"]["effectiveConditions"] == {"genreIds": GENRES}
    assert data["interpretation"]["conditionSources"] == {"effectiveConditions.genreIds": "SCREEN_SELECTION"}


def test_excluded_ids_cause_shortage_and_zero(client):
    data = ok(client, body(excludedContentIds=IDS[:2]))
    assert [x["contentId"] for x in data["recommendations"]] == [IDS[2]]
    assert data["shortage"] is True and data["notice"]
    data = ok(client, body(excludedContentIds=IDS))
    assert data["recommendations"] == [] and data["messageCode"] == "M1"


def test_condition_priority_and_empty_array_reset(client):
    previous = interpretation(
        effectiveConditions={"genreIds": [GENRES[0]], "situationIds": [GENRES[1]], "maxRuntimeMinutes": 120},
        conditionSources={
            "effectiveConditions.genreIds": "SCREEN_SELECTION",
            "effectiveConditions.situationIds": "SCREEN_SELECTION",
            "effectiveConditions.maxRuntimeMinutes": "CURRENT_TEXT",
        },
    )
    data = ok(
        client,
        body(
            previousInterpretation=previous,
            conditions={"genreIds": [GENRES[2]], "situationIds": []},
            finalOverrides={"minRuntimeMinutes": 150},
        ),
    )
    state = data["interpretation"]
    assert state["effectiveConditions"] == {"genreIds": [GENRES[2]], "minRuntimeMinutes": 150}
    assert state["conditionSources"] == {
        "effectiveConditions.genreIds": "SCREEN_SELECTION",
        "effectiveConditions.minRuntimeMinutes": "FINAL_OVERRIDE",
    }


def test_previous_condition_kept_when_missing(client):
    previous = interpretation(
        effectiveConditions={"excludeWatched": True},
        conditionSources={"effectiveConditions.excludeWatched": "CURRENT_TEXT"},
    )
    data = ok(client, body(previousInterpretation=previous))
    assert data["interpretation"]["effectiveConditions"] == {"excludeWatched": True}
    assert data["interpretation"]["conditionSources"] == {
        "effectiveConditions.excludeWatched": "PREVIOUS_INTERPRETATION"
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"contractVersion": "recommend-search-v2"},
        {"unknown": True},
        {"requestKind": "OTHER"},
        {"query": "   "},
        {"query": None},
        {"targetCount": 2},
        {"targetCount": True},
        {"excludedContentIds": ["bad"]},
        {"excludedContentIds": [IDS[0], IDS[0]]},
        {"excludedContentIds": [UPPER]},
        {"watchedContentIds": ["bad"]},
        {"watchedContentIds": [IDS[0], IDS[0]]},
        {"watchedContentIds": [UPPER]},
        {"watchedContentIds": None},
        {"watchedContentIds": uuids(1001)},
        {"excludedContentIds": uuids(501), "watchedContentIds": uuids(500, 501)},
        {"preferences": {"genreIds": [], "ottProviderIds": []}},
        {"conditions": {"unknown": True}},
        {"conditions": {"genreIds": None}},
        {"conditions": {"minRuntimeMinutes": 90, "maxRuntimeMinutes": 30}},
        {"finalOverrides": {"excludeWatched": "yes"}},
        {"requestKind": "GENRE", "query": None, "conditions": {"genreIds": GENRES[:2]}},
        {"requestKind": "GENRE", "query": "영화", "conditions": {"genreIds": GENRES}},
        {"previousInterpretation": interpretation(schemaVersion="interpretation-v0")},
        {"previousInterpretation": interpretation(conditionSources={"effectiveConditions.genreIds": "CURRENT_TEXT"})},
        {"previousInterpretation": interpretation(filters={"media": "series", "runtimeMax": 60})},
        {"previousInterpretation": interpretation(filters={"media": None})},
        {"previousInterpretation": interpretation(semanticQuery="")},
        {"deadlineAt": "2026-11-16T12:00:00"},
    ],
)
def test_bad_input_rejected(client, changes):
    response = post(client, body(**changes))
    assert response.status_code == 400, changes
    assert response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_request_id_must_match_header(client):
    assert post(client, body(), **{"X-Request-Id": "other-trace"}).status_code == 400


def test_requires_internal_token(client):
    assert client.post("/internal/v1/recommendations", json=body()).status_code == 401


@pytest.mark.parametrize(
    "deadline", [1794808650.5, 1794808650, "1794808650", "2026-11-16", "2026-11-16 12:00:00+09:00"]
)
def test_deadline_must_be_iso_string_with_timezone(client, deadline):
    response = post(client, body(deadlineAt=deadline))
    assert response.status_code == 400, deadline


def test_deadline_accepts_z_and_offset(client):
    soon = datetime.now(UTC) + timedelta(seconds=12)
    for value in (soon.strftime("%Y-%m-%dT%H:%M:%SZ"), soon.astimezone(timezone(timedelta(hours=9))).isoformat()):
        assert post(client, body(deadlineAt=value)).status_code == 200, value


def test_expired_deadline(client):
    response = post(client, body(deadlineAt="2020-01-01T00:00:00+09:00"))
    assert response.status_code == 504 and response.json()["error"]["code"] == "AI_TIMEOUT"


def test_real_mode_is_not_available_yet(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, mock_mode=False, internal_service_token=TOKEN
    )
    response = post(client, body())
    assert response.status_code == 503
    assert client.get("/readyz").status_code == 503


def test_invalid_mock_configuration_fails_closed(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, internal_service_token=TOKEN, mock_content_ids=[UPPER]
    )
    assert post(client, body()).status_code == 503


def test_invalid_mock_configuration_is_not_ready(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, internal_service_token=TOKEN, mock_content_ids=[UPPER]
    )
    assert client.get("/readyz").status_code == 503
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, internal_service_token=TOKEN, mock_content_ids=[IDS[0], IDS[0]]
    )
    assert client.get("/readyz").status_code == 503
    app.dependency_overrides.clear()
    assert client.get("/readyz").json() == {"status": "ok", "mode": "mock"}


def test_deadline_passed_during_processing_returns_504(client, monkeypatch):
    import time

    from app import mock

    original = mock.respond

    def slow(settings, request):
        time.sleep(0.2)
        return original(settings, request)

    monkeypatch.setattr(mock, "respond", slow)
    soon = (datetime.now(UTC) + timedelta(milliseconds=50)).isoformat()
    response = post(client, body(deadlineAt=soon))
    assert response.status_code == 504 and response.json()["error"]["code"] == "AI_TIMEOUT"


def test_trace_header_and_openapi(client):
    response = post(client, body(), **{"X-Request-Id": "contract-trace"})
    assert response.headers["X-Request-Id"] == "contract-trace"
    responses = client.get("/openapi.json").json()["paths"]["/internal/v1/recommendations"]["post"]["responses"]
    assert "422" not in responses and "400" in responses


def returned(data):
    return [x["contentId"] for x in data["recommendations"]]


def test_watched_ids_are_optional_and_ignored_unless_final_exclude_watched_is_true(client):
    assert returned(ok(client, body())) == IDS
    assert returned(ok(client, body(watchedContentIds=IDS[:2]))) == IDS
    assert returned(ok(client, body(watchedContentIds=IDS[:2], conditions={"excludeWatched": False}))) == IDS


def test_watched_ids_apply_when_final_value_is_true(client):
    screen = ok(client, body(watchedContentIds=IDS[:2], conditions={"excludeWatched": True}))
    assert returned(screen) == [IDS[2]]
    final = ok(client, body(watchedContentIds=IDS[:2], finalOverrides={"excludeWatched": True}))
    assert returned(final) == [IDS[2]]
    previous = interpretation(
        effectiveConditions={"excludeWatched": True},
        conditionSources={"effectiveConditions.excludeWatched": "SCREEN_SELECTION"},
    )
    carried = ok(client, body(watchedContentIds=IDS[:2], previousInterpretation=previous))
    assert returned(carried) == [IDS[2]]


def test_final_override_false_ignores_watched_ids(client):
    data = ok(
        client,
        body(
            watchedContentIds=IDS[:2],
            conditions={"excludeWatched": True},
            finalOverrides={"excludeWatched": False},
        ),
    )
    assert returned(data) == IDS


def test_confirmed_exclusion_stays_even_when_watched_list_is_ignored(client):
    data = ok(client, body(excludedContentIds=[IDS[0]], watchedContentIds=[IDS[0], IDS[1]], conditions={}))
    assert returned(data) == IDS[1:]
    data = ok(
        client,
        body(excludedContentIds=[IDS[0]], watchedContentIds=[IDS[0]], finalOverrides={"excludeWatched": True}),
    )
    assert returned(data) == IDS[1:]


def test_old_chat_request_with_merged_excluded_ids_is_still_confirmed_exclusion(client):
    data = ok(client, body(excludedContentIds=IDS[:2], finalOverrides={"excludeWatched": True}))
    assert returned(data) == [IDS[2]]


@pytest.mark.parametrize(
    ("confirmed", "watched", "status"),
    [
        (uuids(999), [], 200),
        (uuids(499), uuids(500, 499), 200),
        (uuids(999), uuids(1, 5000), 200),
        (uuids(500), uuids(500, 500), 200),
        (uuids(500), uuids(501, 500), 400),
        (uuids(1000), uuids(1000), 200),
        (uuids(1000), uuids(1, 5000), 400),
        ([], uuids(1000), 200),
    ],
)
def test_union_limit_counts_each_id_once(client, confirmed, watched, status):
    response = post(client, body(excludedContentIds=confirmed, watchedContentIds=watched))
    assert response.status_code == status, (len(confirmed), len(watched))
    if status == 400:
        assert response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_genre_ignores_previous_interpretation(client):
    previous = interpretation(
        effectiveConditions={"excludeWatched": True, "maxRuntimeMinutes": 90, "moodIds": [GENRES[0]]},
        conditionSources={
            "effectiveConditions.excludeWatched": "SCREEN_SELECTION",
            "effectiveConditions.maxRuntimeMinutes": "SCREEN_SELECTION",
            "effectiveConditions.moodIds": "SCREEN_SELECTION",
        },
    )
    genre = {"requestKind": "GENRE", "query": None, "previousInterpretation": previous}
    data = ok(client, body(**genre, conditions={"genreIds": GENRES}, watchedContentIds=IDS[:2]))
    assert returned(data) == IDS
    assert data["interpretation"]["effectiveConditions"] == {"genreIds": GENRES}
    assert data["interpretation"]["conditionSources"] == {"effectiveConditions.genreIds": "SCREEN_SELECTION"}
    screen = ok(
        client, body(**genre, conditions={"genreIds": GENRES, "excludeWatched": True}, watchedContentIds=IDS[:2])
    )
    assert returned(screen) == [IDS[2]]
    final = ok(
        client,
        body(
            **genre,
            conditions={"genreIds": GENRES, "excludeWatched": True},
            finalOverrides={"excludeWatched": False},
            watchedContentIds=IDS[:2],
        ),
    )
    assert returned(final) == IDS
    kept = ok(client, body(**{**genre, "requestKind": "CHAT", "query": "영화"}, watchedContentIds=IDS[:2]))
    assert returned(kept) == [IDS[2]]


# 클릭 취향 요약(clickPreference, ureka-docs#155, 이슈 #91): 받고 형식만 검사하며 아직 쓰지 않는다.
CLICKED = "00000000-0000-4000-8000-0000000000c1"
IGNORED = "00000000-0000-4000-8000-0000000000d1"


def summary(**changes):
    return {
        "version": "click-pref-v1",
        "clicks": [{"contentId": CLICKED, "weight": 3}],
        "ignoredContentIds": [IGNORED],
        "computedAt": "2026-12-07T09:00:00Z",
        **changes,
    }


def clicks(count, weight=1):
    return [{"contentId": cid, "weight": weight} for cid in uuids(count, 5000)]


@pytest.mark.parametrize(
    "value",
    [
        summary(),
        summary(clicks=[]),  # 관심 없음만 있어도 보낸다(계약)
        summary(ignoredContentIds=[]),
        summary(clicks=[], ignoredContentIds=[]),  # 빈 요약은 받고 생략과 같게 본다(PR #92 리뷰)
        summary(clicks=clicks(30), ignoredContentIds=uuids(200, 9000)),  # 두 상한
        summary(clicks=[{"contentId": CLICKED, "weight": 1}, {"contentId": IDS[0], "weight": 100}]),
    ],
)
def test_click_preference_accepted(client, value):
    ok(client, body(clickPreference=value))


@pytest.mark.parametrize(
    "value",
    [
        None,  # 명시 null
        {},
        summary(version="click-pref-v2"),
        summary(clicks=clicks(31)),
        summary(ignoredContentIds=uuids(201, 9000)),
        summary(clicks=[{"contentId": CLICKED, "weight": 0}]),
        summary(clicks=[{"contentId": CLICKED, "weight": 101}]),
        summary(clicks=[{"contentId": CLICKED, "weight": 1.5}]),
        summary(clicks=[{"contentId": CLICKED, "weight": "3"}]),
        summary(clicks=[{"contentId": CLICKED, "weight": True}]),
        summary(clicks=[{"contentId": CLICKED}]),
        summary(clicks=[{"contentId": CLICKED, "weight": 1, "screen": "HOME"}]),
        summary(clicks=[{"contentId": UPPER, "weight": 1}]),
        summary(clicks=[{"contentId": "bad", "weight": 1}]),
        summary(clicks=[{"contentId": CLICKED, "weight": 1}, {"contentId": CLICKED, "weight": 3}]),
        summary(ignoredContentIds=[IGNORED, IGNORED]),
        summary(ignoredContentIds=[UPPER]),
        summary(ignoredContentIds=[CLICKED]),  # 두 목록에 같은 작품
        summary(computedAt="2026-12-07T09:00:00"),
        summary(computedAt="2026-12-07T09:00:00.5Z"),
        summary(computedAt="2026-12-07T18:00:00+09:00"),
        summary(computedAt="2026-02-30T09:00:00Z"),
        summary(computedAt=1796634000),
        summary(extra=True),
    ],
)
def test_click_preference_rejected(client, value):
    response = post(client, body(clickPreference=value))
    assert response.status_code == 400, value
    assert response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_click_preference_rejected_for_genre(client):
    genre = body(requestKind="GENRE", query=None, conditions={"genreIds": GENRES})
    ok(client, genre)
    response = post(client, {**genre, "clickPreference": summary()})
    assert response.status_code == 400


def test_click_preference_is_not_used_yet(client):
    """검색 함수 v3 전에는 받기만 한다: 같은 요청의 응답이 요약 유무와 관계없이 같다."""
    without = ok(client, body())
    with_summary = ok(client, body(clickPreference=summary(clicks=clicks(30, weight=3))))
    assert with_summary == without


def test_empty_click_preference_is_same_as_omitted(client):
    """형식이 맞는 빈 요약은 필드를 생략한 요청과 같은 결과다(PR #92 리뷰 합의)."""
    without = ok(client, body())
    empty = ok(client, body(clickPreference=summary(clicks=[], ignoredContentIds=[])))
    assert empty == without


def test_click_preference_is_not_echoed_or_logged(client, caplog):
    """회원의 행동 기록이라 응답·오류 응답·로그 어디에도 작품 ID가 실리지 않는다."""
    caplog.set_level("DEBUG")
    accepted = post(client, body(clickPreference=summary()))
    rejected = post(client, body(clickPreference=summary(ignoredContentIds=[CLICKED])))
    assert rejected.status_code == 400
    for text in (accepted.text, rejected.text, caplog.text):
        assert CLICKED not in text and IGNORED not in text


def test_computed_at_pattern_is_fast_on_long_input():
    """새 정규식(COMPUTED_AT)이 긴 적대적 입력에서도 바로 끝난다(2026-11-22 ReDoS 실수 기록)."""
    import time

    from app.schemas import COMPUTED_AT

    for text in ("1" * 2000, "2026-12-07T09:00:00" * 105, "2026-" * 400 + "Z"):
        started = time.perf_counter()
        assert COMPUTED_AT.fullmatch(text) is None
        assert time.perf_counter() - started < 0.1


# 선호 국가(preferences.countryCodes, ureka-docs#159, 이슈 #94): 형식만 검사하고 아직 쓰지 않는다.
EIGHT = ["KR", "US", "JP", "CN", "GB", "FR", "CA", "HK"]


def countries(value):
    return {"genreIds": [], "ottProviderIds": [], "eraIds": [], "countryCodes": value}


def codes(count):
    return [f"{chr(65 + n // 26)}{chr(65 + n % 26)}" for n in range(count)]


@pytest.mark.parametrize("value", [[], ["KR"], EIGHT, codes(100)])
def test_country_codes_accepted(client, value):
    ok(client, body(preferences=countries(value)))


@pytest.mark.parametrize(
    "value",
    [
        None,  # 명시 null
        "KR",  # 배열이 아님
        ["kr"],
        ["KOR"],
        ["K"],
        ["K1"],
        ["12"],
        [""],
        ["KR "],
        ["KR\n"],  # 끝 줄바꿈
        ["ＫＲ"],  # 전각 문자
        [410],
        ["KR", "KR"],
        codes(101),
    ],
)
def test_country_codes_rejected(client, value):
    response = post(client, body(preferences=countries(value)))
    assert response.status_code == 400, value
    assert response.json()["error"]["code"] == "COMMON_INVALID_INPUT"


def test_country_codes_omitted_is_empty():
    from app.schemas import Preferences

    assert Preferences.model_validate({"genreIds": [], "ottProviderIds": [], "eraIds": []}).countryCodes == []


def test_country_codes_accepted_for_genre(client):
    genre = body(requestKind="GENRE", query=None, conditions={"genreIds": GENRES})
    ok(client, {**genre, "preferences": countries(["KR"])})


def test_country_codes_are_not_used_yet(client):
    """검색 함수 v3 전에는 받기만 한다: 같은 요청의 응답이 선호 국가 유무와 관계없이 같다."""
    assert ok(client, body(preferences=countries(EIGHT))) == ok(client, body())


def test_country_code_pattern_is_fast_on_long_input(client):
    """새 형식 검사가 긴 적대적 입력에서도 바로 끝난다(2026-11-22 ReDoS 실수 기록)."""
    import time

    for text in ("K" * 2000, "KR" * 1000, "K\n" * 1000):
        started = time.perf_counter()
        response = post(client, body(preferences=countries([text])))
        assert response.status_code == 400
        assert time.perf_counter() - started < 1
