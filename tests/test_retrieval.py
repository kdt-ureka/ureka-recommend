"""실제 검색 연결(이슈 #50) 시험. Gemini·임베딩·content·DB 함수는 모두 가짜이고 합성 데이터만 쓴다(외부 호출 없음)."""

import copy
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import conditions
from app.config import Settings, get_settings
from app.errors import SearchError
from app.main import app
from app.messages import IGNORED_RUNTIME_NOTICE, PEOPLE_ZERO_NOTICE, TV_EXCLUDED_NOTICE, ZERO_NOTICE, shortage_notice
from app.retrieval import explicit_flags, genre_interpreted, genre_names
from app.schemas import RagRequest, RagResponse
from tests.test_interpret import MOOD, SITUATION, gemini_reply, model_output
from tests.test_rag_api import TOKEN, body, interpretation
from tests.test_recommend import gen, pick
from tests.test_search_v2 import (
    ERA_A,
    ERA_ANY,
    EXCLUDED,
    GENRE_DRAMA,
    GENRE_SF,
    OTT1,
    RULES,
    make_result,
    make_row,
    uid,
)

GENRE_THRILLER = uid(113)
SCREEN_GENRES = [GENRE_DRAMA, GENRE_SF, GENRE_THRILLER]
RULES3 = copy.deepcopy(RULES)
RULES3["genres"][GENRE_THRILLER] = {
    "groupOptionId": uid(103),
    "selectedOptionId": GENRE_THRILLER,
    "mediaTypes": ["movie", "tv"],
    "mustGenreIds": [],
    "anyGenreIds": [53],
}
NAMES = {GENRE_DRAMA: "드라마", GENRE_SF: "SF", GENRE_THRILLER: "스릴러"}


def catalog(labels=None) -> dict:
    labels = labels or NAMES
    return {
        "data": {
            "contentTypes": [],
            "genres": [{"id": g, "label": labels[g], "contentTypeId": "x"} for g in SCREEN_GENRES],
            "otts": [],
            "eras": [],
            "situations": [{"id": SITUATION, "label": "자기 전"}],
            "moods": [{"id": MOOD, "label": "우울"}],
        }
    }


class World:
    """가짜 Gemini·임베딩·content·검색 함수. 받은 요청을 기록한다."""

    def __init__(self, tmp_path, monkeypatch, replies, db_result=None, db_error=None, labels=None, embed_status=200):
        mapping = tmp_path / "map.json"
        mapping.write_text(json.dumps(RULES3))
        self.mapping = str(mapping)
        self.replies = list(replies)
        self.gemini_calls: list[dict] = []
        self.embed_texts: list[str] = []
        self.catalog_calls = 0
        self.db_calls: list[dict] = []
        self.labels = labels
        self.embed_status = embed_status
        self.db_result = db_result or (lambda spec: make_result(spec, 2, 1, 0.0))
        self.db_error = db_error
        monkeypatch.setattr("app.search_v2.search_v2", self.search)

    def gemini(self, request: httpx.Request) -> httpx.Response:
        self.gemini_calls.append(json.loads(request.content))
        reply = self.replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else gemini_reply(reply)

    def embedding(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.embed_texts.append(payload["content"]["parts"][0]["text"])
        return httpx.Response(self.embed_status, json={"embedding": {"values": [1] + [0] * 1023}})

    def content(self, request: httpx.Request) -> httpx.Response:
        self.catalog_calls += 1
        return httpx.Response(200, json=catalog(self.labels))

    async def search(self, settings, vector, spec, deadline):
        self.db_calls.append(spec)
        if self.db_error:
            raise self.db_error
        return self.db_result(spec)

    async def sleep(self, seconds: float) -> None:
        return None


@pytest.fixture
def world(tmp_path, monkeypatch):
    started = []

    def start(replies, search_enabled=True, **kwargs):
        settings_kwargs = {
            key: kwargs.pop(key) for key in ("condition_notice_enabled", "max_attempts") if key in kwargs
        }
        fake = World(tmp_path, monkeypatch, replies, **kwargs)
        settings = Settings(
            _env_file=None,
            mock_mode=False,
            internal_service_token=TOKEN,
            gemini_api_key="synthetic",
            content_base_url="http://content.test",
            pg_dsn="postgresql://synthetic",
            mapping_file=fake.mapping,
            search_enabled=search_enabled,
            **{"max_attempts": 1, **settings_kwargs},
        )
        app.dependency_overrides[get_settings] = lambda: settings
        app.state.genai_transport = httpx.MockTransport(fake.gemini)
        app.state.embedding_transport = httpx.MockTransport(fake.embedding)
        app.state.catalog_transport = httpx.MockTransport(fake.content)
        app.state.genai_sleep = fake.sleep
        app.state.embedding_sleep = fake.sleep
        app.state.catalog_cache = None
        started.append(fake)
        return fake, TestClient(app)

    yield start
    app.dependency_overrides.clear()
    for name in (
        "genai_transport",
        "embedding_transport",
        "catalog_transport",
        "genai_sleep",
        "embedding_sleep",
        "catalog_cache",
    ):
        if hasattr(app.state, name):
            delattr(app.state, name)
    get_settings.cache_clear()


def post(client, payload):
    return client.post("/internal/v1/recommendations", json=payload, headers={"X-Internal-Token": TOKEN})


def search_picks():
    """기본 검색 결과(관련도 2 + 유명작 1)에서 3편을 고르는 생성 응답. content_key는 make_row의 규칙이다."""
    return gen(pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))


def genre_body(**changes):
    payload = {"conditions": {"genreIds": SCREEN_GENRES}, **changes}
    return body(requestKind="GENRE", query=None, **payload)


def valid(response) -> dict:
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    return data


# ------------------------------------------------------------------ 스위치


def test_the_search_switch_is_off_by_default_and_follows_the_environment(monkeypatch):
    monkeypatch.delenv("SEARCH_ENABLED", raising=False)
    assert Settings(_env_file=None).search_enabled is False  # 꺼 두고 병합한다
    assert Settings(_env_file=None).condition_notice_enabled is False  # 안내 스위치와 별개다
    monkeypatch.setenv("SEARCH_ENABLED", "true")
    assert Settings(_env_file=None).search_enabled is True


def test_switch_off_keeps_the_old_503_without_touching_search(world):
    fake, client = world([model_output()], search_enabled=False)
    assert post(client, body()).status_code == 503
    assert len(fake.gemini_calls) == 1  # 기존 동작: 해석까지 한 뒤 503(이전과 같다)
    assert fake.embed_texts == [] and fake.db_calls == []
    fake, client = world([], search_enabled=False)
    assert post(client, genre_body()).status_code == 503
    assert (fake.catalog_calls, fake.gemini_calls, fake.embed_texts, fake.db_calls) == (0, [], [], [])


def test_other_branches_do_not_depend_on_the_switch(world):
    for enabled in (False, True):
        fake, client = world(
            [model_output(intent="clarify", semantic_query="", clarify_question="어떤 분위기요?")], enabled
        )
        data = valid(post(client, body(query="음...")))
        assert data["responseType"] == "CLARIFY" and fake.db_calls == []
        fake, client = world([model_output(intent="out_of_scope", semantic_query="")], enabled)
        assert valid(post(client, body(query="오늘 날씨")))["responseType"] == "OUT_OF_SCOPE"


# ------------------------------------------------------------------ 대화 추천


def test_chat_search_returns_three_and_records_every_executed_stage(world):
    fake, client = world([model_output(), search_picks()])
    data = valid(post(client, body()))
    assert data["responseType"] == "RECOMMEND" and len(data["recommendations"]) == 3
    meta = data["metadata"]
    assert (meta["mappingVersion"], meta["policyVersion"]) == ("synthetic-map", "rag-rerank-v2")
    assert set(meta["execution"]) == {"interpret", "embedding", "search", "generate"}
    assert meta["promptVersions"]["interpret"] == "interp-v3.2.1" and meta["promptVersions"]["generate"] == "gen-v4.4.1"
    assert fake.embed_texts == ["잔잔한 영화"]  # 해석이 만든 최종 검색 문장
    spec = fake.db_calls[0]
    assert (spec["relevance_limit"], spec["famous_limit"]) == (10, 5) and spec["policy_version"] == "rag-rerank-v2"
    assert "document_id" not in json.dumps(data) and "score_parts" not in json.dumps(data)


def test_the_same_final_exclusion_list_reaches_the_search_request(world):
    watched = uid(7, 4)
    fake, client = world([model_output(), search_picks()])
    payload = body(excludedContentIds=[EXCLUDED], watchedContentIds=[watched], conditions={"excludeWatched": True})
    valid(post(client, payload))
    effective = {"excludeWatched": True}
    assert fake.db_calls[0]["excluded_content_ids"] == conditions.exclusion_ids([EXCLUDED], [watched], effective)
    fake, client = world([model_output(), search_picks()])
    valid(
        post(client, body(excludedContentIds=[EXCLUDED], watchedContentIds=[watched]))
    )  # 시청 제외가 꺼져 있으면 확정 제외만
    assert fake.db_calls[0]["excluded_content_ids"] == [EXCLUDED]


UNSUPPORTED = {
    "기준 작품": model_output(reference_titles=["기생충"]),
    "제목 제외": model_output(exclude_titles=["기생충"]),
    "특정 회차": model_output(scope_note="episode"),
    "TV 시간": model_output(filters={"media": "tv", "runtime_max": 60}),
}


@pytest.mark.parametrize("name", UNSUPPORTED)
@pytest.mark.parametrize("notice_enabled", [False, True])
def test_unsupported_conditions_are_never_searched_whatever_the_notice_switch(world, name, notice_enabled):
    fake, client = world([UNSUPPORTED[name]], condition_notice_enabled=notice_enabled)
    response = post(client, body())
    assert response.status_code == (200 if notice_enabled else 503)
    if notice_enabled:
        assert valid(response)["responseType"] == "CONDITION_NOTICE"
    assert len(fake.gemini_calls) == 1  # 해석뿐이다(생성 없음)
    assert fake.embed_texts == [] and fake.db_calls == []


def test_runtime_only_in_the_previous_effective_conditions_is_merged_before_the_search(world):
    previous = interpretation(effectiveConditions={"maxRuntimeMinutes": 90})
    fake, client = world([model_output(intent="refine", filters={"runtime_max": 90}), search_picks()], db_result=short)
    valid(post(client, body(previousInterpretation=previous)))
    spec = fake.db_calls[0]
    assert spec["filters"]["runtime_max"] == 90  # 해석 결과의 병합본이 검색에 간다(어댑터는 두 경로가 같아야 받는다)


# ------------------------------------------------------------------ 매체 미지정 + 시간 조건


def short(spec, relevance=2, famous=1):
    """러닝타임 조건(90분 이하)을 만족하는 후보(근거 값이 조건 안에 있어야 어댑터가 받는다)."""
    return make_result(spec, relevance, famous, 0.0, runtime_minutes=80)


def time_world(world, replies, **kwargs):
    kwargs.setdefault("db_result", short)
    return world([model_output(filters={"runtime_max": 90}), *replies], **kwargs)


def test_unspecified_media_with_runtime_searches_without_media_and_adds_the_tv_notice_once(world):
    fake, client = time_world(world, [search_picks()])
    data = valid(post(client, body()))
    assert "media" not in fake.db_calls[0]["filters"] and fake.db_calls[0]["filters"]["runtime_max"] == 90
    assert data["notice"] == TV_EXCLUDED_NOTICE and data["messageCode"] is None
    assert data["metadata"]["ignoredConditions"] == []  # 이 사유는 ignoredConditions에 기록하지 않는다


def test_tv_notice_follows_the_shortage_notice_for_one_or_two(world):
    fake, client = time_world(
        world,
        [gen(pick("movie:101"), pick("movie:102"))],
        db_result=lambda spec: short(spec, 2, 0),
    )
    data = valid(post(client, body()))
    assert len(data["recommendations"]) == 2
    assert data["notice"] == f"{shortage_notice(2)} {TV_EXCLUDED_NOTICE}" and data["shortage"] is True


@pytest.mark.parametrize("people,base", [([], ZERO_NOTICE), (["윤가람"], PEOPLE_ZERO_NOTICE)])
def test_tv_notice_follows_the_zero_notice_and_keeps_m1(world, people, base):
    fake, client = world(
        [model_output(filters={"runtime_max": 90}, people=people)], db_result=lambda spec: make_result(spec, 0, 0, 0.0)
    )
    data = valid(post(client, body()))
    assert data["recommendations"] == [] and data["messageCode"] == "M1"
    assert data["notice"] == f"{base} {TV_EXCLUDED_NOTICE}"
    assert len(fake.gemini_calls) == 1  # 정상 0건에는 생성 호출이 없다


def tv_result(spec, count=3):
    result = make_result(spec, 0, 0, 0.0)
    rows = [
        make_row(spec, n, "relevance", 0.0, media_type="tv", tv_kind="series", content_key=f"tv:{200 + n}",
                 runtime_minutes=None, seasons=2, episodes=16)
        for n in range(1, count + 1)
    ]  # fmt: skip
    result["relevance"] = rows
    result["metadata"]["result_count"]["relevance"] = count
    result["metadata"]["semantic_pool_size"] = max(count, 3)
    return result


def test_series_runtime_policy_notice_is_not_duplicated_with_the_tv_notice(world):
    picks = gen(pick("tv:201"), pick("tv:202"), pick("tv:203"))
    fake, client = world([model_output(filters={"media": "series", "runtime_max": 60}), picks], db_result=tv_result)
    data = valid(post(client, body()))
    assert fake.db_calls[0]["filters"] == {"media": "series"}  # 시간은 정책으로 없앴다
    assert data["notice"] == IGNORED_RUNTIME_NOTICE and TV_EXCLUDED_NOTICE not in data["notice"]
    assert data["metadata"]["ignoredConditions"]


# ------------------------------------------------------------------ 취향 명시 여부


def previous_state(**filters):
    return interpretation(filters=filters)


def request_with(previous=None):
    return RagRequest.model_validate(body(previousInterpretation=previous))


def flags(intent, filters, previous=None, sources=None):
    state = interpretation(intent=intent, filters=filters, conditionSources=sources or {})
    return explicit_flags(request_with(previous), state)


def test_new_request_genres_and_years_are_explicit_and_absence_is_not():
    assert flags("recommend", {"genresAny": [27]}) == (True, False)
    assert flags("recommend", {"releaseYearMin": 2010}) == (False, True)
    assert flags("recommend", {}) == (False, False)


def test_refine_inherits_same_genres_even_when_the_order_changes():
    previous = previous_state(genresAny=[18, 35])
    assert flags("refine", {"genresAny": [35, 18]}, previous) == (False, False)
    assert flags("refine", {"genresAny": [18, 35, 27]}, previous) == (True, False)  # 새 장르가 섞이면 명시


def test_refine_compares_genres_by_name_so_movie_and_tv_numbers_are_the_same_genre():
    previous = previous_state(genresAny=[878, 10765])  # SF(영화·TV)
    assert flags("refine", {"genresAny": [878, 10765]}, previous) == (False, False)
    assert flags("refine", {"genresAny": [878]}, previous) == (False, False)  # 영화만 남김
    assert genre_names(878) & genre_names(10765) and not genre_names(27) & genre_names(10765)


SF, FANTASY, TV_SF_FANTASY, COMEDY = 878, 14, 10765, 35
ACTION, ADVENTURE, TV_ACTION_ADVENTURE = 28, 12, 10759


def test_shared_tv_numbers_have_two_names():
    assert genre_names(TV_SF_FANTASY) == {"SF", "판타지"} and genre_names(FANTASY) == {"판타지"}
    assert genre_names(TV_ACTION_ADVENTURE) == {"액션", "모험"} and genre_names(ADVENTURE) == {"모험"}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ([SF, TV_SF_FANTASY], [FANTASY, TV_SF_FANTASY]),  # 박준우 님 리뷰: SF → "이번엔 판타지로"
        ([FANTASY, TV_SF_FANTASY], [SF, TV_SF_FANTASY]),
        ([ACTION, TV_ACTION_ADVENTURE], [ADVENTURE, TV_ACTION_ADVENTURE]),
        ([ADVENTURE, TV_ACTION_ADVENTURE], [ACTION, TV_ACTION_ADVENTURE]),
        ([SF], [FANTASY, TV_SF_FANTASY]),
        ([COMEDY, TV_SF_FANTASY], [COMEDY, TV_SF_FANTASY]),  # Codex 반례: TV '모두 포함' SF+코미디 → 판타지+코미디
        ([COMEDY, TV_ACTION_ADVENTURE], [COMEDY, TV_ACTION_ADVENTURE]),
    ],
)
def test_switching_to_the_other_name_of_a_shared_tv_number_is_a_new_statement(before, after):
    for key in ("genresAny", "genresAll", "genresNone"):
        assert flags("refine", {key: after}, previous_state(**{key: before})) == (True, False)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ([SF, TV_SF_FANTASY], [SF, TV_SF_FANTASY]),  # 같은 장르 유지
        ([SF, FANTASY, TV_SF_FANTASY], [FANTASY, TV_SF_FANTASY]),  # SF·판타지 → 판타지만(이전에 있던 장르)
        ([SF, TV_SF_FANTASY, COMEDY], [COMEDY, SF, TV_SF_FANTASY]),
    ],
)
def test_same_genre_through_a_shared_tv_number_is_still_inherited(before, after):
    assert flags("refine", {"genresAny": after}, previous_state(genresAny=before)) == (False, False)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ([TV_SF_FANTASY], [TV_SF_FANTASY]),  # TV만 지정: 같은 장르인지 번호로 알 수 없다
        ([SF], [TV_SF_FANTASY]),  # 영화 SF → TV(이번 번호의 이름을 정할 수 없다)
        ([SF, TV_SF_FANTASY], [TV_SF_FANTASY]),
        ([TV_SF_FANTASY], [SF, TV_SF_FANTASY]),  # 이전 번호의 이름을 정할 수 없다
    ],
)
def test_shared_tv_number_whose_name_cannot_be_settled_counts_as_a_new_statement(before, after):
    # 바꿨는데 가산점이 남는 쪽보다 같은 장르인데 가산점이 꺼지는 쪽을 택했다(알려진 한계, #53에서 프롬프트로 평가)
    assert flags("refine", {"genresAll": after}, previous_state(genresAll=before)) == (True, False)


def test_refine_switching_between_include_and_exclude_or_any_and_all_is_a_new_statement():
    include = previous_state(genresAny=[35])
    assert flags("refine", {"genresNone": [35]}, include) == (True, False)  # 코미디 포함 → 빼줘
    assert flags("refine", {"genresAll": [35]}, include) == (True, False)  # 하나라도 → 모두
    assert flags("refine", {"genresNone": [35]}, previous_state(genresNone=[35])) == (
        False,
        False,
    )  # 같은 종류는 이어받음


def test_refine_does_not_count_conditions_that_disappeared_as_new_ones():
    previous = previous_state(genresAny=[18], releaseYearMin=2010)
    assert flags("refine", {}, previous) == (False, False)


def test_refine_years_are_inherited_only_when_they_have_the_same_value():
    previous = previous_state(releaseYearMin=2010)
    assert flags("refine", {"releaseYearMin": 2010}, previous) == (False, False)  # 알려진 한계: 같은 값 재명시
    assert flags("refine", {"releaseYearMin": 2000}, previous) == (False, True)


def test_a_previous_clarification_or_missing_previous_gives_nothing_to_inherit():
    clarify = interpretation(intent="clarify")
    assert flags("refine", {"genresAny": [18]}, clarify) == (True, False)
    assert flags("refine", {"genresAny": [18]}, None) == (True, False)


@pytest.mark.parametrize(
    "source,expected", [("SCREEN_SELECTION", True), ("FINAL_OVERRIDE", True), ("PREVIOUS_INTERPRETATION", False)]
)
def test_screen_genres_are_explicit_but_inherited_ones_are_not(source, expected):
    sources = {"effectiveConditions.genreIds": source}
    assert flags("recommend", {}, None, sources)[0] is expected


def test_the_flag_reaches_the_search_request_and_turns_off_only_that_preference(world):
    prefs = {"genreIds": [GENRE_DRAMA], "ottProviderIds": [OTT1], "eraIds": [ERA_A]}
    fake, client = world(
        [model_output(filters={"genres_any": ["공포"]}), search_picks()], db_result=lambda s: make_result(s, 2, 1, 0.3)
    )
    valid(post(client, body(preferences=prefs)))
    preference = fake.db_calls[0]["preference"]
    assert preference["genre_ids"] == [18] and preference["genre_enabled"] is False  # 이번 질문이 장르를 말했다
    assert preference["era_enabled"] is True  # 시대는 말하지 않아 그대로 켠다
    fake, client = world([model_output(), search_picks()], db_result=lambda s: make_result(s, 2, 1, 0.3 + 0.7))
    valid(post(client, body(preferences=prefs)))
    assert fake.db_calls[0]["preference"]["genre_enabled"] is True


def test_tv_all_genres_switch_through_a_shared_number_turns_off_the_genre_preference(world):
    # Codex 반례(박준우 님 리뷰 2): TV에서 "SF와 코미디 둘 다" → "판타지와 코미디 둘 다"는 번호가 [35, 10765]로 같다
    prefs = {"genreIds": [GENRE_DRAMA], "ottProviderIds": [OTT1], "eraIds": [ERA_A]}
    previous = interpretation(filters={"media": "tv", "genresAll": [35, 10765]})
    output = model_output(intent="refine", filters={"media": "tv", "genres_all": ["판타지", "코미디"]})
    fake, client = world([output, search_picks()], db_result=lambda s: make_result(s, 2, 1, 0.3))
    post(client, body(preferences=prefs, previousInterpretation=previous))  # 검색 요청 본문만 본다
    assert fake.db_calls[0]["filters"]["genres_all"] == [35, 10765]
    assert fake.db_calls[0]["preference"]["genre_enabled"] is False


def test_every_era_choice_of_a_persona_reaches_the_search_with_the_right_preference(world):
    """온보딩의 시기 선택(특정 시대·상관없어요·함께·건너뜀)이 취향 점수로 바르게 바뀐다(화면 확인에서 찾은 503)."""
    expected = {
        "specific": ([ERA_A], [{"from": "2010-01-01", "to": "2019-12-31"}], True),
        "any only": ([ERA_ANY], [], False),
        "any with specific": ([ERA_ANY, ERA_A], [{"from": "2010-01-01", "to": "2019-12-31"}], True),
        "skipped": ([], [], False),
    }
    for name, (eras, ranges, enabled) in expected.items():
        prefs = {"genreIds": [GENRE_DRAMA], "ottProviderIds": [OTT1], "eraIds": eras}
        fake, client = world([model_output(), search_picks()], db_result=lambda s: make_result(s, 2, 1, 0.7))
        valid(post(client, body(preferences=prefs)))
        preference = fake.db_calls[0]["preference"]
        assert (preference["release_date_ranges"], preference["era_enabled"]) == (ranges, enabled), name
        assert preference["genre_enabled"] is True, name  # 시대 선택은 장르 취향에 영향이 없다


# ------------------------------------------------------------------ 장르 추천


def test_genre_search_skips_interpretation_and_records_only_executed_stages(world):
    fake, client = world([search_picks()])
    prefs = {"genreIds": [GENRE_DRAMA], "ottProviderIds": [], "eraIds": []}
    data = valid(post(client, genre_body(preferences=prefs)))
    assert len(fake.gemini_calls) == 1  # 해석(Gemini) 호출 0회: 생성 한 번뿐이다
    assert fake.embed_texts == ["드라마, SF, 스릴러 작품"]
    meta = data["metadata"]
    assert set(meta["execution"]) == {"embedding", "search", "generate"}
    assert meta["promptVersions"] == {"interpret": None, "generate": "gen-v4.4.1", "backfill": None}
    assert (
        data["interpretation"]["intent"] == "recommend"
        and data["interpretation"]["semanticQuery"] == fake.embed_texts[0]
    )
    spec = fake.db_calls[0]
    assert {g["group_option_id"] for g in spec["filter_groups"]} == {uid(101), uid(102), uid(103)}
    assert spec["preference"]["genre_ids"] == [18] and spec["preference"]["genre_enabled"] is False  # 화면 선택은 명시


def test_genre_zero_results_are_a_valid_m1_without_any_gemini_call(world):
    fake, client = world([], db_result=lambda spec: make_result(spec, 0, 0, 0.0))
    data = valid(post(client, genre_body()))
    assert data["recommendations"] == [] and data["messageCode"] == "M1" and fake.gemini_calls == []
    assert data["metadata"]["promptVersions"]["interpret"] is None and "interpret" not in data["metadata"]["execution"]


def test_genre_final_overrides_win_and_the_previous_interpretation_is_ignored(world):
    fake, client = world([search_picks()])
    previous = interpretation(effectiveConditions={"genreIds": [GENRE_SF]})
    payload = genre_body(
        finalOverrides={"genreIds": [GENRE_DRAMA, GENRE_THRILLER, GENRE_SF]}, previousInterpretation=previous
    )
    data = valid(post(client, payload))
    assert data["interpretation"]["semanticQuery"] == "드라마, 스릴러, SF 작품"  # 최종 수정의 순서
    assert data["interpretation"]["conditionSources"]["effectiveConditions.genreIds"] == "FINAL_OVERRIDE"


BAD_GENRE_REQUESTS = {
    "최종 수정 뒤 2개": {"finalOverrides": {"genreIds": SCREEN_GENRES[:2]}},
    "최종 수정이 빈 목록": {"finalOverrides": {"genreIds": []}},
    "최종 수정에 모르는 장르": {"finalOverrides": {"genreIds": [*SCREEN_GENRES[:2], uid(999)]}},
    "화면 목록에 모르는 장르": {"conditions": {"genreIds": [*SCREEN_GENRES[:2], uid(999)]}},
    "화면 장르가 모르는 장르이고 최종 수정이 덮어씀": {
        "conditions": {"genreIds": [*SCREEN_GENRES[:2], uid(999)]},
        "finalOverrides": {"genreIds": SCREEN_GENRES},
    },
    "모르는 상황": {"conditions": {"genreIds": SCREEN_GENRES, "situationIds": [uid(998)]}},
    "모르는 기분": {"conditions": {"genreIds": SCREEN_GENRES, "moodIds": [uid(997)]}},
}


@pytest.mark.parametrize("name", BAD_GENRE_REQUESTS)
def test_genre_requests_that_cannot_make_a_genre_search_stop_before_embedding_and_db(world, name):
    fake, client = world([search_picks()])
    response = post(client, genre_body(**BAD_GENRE_REQUESTS[name]))
    assert response.status_code == 400 and response.json()["error"]["code"] == "COMMON_INVALID_INPUT"
    assert (fake.embed_texts, fake.db_calls, fake.gemini_calls) == ([], [], [])  # 장르 조건 없는 검색으로 흘리지 않는다


def test_genre_situation_and_mood_labels_are_part_of_the_search_sentence(world):
    fake, client = world([search_picks()])
    conditions_ = {"genreIds": SCREEN_GENRES, "situationIds": [SITUATION], "moodIds": [MOOD]}
    valid(post(client, genre_body(conditions=conditions_)))
    assert fake.embed_texts == ["드라마, SF, 스릴러 작품. 상황: 자기 전. 기분: 우울"]


def test_genre_search_sentence_over_the_limit_is_rejected_before_embedding(world):
    labels = {g: "가" * 700 for g in SCREEN_GENRES}
    fake, client = world([search_picks()], labels=labels)
    assert post(client, genre_body()).status_code == 400
    assert fake.embed_texts == [] and fake.db_calls == []


def test_genre_runtime_is_copied_to_both_paths_and_adds_the_tv_notice(world):
    fake, client = world([search_picks()], db_result=short)
    data = valid(post(client, genre_body(conditions={"genreIds": SCREEN_GENRES, "maxRuntimeMinutes": 100})))
    assert fake.db_calls[0]["filters"] == {"runtime_max": 100}
    assert data["interpretation"]["filters"] == {"runtimeMax": 100}
    assert data["notice"] == TV_EXCLUDED_NOTICE


def test_genre_watched_list_is_added_only_when_the_final_flag_is_true(world):
    watched = uid(7, 4)
    fake, client = world([search_picks()])
    valid(post(client, genre_body(excludedContentIds=[EXCLUDED], watchedContentIds=[watched])))
    assert fake.db_calls[0]["excluded_content_ids"] == [EXCLUDED]
    fake, client = world([search_picks()])
    valid(
        post(
            client,
            genre_body(
                excludedContentIds=[EXCLUDED], watchedContentIds=[watched], finalOverrides={"excludeWatched": True}
            ),
        )
    )
    assert fake.db_calls[0]["excluded_content_ids"] == [EXCLUDED, watched]


def test_genre_interpreted_never_has_an_interpretation_metrics_record():
    request = RagRequest.model_validate(genre_body())
    interpreted = genre_interpreted(
        request, catalog()["data"] | {"genres": {g: NAMES[g] for g in SCREEN_GENRES}, "situations": {}, "moods": {}}
    )
    assert interpreted.metrics is None and interpreted.ignored == []


# ------------------------------------------------------------------ 실패 구분


@pytest.mark.parametrize(
    "error,status",
    [
        (SearchError(504, "AI_TIMEOUT"), 504),
        (SearchError(503, "COMMON_SERVICE_UNAVAILABLE"), 503),
        (SearchError(503, "MAPPING_VERSION_MISMATCH"), 503),
        (SearchError(400, "UNKNOWN_OR_INACTIVE_OPTION"), 400),
    ],
)
def test_search_failures_keep_their_own_status_and_are_not_turned_into_zero_results(world, error, status):
    fake, client = world([model_output()], db_error=error)
    response = post(client, body())
    assert response.status_code == status and response.json()["error"]["code"] == error.code
    assert len(fake.gemini_calls) == 1  # 생성까지 가지 않는다


def test_a_response_that_breaks_the_search_contract_is_a_503(world):
    fake, client = world([model_output()], db_result=lambda spec: {**make_result(spec, 2, 1, 0.0), "status": "PARTIAL"})
    assert post(client, body()).status_code == 503


def test_embedding_failure_stops_before_the_database(world):
    fake, client = world([model_output()], embed_status=400)
    assert post(client, body()).status_code == 502
    assert fake.db_calls == []
