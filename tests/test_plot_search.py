"""채팅 줄거리 찾기(공통 스키마 5.2절, docs #184·PR #187, 결정 L-290·L-291·L-293) 시험.

Gemini·임베딩·content·DB 함수는 모두 가짜이고 합성 데이터만 쓴다(외부 호출 없음). 계약 5.2절 "검증" 목록의 경우를
하나씩 둔다. 스위치 PLOT_SEARCH_ENABLED는 기본 꺼짐이고, 켜려면 제외 칸·변경 표시 스위치가 함께 켜져 있어야 한다.
"""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import followup, interpret, plot_search
from app.config import Settings, get_settings
from app.main import app
from app.messages import FALLBACK_REASON, ZERO_NOTICE, shortage_notice
from app.schemas import RagRequest, RagResponse
from tests.test_followup import add, drop, put, user_of, wire
from tests.test_interpret import model_output
from tests.test_rag_api import TOKEN, body, interpretation
from tests.test_recommend import gen, pick
from tests.test_retrieval import World, tv_result
from tests.test_search_v2 import EXCLUDED, OTT1, make_result, uid

PROMPTS = Path(interpret.__file__).parent / "prompts"
PLOT = "지금 형사와 옛날 형사가 무전기로 사건을 푸는 드라마"
ASK = "지금 형사랑 옛날 형사가 무전기로 사건을 푸는 드라마 뭐였지?"
WATCHED = uid(7, 4)


def found(spec, relevance=3, famous=1):
    return make_result(spec, relevance, famous, 0.0)


def plot_output(semantic=PLOT, **changes):
    """첫 요청(interp-v3.5)의 찾기 해석 출력."""
    return model_output(**{"intent": "title_search", "semantic_query": semantic, "find_by": "plot", **changes})


def find_reply(*keys, reason="형사 둘이 무전기로 사건을 푸는 내용이에요."):
    return {"items": [{"content_key": key, "reason": reason} for key in keys]}


TOP3 = ("movie:101", "movie:102", "movie:103")


def plot_state(**changes):
    """저장된 찾기 해석(RECOMMEND 또는 CONDITION_NOTICE에 intent=title_search로 저장된 것)."""
    return interpretation(intent="title_search", semanticQuery=PLOT, **changes)


@pytest.fixture
def world(tmp_path, monkeypatch):
    def start(replies, plot=True, db_result=found, **settings):
        fake = World(tmp_path, monkeypatch, replies, db_result=db_result)
        values = {
            "search_enabled": True,
            "condition_notice_enabled": True,
            "condition_limit_notice_enabled": True,
            "exclusion_filters_enabled": True,
            "followup_marks_enabled": True,
            "plot_search_enabled": plot,
            "max_attempts": 1,
            **settings,
        }
        config = Settings(
            _env_file=None,
            mock_mode=False,
            internal_service_token=TOKEN,
            gemini_api_key="synthetic",
            content_base_url="http://content.test",
            pg_dsn="postgresql://synthetic",
            mapping_file=fake.mapping,
            **values,
        )
        app.dependency_overrides[get_settings] = lambda: config
        app.state.genai_transport = httpx.MockTransport(fake.gemini)
        app.state.embedding_transport = httpx.MockTransport(fake.embedding)
        app.state.catalog_transport = httpx.MockTransport(fake.content)
        app.state.genai_sleep = fake.sleep
        app.state.embedding_sleep = fake.sleep
        app.state.catalog_cache = None
        return fake, TestClient(app)

    yield start
    app.dependency_overrides.clear()
    for name in ("genai_transport", "embedding_transport", "catalog_transport", "genai_sleep", "embedding_sleep"):
        if hasattr(app.state, name):
            delattr(app.state, name)
    app.state.catalog_cache = None
    get_settings.cache_clear()


def post(client, payload):
    return client.post("/internal/v1/recommendations", json=payload, headers={"X-Internal-Token": TOKEN})


def valid(response) -> dict:
    assert response.status_code == 200, response.text
    data = response.json()
    RagResponse.model_validate(data)
    return data


def system_of(fake, n=0) -> str:
    return fake.gemini_calls[n]["systemInstruction"]["parts"][0]["text"]


# ------------------------------------------------------------------ 스위치와 프롬프트


def test_switch_is_off_by_default_and_needs_the_two_interpretation_switches(monkeypatch):
    monkeypatch.delenv("PLOT_SEARCH_ENABLED", raising=False)
    assert Settings(_env_file=None).plot_search_enabled is False
    for exclusion, marks in ((False, False), (True, False), (False, True)):
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                plot_search_enabled=True,
                exclusion_filters_enabled=exclusion,
                followup_marks_enabled=marks,
            )
    assert Settings(
        _env_file=None, plot_search_enabled=True, exclusion_filters_enabled=True, followup_marks_enabled=True
    ).plot_search_enabled


def test_new_prompts_only_add_lines_to_the_current_ones():
    """v3.4 → v3.5, v1.2 → v1.3 모두 `find_by` 칸 설명 한 줄만 더했다(v3.5의 줄에는 배경 문장이 붙어 있다).

    기존 줄은 하나도 고치지 않는다. 회귀 측정(12/13)에서 설명 줄을 고친 것과 후속 프롬프트의 배경 규칙이 줄거리와
    관계없는 문항의 해석을 바꿨다(L-296).
    """
    cases = (
        ("interp-v3.4", "interp-v3.5", ["- find_by:"]),
        ("interp-change-v1.2", "interp-change-v1.3", ["- find_by:"]),
    )
    for before, after, starts in cases:
        old = (PROMPTS / f"{before}.txt").read_text().splitlines()
        new = (PROMPTS / f"{after}.txt").read_text().splitlines()
        added = [line for line in new if line not in old]
        assert [line for line in new if line in old] == old  # 기존 줄은 순서까지 그대로
        assert len(added) == len(starts) and all(
            line.startswith(start) for line, start in zip(added, starts, strict=True)
        )
        assert all("title_search" in line for line in added)


def test_follow_up_prompt_v1_4_only_adds_the_after_find_line():
    """v1.3 → v1.4는 `after_find` 칸 설명 한 줄만 더했다. 기존 줄은 순서까지 그대로다(L-307)."""
    old = (PROMPTS / "interp-change-v1.3.txt").read_text().splitlines()
    new = (PROMPTS / "interp-change-v1.4.txt").read_text().splitlines()
    added = [line for line in new if line not in old]
    assert [line for line in new if line in old] == old
    assert len(added) == 1 and added[0].startswith("- after_find:")
    assert new[new.index(added[0]) - 1].startswith("- find_by:")
    assert "<이전 요청>" in added[0] and followup.AFTER_FIND_NOTE.startswith("<이전 요청>")


def test_follow_up_prompts_v1_5_and_v1_6_only_change_the_people_line():
    """v1.3 → v1.5, v1.4 → v1.6은 `people` 칸 설명 한 줄만 고쳤다. 나머지 줄은 순서까지 그대로다.

    후속 해석이 제작사 이름("마블")을 인물 조건에 적어 0건이 되던 문제(12/15 prod 제보)를 막는 문장이다.
    """
    for before, after in (("interp-change-v1.3", "interp-change-v1.5"), ("interp-change-v1.4", "interp-change-v1.6")):
        old = (PROMPTS / f"{before}.txt").read_text().splitlines()
        new = (PROMPTS / f"{after}.txt").read_text().splitlines()
        changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
        assert len(changed) == 1
        was, now = changed[0]
        assert was.startswith("- people:") and now.startswith(was)  # 기존 문장 뒤에 덧붙이기만 했다
        assert "사람의 이름만" in now and "semantic_query" in now


def test_new_prompts_are_used_only_when_the_switch_is_on():
    plain = RagRequest.model_validate(body())
    flagged = RagRequest.model_validate(body(previousInterpretation=interpretation(), previousChangeNotApplied=True))
    assert interpret.prompt_parts(True)[0] == "interp-v3.4"
    assert interpret.prompt_parts(True, True)[:2] == ("interp-v3.5", interpret.PLOT_SYSTEM)
    assert interpret.prompt_parts(False, True)[0] == "interp-v3.2.1"  # 제외 칸 프롬프트가 아니면 바꾸지 않는다
    plain_schema, plot_schema = interpret.prompt_parts(True)[2], interpret.prompt_parts(True, True)[2]
    assert set(plot_schema["properties"]) - set(plain_schema["properties"]) == {"find_by"}  # 칸 하나만 더 있다
    assert (
        plot_schema["properties"]["find_by"]["enum"] == ["title", "plot", "none"]
        and "find_by" in plot_schema["required"]
    )
    assert "find_by" not in plain_schema["properties"] and "find_by" not in followup.response_schema(True)["properties"]
    assert set(followup.response_schema(True, True)["properties"]) - set(
        followup.response_schema(True)["properties"]
    ) == {"find_by"}
    assert followup.response_schema(False, True) == followup.RESPONSE_SCHEMA
    assert followup.prompt_version(plain, True, True) == "interp-change-v1.5"
    assert followup.prompt_version(flagged, True, True) == "interp-change-v1.5.1"
    assert followup.prompt_version(plain, True) == "interp-change-v1.2"
    assert followup.system(with_exclusions=True, plot=True).startswith(followup.PLOT_RULES)
    assert followup.system(with_exclusions=True, plot=True).removeprefix(followup.PLOT_RULES) == followup.system(
        with_exclusions=True
    ).removeprefix(followup.EXCLUSION_RULES)
    assert followup.system(with_exclusions=False, plot=True) == followup.system()


def test_switch_on_sends_the_new_first_request_prompt(world):
    fake, client = world([plot_output(), find_reply(*TOP3)])
    data = valid(post(client, body(query=ASK)))
    assert (
        system_of(fake).startswith(interpret.PLOT_SYSTEM[:200])
        and "interp-v3.5" == data["metadata"]["promptVersions"]["interpret"]
    )


# ------------------------------------------------------------------ 찾기 결과


def test_plot_search_answers_with_the_top_three_and_keeps_the_title_search_intent(world):
    fake, client = world([plot_output(), find_reply(*TOP3)], db_result=lambda spec: found(spec, 5, 2))
    data = valid(post(client, body(query=ASK)))
    assert data["responseType"] == "RECOMMEND" and data["interpretation"]["intent"] == "title_search"
    assert [r["contentId"] for r in data["recommendations"]] == [uid(1, 4), uid(2, 4), uid(3, 4)]  # 관련도 1~3위
    assert data["messageCode"] is None and data["aiGenerated"] is True and data["notice"] is None
    assert data["interpretation"]["semanticQuery"] == PLOT and fake.embed_texts == [PLOT]
    assert data["metadata"]["promptVersions"]["generate"] == "find-v1"
    assert system_of(fake, 1) == plot_search.FIND_SYSTEM and len(fake.gemini_calls) == 2  # 보충 없음
    sent = fake.gemini_calls[1]["contents"][0]["parts"][0]["text"]
    assert "movie:121" not in sent  # 유명작 후보는 문구 작성에도 보내지 않는다


def test_ott_choice_watched_history_and_taste_do_not_narrow_the_search(world):
    fake, client = world([plot_output(), find_reply(*TOP3)])
    payload = body(
        query=ASK,
        preferences={"genreIds": [], "ottProviderIds": [OTT1], "eraIds": []},
        conditions={"excludeWatched": True},
        excludedContentIds=[EXCLUDED],
        watchedContentIds=[WATCHED],
    )
    data = valid(post(client, payload))
    spec = fake.db_calls[0]
    assert spec["ott_provider_ids"] == []  # 회원의 OTT에 없는 작품도 찾는다
    assert spec["excluded_content_ids"] == [EXCLUDED]  # 시청 이력은 빼지 않고 확정 제외만
    assert spec["preference"]["genre_enabled"] is False and spec["preference"]["era_enabled"] is False
    effective = data["interpretation"]["effectiveConditions"]
    assert "excludeWatched" not in effective
    assert "effectiveConditions.excludeWatched" not in data["interpretation"]["conditionSources"]


def test_one_card_has_the_shortage_notice_and_zero_cards_is_m1(world):
    fake, client = world([plot_output(), find_reply("movie:101")], db_result=lambda spec: found(spec, 1, 0))
    data = valid(post(client, body(query=ASK)))
    assert len(data["recommendations"]) == 1 and data["shortage"] and data["notice"] == shortage_notice(1)
    fake, client = world([plot_output()], db_result=lambda spec: found(spec, 0, 0))
    data = valid(post(client, body(query=ASK)))
    assert (data["recommendations"], data["messageCode"], data["notice"]) == ([], "M1", ZERO_NOTICE)
    assert data["interpretation"]["intent"] == "title_search" and len(fake.gemini_calls) == 1


def test_card_text_failing_for_one_work_keeps_its_place_with_the_fixed_text(world):
    fake, client = world([plot_output(), find_reply("movie:101", "movie:103")])
    data = valid(post(client, body(query=ASK)))
    assert [r["contentId"] for r in data["recommendations"]] == [uid(1, 4), uid(2, 4), uid(3, 4)]
    assert data["recommendations"][1]["reason"] == FALLBACK_REASON
    assert (data["aiGenerated"], data["messageCode"]) == (False, None)


def test_card_text_too_long_for_one_work_is_the_same_partial_failure(world):
    reply = find_reply(*TOP3)
    reply["items"][2]["reason"] = "가" * 80
    fake, client = world([plot_output(), reply])
    data = valid(post(client, body(query=ASK)))
    assert data["recommendations"][2]["reason"] == FALLBACK_REASON and data["messageCode"] is None


@pytest.mark.parametrize(
    "broken",
    [
        {"content_key": "movie:102", "reason": None},  # 문구가 null
        {"content_key": "movie:102"},  # 문구 칸이 없음
        {"reason": "작품 키가 없는 문구예요."},  # 어느 작품인지 알 수 없음
        "movie:102",  # 항목이 객체가 아님
    ],
)
def test_one_malformed_item_does_not_throw_away_the_other_card_texts(world, broken):
    """PR #111 리뷰: 한 항목의 모양이 틀려도 나머지 문구와 순서는 지키고 그 카드만 고정 문구다."""
    reply = find_reply(*TOP3)
    reply["items"][1] = broken
    fake, client = world([plot_output(), reply])
    data = valid(post(client, body(query=ASK)))
    assert [r["contentId"] for r in data["recommendations"]] == [uid(1, 4), uid(2, 4), uid(3, 4)]
    reasons = [r["reason"] for r in data["recommendations"]]
    assert reasons[1] == FALLBACK_REASON and FALLBACK_REASON not in (reasons[0], reasons[2])
    assert (data["aiGenerated"], data["messageCode"]) == (False, None)


def test_every_item_malformed_is_m5(world):
    reply = {"items": [{"content_key": key, "reason": None} for key in TOP3]}
    fake, client = world([plot_output(), reply])
    data = valid(post(client, body(query=ASK)))
    assert {r["reason"] for r in data["recommendations"]} == {FALLBACK_REASON}
    assert (data["aiGenerated"], data["messageCode"]) == (False, "M5")


@pytest.mark.parametrize("reply", [{"items": "x"}, httpx.Response(500, json={})])
def test_card_text_failing_for_every_work_is_m5(world, reply):
    fake, client = world([plot_output(), reply])
    data = valid(post(client, body(query=ASK)))
    assert len(data["recommendations"]) == 3
    assert {r["reason"] for r in data["recommendations"]} == {FALLBACK_REASON}
    assert (data["aiGenerated"], data["messageCode"]) == (False, "M5")


def test_a_guessed_title_is_not_used_as_a_reference_work(world):
    fake, client = world([plot_output(reference_titles=["시그널"]), find_reply(*TOP3)])
    data = valid(post(client, body(query=ASK)))
    assert data["responseType"] == "RECOMMEND" and "referenceTitles" not in data["interpretation"]["filters"]
    assert "reference_titles" not in fake.db_calls[0]


# ------------------------------------------------------------------ 제목만 말한 요청과 스위치 꺼짐


@pytest.mark.parametrize("semantic", ["", "기생충", "기생충 영화"])
def test_title_request_keeps_the_title_search_unavailable_answer_whatever_the_sentence(world, semantic):
    """모델이 제목으로 찾는 요청(find_by=title)이라고 답하면 검색 문장에 무엇을 썼든 기존 안내다."""
    fake, client = world([plot_output(semantic=semantic, find_by="title", reference_titles=["기생충"])])
    data = valid(post(client, body(query="기생충 찾아줘")))
    assert (data["responseType"], data["messageCode"]) == ("OUT_OF_SCOPE", "TITLE_SEARCH_UNAVAILABLE")
    assert fake.db_calls == [] and fake.embed_texts == []


@pytest.mark.parametrize("answer", ["none", "PLOT", None, "missing"])
def test_title_search_without_a_plot_answer_is_not_searched(world, answer):
    """칸이 없거나 plot이 아니면 찾기로 보지 않는다(엉뚱한 카드를 내지 않는 쪽)."""
    output = plot_output()
    if answer == "missing":
        del output["find_by"]
    else:
        output["find_by"] = answer
    fake, client = world([output])
    data = valid(post(client, body(query=ASK)))
    assert data["messageCode"] == "TITLE_SEARCH_UNAVAILABLE" and fake.db_calls == []


@pytest.mark.parametrize("semantic", ["기생충", " 기생충 ", "기생충!"])
def test_title_written_into_the_search_sentence_is_caught_by_the_safety_check(world, semantic):
    """모델이 plot이라고 답했어도 검색 문장이 말한 제목 그대로면 제목으로 찾는 요청이다."""
    fake, client = world([plot_output(semantic=semantic, reference_titles=["기생충"])])
    data = valid(post(client, body(query="기생충 찾아줘")))
    assert data["messageCode"] == "TITLE_SEARCH_UNAVAILABLE" and fake.db_calls == []


def test_title_search_with_the_switch_off_is_the_old_answer(world):
    fake, client = world([plot_output()], plot=False)
    data = valid(post(client, body(query=ASK)))
    assert (data["responseType"], data["messageCode"]) == ("OUT_OF_SCOPE", "TITLE_SEARCH_UNAVAILABLE")
    assert fake.db_calls == [] and data["metadata"]["promptVersions"]["interpret"] == "interp-v3.4"


# ------------------------------------------------------------------ 후속 요청


def test_show_three_more_keeps_finding_and_excludes_what_was_shown(world):
    shown = [uid(31, 4), uid(32, 4), uid(33, 4)]  # 이 대화에서 이미 보여 준 작품(가짜 검색은 다른 작품을 돌려준다)
    fake, client = world([wire(semantic_query=PLOT), find_reply("movie:104", "movie:105", "movie:106")],
                         db_result=lambda spec: found(spec, 6, 1))  # fmt: skip
    payload = body(query="다른 3개 보기", previousInterpretation=plot_state(), excludedContentIds=shown)
    data = valid(post(client, payload))
    assert data["interpretation"]["intent"] == "title_search" and data["interpretation"]["semanticQuery"] == PLOT
    assert fake.db_calls[0]["excluded_content_ids"] == shown and fake.db_calls[0]["ott_provider_ids"] == []
    assert data["metadata"]["promptVersions"] == {
        "interpret": "interp-change-v1.6",
        "generate": "find-v1",
        "backfill": None,
    }


def test_narrowing_after_a_find_keeps_finding(world):
    output = wire(intent="refine", detail_intent="change", set=[put("country", "KR")], semantic_query=PLOT)
    fake, client = world([output, find_reply(*TOP3)])
    data = valid(post(client, body(query="한국 드라마였던 것 같아", previousInterpretation=plot_state())))
    assert data["interpretation"]["intent"] == "title_search"
    assert data["interpretation"]["filters"]["countries"] == ["KR"]


def test_a_new_request_after_a_find_goes_back_to_recommendation(world):
    output = wire(intent="recommend", detail_intent="new", semantic_query="웃긴 예능")
    fake, client = world([output, gen(pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))],
                         db_result=lambda spec: make_result(spec, 2, 1, 0.0))  # fmt: skip
    data = valid(post(client, body(query="예능 추천해줘", previousInterpretation=plot_state())))
    assert data["interpretation"]["intent"] == "recommend"
    assert data["metadata"]["promptVersions"]["generate"] == "gen-v4.4.1"


RECOMMEND3 = (pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))


def test_the_after_find_prompt_and_answer_field_are_used_only_right_after_a_find():
    """직전이 찾기 결과인 요청만 v1.4와 `after_find` 칸을 쓴다. 다른 후속 요청은 v1.3 그대로다(L-307).

    모든 후속 요청에 칸과 설명을 더한 판은 찾기와 관계없는 문항의 표시를 바꿨다(12/14 회귀 740행에서 6문항).
    """
    plain = RagRequest.model_validate(body(previousInterpretation=interpretation()))
    flagged = RagRequest.model_validate(body(previousInterpretation=interpretation(), previousChangeNotApplied=True))
    usual, after = followup.response_schema(True, True), followup.response_schema(True, True, True)
    assert usual == followup.PLOT_RESPONSE_SCHEMA and "after_find" not in usual["properties"]
    assert set(after["properties"]) - set(usual["properties"]) == {"after_find"}
    assert after["properties"]["after_find"]["enum"] == ["find", "recommend", "none"]
    assert after["required"] == [*usual["required"], "after_find"]
    assert followup.prompt_version(plain, True, True, True) == "interp-change-v1.6"
    assert followup.prompt_version(flagged, True, True, True) == "interp-change-v1.6.1"
    assert followup.system(with_exclusions=True, plot=True, after_find=True).startswith(followup.AFTER_FIND_RULES)
    assert followup.system(with_exclusions=True, plot=True).startswith(followup.PLOT_RULES)
    # 스위치가 꺼져 있거나 제외 칸 형식이 아니면 직전이 찾기여도 지금 것 그대로다
    assert followup.response_schema(True, False, True) == followup.EXCLUSION_RESPONSE_SCHEMA
    assert followup.response_schema(False, True, True) == followup.RESPONSE_SCHEMA
    assert followup.prompt_version(plain, True, False, True) == "interp-change-v1.2"
    assert "after_find" not in interpret.prompt_parts(True, True)[2]["properties"]  # 첫 요청 형식에는 없다


def test_a_follow_up_that_is_not_after_a_find_is_sent_exactly_as_before(world):
    fake, client = world([wire(find_by="none"), gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    data = valid(post(client, body(query="다른 거", previousInterpretation=interpretation())))
    call = fake.gemini_calls[0]
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.5"
    assert call["generationConfig"]["responseSchema"] == followup.PLOT_RESPONSE_SCHEMA
    assert system_of(fake).startswith(followup.PLOT_RULES) and "after_find" not in system_of(fake)
    assert "<이전 요청>" not in user_of(fake)


def test_the_model_is_told_the_previous_request_was_a_find_only_after_a_find(world):
    fake, client = world([wire(semantic_query=PLOT, find_by="none", after_find="find"), find_reply(*TOP3)])
    valid(post(client, body(query="다른 3개 보기", previousInterpretation=plot_state())))
    assert user_of(fake).splitlines()[-1] == followup.AFTER_FIND_NOTE
    assert system_of(fake).startswith(followup.AFTER_FIND_RULES)
    assert fake.gemini_calls[0]["generationConfig"]["responseSchema"] == followup.AFTER_FIND_RESPONSE_SCHEMA
    # 직전이 일반 추천이면 입력은 지금과 같다(한 줄을 더하지 않는다)
    fake, client = world([wire(find_by="none", after_find="none"), gen(*RECOMMEND3)],
                         db_result=lambda spec: make_result(spec, 2, 1, 0.0))  # fmt: skip
    valid(post(client, body(query="다른 거", previousInterpretation=interpretation())))
    assert "<이전 요청>" not in user_of(fake) and user_of(fake).splitlines()[-1].startswith("<직전 안내>")


def test_switch_off_never_adds_the_previous_request_line(world):
    output = wire(semantic_query=PLOT)
    fake, client = world([output, gen(*RECOMMEND3)], plot=False, db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    valid(post(client, body(query="다른 3개 보기", previousInterpretation=plot_state())))
    assert "<이전 요청>" not in user_of(fake)
    assert "after_find" not in fake.gemini_calls[0]["generationConfig"]["responseSchema"]["properties"]


def test_a_recommendation_request_after_a_find_leaves_the_find(world):
    """모델이 조건 변경으로 표시했어도 `after_find`가 recommend면 새 요청이다(5.2절 "새 요청", L-307)."""
    output = wire(intent="refine", detail_intent="change", set=[add("genres_any", "코미디")],
                  semantic_query="코미디 영화", find_by="none", after_find="recommend")  # fmt: skip
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    previous = plot_state(filters={"media": "tv", "countries": ["KR"]})
    preferences = {"genreIds": [], "ottProviderIds": [OTT1], "eraIds": []}
    payload = body(query="그냥 코미디로 골라 줘", previousInterpretation=previous, preferences=preferences)
    data = valid(post(client, payload))
    state = data["interpretation"]
    assert data["responseType"] == "RECOMMEND" and state["intent"] == "recommend"
    assert state["semanticQuery"] == "코미디 영화"
    assert "media" not in state["filters"] and "countries" not in state["filters"]  # 찾기의 조건을 잇지 않는다
    assert state["filters"]["genresAny"]  # 이번 문장이 말한 장르만
    assert data["metadata"]["promptVersions"] == {
        "interpret": "interp-change-v1.6",
        "generate": "gen-v4.4.1",
        "backfill": None,
    }
    assert fake.db_calls[0]["ott_provider_ids"] == [OTT1]  # 일반 추천의 검색 입력이다(회원의 OTT로 거른다)


@pytest.mark.parametrize("semantic", [PLOT, PLOT + " ", ""])
def test_leaving_a_find_does_not_search_with_the_old_plot(world, semantic):
    """모델이 이전 줄거리를 검색 문장으로 그대로 쓰거나 비우면 이번 사용자 문장으로 검색한다(L-307 ②)."""
    output = wire(detail_intent="same_again", semantic_query=semantic, find_by="none", after_find="recommend")
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    data = valid(post(client, body(query="됐고 볼 만한 거 골라 줘", previousInterpretation=plot_state())))
    assert data["interpretation"]["intent"] == "recommend"
    assert data["interpretation"]["semanticQuery"] == "됐고 볼 만한 거 골라 줘"


@pytest.mark.parametrize("detail", ["new", "restart"])
def test_a_new_request_after_a_find_does_not_search_with_the_old_plot_either(world, detail):
    """모델이 스스로 새 요청이라고 표시하고도 이전 줄거리를 검색 문장으로 쓰면 사용자 문장으로 검색한다."""
    output = wire(intent="recommend", detail_intent=detail, semantic_query=PLOT, find_by="none", after_find="recommend")
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    data = valid(post(client, body(query="볼 만한 작품 몇 편만 골라 줘", previousInterpretation=plot_state())))
    assert data["interpretation"]["intent"] == "recommend"
    assert data["interpretation"]["semanticQuery"] == "볼 만한 작품 몇 편만 골라 줘"


def test_a_new_request_after_a_recommendation_keeps_the_sentence_the_model_wrote(world):
    """직전이 찾기가 아니면 이 규칙을 쓰지 않는다(일반 후속 요청은 지금과 같다)."""
    output = wire(
        intent="recommend", detail_intent="new", semantic_query="잔잔한 영화", find_by="none", after_find="none"
    )
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    data = valid(post(client, body(query="아무거나 골라 줘", previousInterpretation=interpretation())))
    assert data["interpretation"]["semanticQuery"] == "잔잔한 영화"


def test_leaving_a_find_works_when_the_model_writes_recommend_with_a_same_again_mark(world):
    """모델이 intent는 recommend, 세부 의도는 다시 보여 주기로 어긋나게 써도 새 요청으로 돌아간다(12/14 실제 답)."""
    output = wire(intent="recommend", detail_intent="same_again", semantic_query=PLOT, find_by="none",
                  after_find="recommend")  # fmt: skip
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    previous = plot_state(filters={"media": "movie"}, conditionSources={"filters.media": "CURRENT_TEXT"})
    data = valid(post(client, body(query="됐고 볼 만한 거 골라 줘", previousInterpretation=previous)))
    state = data["interpretation"]
    assert state["intent"] == "recommend" and state["filters"] == {}
    assert state["semanticQuery"] == "됐고 볼 만한 거 골라 줘"


@pytest.mark.parametrize("answer", ["find", "none", "RECOMMEND", None, "missing"])
def test_only_the_recommend_answer_leaves_the_find(world, answer):
    output = wire(intent="refine", detail_intent="change", set=[put("country", "KR")], semantic_query=PLOT)
    if answer != "missing":
        output["after_find"] = answer
    fake, client = world([output, find_reply(*TOP3)])
    data = valid(post(client, body(query="한국 드라마였던 것 같아", previousInterpretation=plot_state())))
    assert data["interpretation"]["intent"] == "title_search"
    assert data["interpretation"]["filters"]["countries"] == ["KR"]


def test_the_recommend_answer_is_ignored_when_the_previous_request_was_not_a_find(world):
    output = wire(intent="refine", detail_intent="change", set=[put("country", "KR")],
                  semantic_query="잔잔한 영화", find_by="none", after_find="recommend")  # fmt: skip
    fake, client = world([output, gen(*RECOMMEND3)], db_result=lambda spec: make_result(spec, 2, 1, 0.0))
    previous = interpretation(intent="refine", filters={"media": "movie"})
    data = valid(post(client, body(query="한국 걸로", previousInterpretation=previous)))
    state = data["interpretation"]
    assert state["intent"] == "refine" and state["filters"]["media"] == "movie"  # 이전 조건을 그대로 잇는다
    assert state["filters"]["countries"] == ["KR"]


@pytest.mark.parametrize("detail", ["agree_unclear", "out_of_scope"])
def test_non_search_answers_after_a_find_are_not_turned_into_a_recommendation(world, detail):
    intent = "clarify" if detail == "agree_unclear" else "out_of_scope"
    output = wire(intent=intent, detail_intent=detail, semantic_query="", clarify_question="어떤 작품을 찾으세요?",
                  find_by="none", after_find="recommend")  # fmt: skip
    fake, client = world([output])
    data = valid(post(client, body(query="응", previousInterpretation=plot_state())))
    assert data["responseType"] != "RECOMMEND" and fake.db_calls == []


def test_describing_another_plot_starts_a_new_find_without_the_previous_conditions(world):
    output = wire(
        intent="title_search",
        detail_intent="title_search",
        find_by="plot",
        semantic_query="우주선에서 혼자 남은 우주비행사",
    )
    fake, client = world([output, find_reply(*TOP3)])
    previous = interpretation(filters={"genresAny": [10749]}, semanticQuery="설레는 로맨스")
    data = valid(
        post(client, body(query="우주선에서 혼자 남은 우주비행사 영화 뭐였지", previousInterpretation=previous))
    )
    state = data["interpretation"]
    assert state["intent"] == "title_search" and state["semanticQuery"] == "우주선에서 혼자 남은 우주비행사"
    assert "genresAny" not in state["filters"]  # 이전 추천의 장르를 잇지 않는다


@pytest.mark.parametrize(
    "output",
    [
        wire(intent="title_search", detail_intent="title_search", find_by="title", semantic_query=""),
        # 실제 모델이 낸 모양(12/13): 제목을 검색 문장과 제외 제목 칸에 썼다
        wire(intent="title_search", detail_intent="title_search", find_by="title", semantic_query="기생충",
             set=[{"field": "exclude_titles", "op": "add", "value": ["기생충"]}]),
        wire(intent="title_search", detail_intent="title_search", find_by="title", semantic_query="바닐라 지붕 수첩"),
        wire(intent="title_search", detail_intent="title_search", semantic_query="기생충"),  # 칸이 없음
    ],
)  # fmt: skip
@pytest.mark.parametrize("previous", ["find", "recommend"])
def test_title_follow_up_is_never_searched_and_never_a_condition_notice(world, output, previous):
    saved = (
        plot_state()
        if previous == "find"
        else interpretation(filters={"genresAny": [10749]}, semanticQuery="설레는 로맨스")
    )
    fake, client = world([output])
    data = valid(post(client, body(query="기생충 찾아줘", previousInterpretation=saved)))
    assert (data["responseType"], data["messageCode"]) == ("OUT_OF_SCOPE", "TITLE_SEARCH_UNAVAILABLE")
    assert fake.db_calls == []


def test_previous_find_with_the_switch_off_is_continued_as_a_normal_interpretation(world):
    output = wire(semantic_query=PLOT)
    fake, client = world([output, gen(pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))],
                         plot=False, db_result=lambda spec: make_result(spec, 2, 1, 0.0))  # fmt: skip
    data = valid(post(client, body(query="다른 3개 보기", previousInterpretation=plot_state())))
    assert data["responseType"] == "RECOMMEND" and data["interpretation"]["intent"] == "refine"
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.2"


# ------------------------------------------------------------------ 안내를 거친 줄거리 찾기


def test_unsupported_condition_in_a_find_is_a_notice_that_keeps_the_find_interpretation(world):
    output = plot_output(filters={"media": "tv", "runtime_max": 30})
    fake, client = world([output])
    data = valid(post(client, body(query="TV 프로그램이었고 30분 이내였는데 " + ASK)))
    assert (data["responseType"], data["messageCode"]) == ("CONDITION_NOTICE", "TV_RUNTIME_UNSUPPORTED")
    assert data["interpretation"]["intent"] == "title_search" and fake.db_calls == []


def test_releasing_the_time_after_the_notice_continues_the_find(world):
    saved = plot_state(filters={"media": "tv", "runtimeMax": 30}, effectiveConditions={"maxRuntimeMinutes": 30})
    release = [{**drop("runtime_max"), "quote": "시간 조건은 빼줘"}]
    output = wire(intent="refine", detail_intent="release", release=release, semantic_query=PLOT)
    fake, client = world([output, find_reply("tv:201", "tv:202", "tv:203")], db_result=tv_result)
    payload = body(
        query="시간 조건은 빼줘", previousInterpretation=saved, previousConditionNoticeCode="TV_RUNTIME_UNSUPPORTED"
    )
    data = valid(post(client, payload))
    assert data["responseType"] == "RECOMMEND" and data["interpretation"]["intent"] == "title_search"
    assert "runtimeMax" not in data["interpretation"]["filters"]


def test_target_unspecified_after_a_find_returns_the_find_interpretation_unchanged(world):
    saved = plot_state()
    fake, client = world([wire(intent="refine", detail_intent="agree_unclear", semantic_query=PLOT)])
    payload = body(query="응", previousInterpretation=saved, previousChangeNotApplied=True)
    data = valid(post(client, payload))
    assert (data["responseType"], data["messageCode"]) == ("CONDITION_NOTICE", "CONDITION_TARGET_UNSPECIFIED")
    assert data["interpretation"] == saved and fake.db_calls == []


# ------------------------------------------------------------------ 계약 모델


def test_find_interpretation_is_accepted_wherever_a_recommendation_interpretation_is():
    saved = plot_state(filters={"media": "tv", "runtimeMax": 30}, effectiveConditions={"maxRuntimeMinutes": 30})
    RagRequest.model_validate(body(previousInterpretation=plot_state(), previousChangeNotApplied=True))
    RagRequest.model_validate(body(previousInterpretation=saved, previousConditionNoticeCode="TV_RUNTIME_UNSUPPORTED"))
    title_only = interpretation(intent="title_search", semanticQuery="")
    with pytest.raises(ValidationError):
        RagRequest.model_validate(body(previousInterpretation=title_only, previousChangeNotApplied=True))


def test_recommend_answer_with_a_title_search_needs_a_search_sentence():
    response = {
        "contractVersion": "recommend-rag-v1",
        "responseType": "RECOMMEND",
        "recommendations": [],
        "notice": ZERO_NOTICE,
        "messageCode": "M1",
        "aiGenerated": False,
        "shortage": True,
        "suggestedGenres": [],
        "interpretation": plot_state(),
        "metadata": {
            "resultCount": 0,
            "promptVersions": {"interpret": "interp-v3.5", "generate": None, "backfill": None},
            "modelVersion": "m",
            "mappingVersion": "m",
            "policyVersion": "p",
            "embeddingProfile": None,
            "mock": False,
            "execution": {},
            "ignoredConditions": [],
        },
    }
    RagResponse.model_validate(response)
    response["interpretation"] = interpretation(intent="title_search", semanticQuery="")
    with pytest.raises(ValidationError):
        RagResponse.model_validate(response)


def test_limit_exceeded_after_a_find_returns_the_find_interpretation_unchanged(world):
    saved = plot_state(filters={"people": [f"배우 {n}" for n in range(99)]})
    saved["conditionSources"] = {"filters.people": "CURRENT_TEXT"}
    output = wire(intent="refine", detail_intent="change", set=[put("people", "새 배우 1", "새 배우 2", op="add")])
    fake, client = world([output])
    data = valid(post(client, body(query="새 배우 1이랑 새 배우 2도 나왔어", previousInterpretation=saved)))
    assert (data["responseType"], data["messageCode"]) == ("CONDITION_NOTICE", "CONDITION_LIMIT_EXCEEDED")
    assert data["interpretation"] == saved and fake.db_calls == []


def test_a_change_after_the_not_applied_notice_is_applied_and_continues_the_find(world):
    output = wire(intent="refine", detail_intent="change", set=[put("country", "KR")], semantic_query=PLOT)
    fake, client = world([output, find_reply(*TOP3)])
    payload = body(query="한국 드라마였어", previousInterpretation=plot_state(), previousChangeNotApplied=True)
    data = valid(post(client, payload))
    assert data["responseType"] == "RECOMMEND" and data["interpretation"]["intent"] == "title_search"
    assert data["interpretation"]["filters"]["countries"] == ["KR"]
    assert data["metadata"]["promptVersions"]["interpret"] == "interp-change-v1.6.1"


def test_search_function_v3_also_gets_an_empty_taste():
    from app import search_v3
    from app.candidates import SearchSpec

    spec = SearchSpec(
        query=PLOT, filters={}, conditions={}, excluded_ids=[], preferences=None, genre_explicit=False,
        era_explicit=False, trace="t",
    ).model_copy(update=plot_search.search_spec_update())  # fmt: skip
    taste = search_v3.build_preference(spec, {"genres": {}})
    assert (taste["genre_ids"], taste["country_codes"], taste["clicks"], taste["ignored_content_ids"]) == (
        [],
        [],
        [],
        [],
    )
    assert taste["genre_enabled"] is False
