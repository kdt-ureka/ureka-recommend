"""생성 입력·출력 시험 (이슈 #39, PR 3a): 프롬프트 원문, 후보 카드, 출력 스키마, 결과 모양 확인."""

import hashlib
from pathlib import Path

import pytest

from app import generate
from app.generate import (
    BACKFILL_SCHEMA,
    BACKFILL_SYSTEM,
    GEN_SCHEMA,
    GEN_SYSTEM,
    backfill_input,
    card,
    conditions_summary,
    generation_input,
    parse_backfill,
    parse_generation,
)
from app.interpret import representative_id
from tests.fakes import make_candidate, make_set, make_tv

PROMPTS = Path(generate.__file__).parent / "prompts"
# 채택본 gen-v4.1 원문(ureka-ai-docs 인계_프롬프트/gen-v4.1.txt)의 SHA-256. 이 파일을 고치면 안 된다(원문 동일 규칙).
GEN_V41_SHA256 = "40f118d9e58038729c3d8253ee8491427eb6bc88f990d0b07e74815b2566a4d7"
AI_DOCS_GEN = Path(__file__).resolve().parents[2] / "ureka-ai-docs" / "인계_프롬프트" / "gen-v4.1.txt"


def test_gen_prompt_is_the_adopted_original():
    assert hashlib.sha256((PROMPTS / "gen-v4.1.txt").read_bytes()).hexdigest() == GEN_V41_SHA256


@pytest.mark.skipif(not AI_DOCS_GEN.exists(), reason="ureka-ai-docs 사본은 CI에 없다(로컬에서만 원문과 직접 대조)")
def test_gen_prompt_matches_ai_docs_copy_byte_for_byte():
    assert (PROMPTS / "gen-v4.1.txt").read_bytes() == AI_DOCS_GEN.read_bytes()


def test_backfill_prompt_reuses_reason_and_safety_rules_verbatim():
    marker = "[추천 이유]"
    assert GEN_SYSTEM[GEN_SYSTEM.index(marker) :] == BACKFILL_SYSTEM[BACKFILL_SYSTEM.index(marker) :]
    assert "suitable" in BACKFILL_SYSTEM and "고르지 않는다" in BACKFILL_SYSTEM


def walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)


@pytest.mark.parametrize("schema", [GEN_SCHEMA, BACKFILL_SCHEMA])
def test_schema_has_no_empty_string_enum_and_requires_every_property(schema):
    for node in walk(schema):
        if isinstance(node, dict):
            if "enum" in node:  # 실제 Gemini가 빈 문자열 enum을 거절했다(PR #36)
                assert "" not in node["enum"]
            if node.get("type") == "OBJECT":
                assert set(node["required"]) == set(node["properties"])


def test_schema_enums_match_the_contract():
    pick = GEN_SCHEMA["properties"]["picks"]["items"]["properties"]
    assert pick["slot"]["enum"] == ["relevance", "famous"]
    assert pick["evidence"]["items"]["enum"] == ["overview", "tags", "situations", "genres", "runtime", "cast"]
    assert BACKFILL_SCHEMA["properties"]["evidence"]["items"]["enum"] == pick["evidence"]["items"]["enum"]


def test_movie_card_follows_catalog_format():
    c = make_candidate(
        7,
        "famous",
        overview="가" * 300,
        tags=[f"태그{i}" for i in range(10)],
        situations=list("abcde"),
        cast=list("vwxyz"),
    )
    lines = card(c).split("\n")
    assert lines[0] == "- content_key: movie:7 | slot: famous"
    assert lines[1] == "  영화 | 제목: 합성 영화 7 (2007) | 장르: 드라마 | 107분 | 등급: 12 | OTT: 넷플릭스"
    assert lines[2] == "  줄거리: " + "가" * 250  # 줄거리는 250자까지
    assert lines[3] == "  태그: " + ", ".join(f"태그{i}" for i in range(8))  # 태그는 8개까지
    assert lines[4] == "  추천 상황: a, b, c"  # 추천 상황은 3개까지
    assert lines[5] == "  출연: v, w, x / 감독: 감독 가"  # 출연은 3명까지 + 감독 1명


def test_tv_card_uses_seasons_and_producer():
    lines = card(make_tv(9)).split("\n")
    assert lines[1].startswith("  드라마 | 제목: 합성 드라마 9 (2009) | 장르: 드라마 | 2시즌 16화 | 등급: 12")
    assert lines[5].endswith("/ 제작: 감독 가")
    assert "  예능 |" in card(make_tv(9, tv_kind="variety"))
    assert "  TV |" in card(make_tv(9, tv_kind="other"))


def test_card_marks_missing_values_instead_of_inventing():
    c = make_candidate(
        3,
        year=None,
        genres=[],
        runtime_minutes=None,
        rating=None,
        otts=[],
        overview=None,
        tags=[],
        situations=[],
        cast=[],
        crew=None,
    )
    text = card(c)
    assert "(2003)" not in text and "장르: 정보 없음" in text and "러닝타임 정보 없음" in text
    assert "등급: 정보 없음" in text and "OTT: 정보 없음" in text and "출연: 정보 없음" in text
    assert "시즌 정보 없음" in card(make_tv(4, seasons=None, episodes=None))


def test_generation_input_lists_both_slots_and_conditions():
    text = generation_input("비 오는 날 잔잔한 영화", "장르(하나라도): 드라마", make_set(relevance=2, famous=1))
    assert text.startswith(
        "<사용자 요청>비 오는 날 잔잔한 영화</사용자 요청>\n<해석된 조건>장르(하나라도): 드라마</해석된 조건>"
    )
    assert text.index("[관련도 후보]") < text.index("movie:1 | slot: relevance") < text.index("[유명작 후보]")
    assert text.index("[유명작 후보]") < text.index("movie:3 | slot: famous")


def test_generation_input_marks_empty_parts():
    text = generation_input("q", "", make_set(relevance=1, famous=0))
    assert "<해석된 조건>없음</해석된 조건>" in text and text.rstrip().endswith("[유명작 후보]\n(없음)")


def test_backfill_input_has_one_candidate_only():
    text = backfill_input("q", "", make_candidate(4))
    assert text.count("- content_key:") == 1 and "[후보 작품]" in text and "[관련도 후보]" not in text


def test_conditions_summary_is_one_readable_line():
    comedy, horror = representative_id("코미디"), representative_id("공포")
    interpretation = {
        "filters": {
            "media": "series",
            "genresAny": [comedy],
            "genresNone": [horror],
            "runtimeMax": 120,
            "kidsSafe": True,
            "referenceTitles": ["인셉션"],
        },
        "effectiveConditions": {"moodIds": ["m1", "m-unknown"]},
    }
    labels = {"moods": {"m1": "우울"}, "situations": {}, "genres": {}}
    assert conditions_summary(interpretation, labels) == " | ".join(
        [
            "작품 종류: 드라마",
            "장르(하나라도): 코미디",
            "제외 장르: 공포",
            "기분: 우울",
            "러닝타임: 120분 이하",
            "아이와 함께",
            "기준 작품: 인셉션",
        ]
    )
    assert conditions_summary({"filters": {}, "effectiveConditions": {}}) == ""
    assert "러닝타임: 90~120분" in conditions_summary({"filters": {"runtimeMin": 90, "runtimeMax": 120}})
    assert "러닝타임: 90분 이상" in conditions_summary({"filters": {"runtimeMin": 90}})


GOOD_PICK = {
    "content_key": "movie:1",
    "slot": "relevance",
    "reason": "잔잔해서 좋아요.",
    "evidence": ["overview"],
    "matched_conditions": [],
}


def test_parse_generation_accepts_the_expected_shape():
    parsed = parse_generation({"picks": [GOOD_PICK], "notice": None})
    assert (
        parsed.notice is None and parsed.picks[0].content_key == "movie:1" and parsed.picks[0].evidence == ["overview"]
    )
    assert parse_generation({"picks": [], "notice": "조건을 조금 바꿔 보세요."}).notice == "조건을 조금 바꿔 보세요."


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        "text",
        {},
        {"picks": {}, "notice": None},
        {"picks": [], "notice": 3},
        {"picks": []},  # notice 칸 없음
        {"picks": ["x"], "notice": None},
        {"picks": [{**GOOD_PICK, "content_key": 1}], "notice": None},
        {"picks": [{**GOOD_PICK, "reason": None}], "notice": None},
        {"picks": [{**GOOD_PICK, "evidence": "overview"}], "notice": None},
        {"picks": [{**GOOD_PICK, "evidence": ["overview", 3]}], "notice": None},
        {"picks": [{**GOOD_PICK, "matched_conditions": "x"}], "notice": None},
        {"picks": [{k: v for k, v in GOOD_PICK.items() if k != "slot"}], "notice": None},
    ],
)
def test_parse_generation_rejects_wrong_shapes(raw):
    assert parse_generation(raw) is None


def test_parse_backfill():
    ok = parse_backfill({"suitable": True, "reason": "맞아요.", "evidence": ["tags"], "matched_conditions": []})
    assert ok.suitable is True and ok.evidence == ["tags"]
    no = parse_backfill({"suitable": False, "reason": "", "evidence": [], "matched_conditions": []})
    assert no.suitable is False
    for bad in (
        None,
        {},
        {"suitable": "true", "reason": "", "evidence": [], "matched_conditions": []},
        {"suitable": True, "reason": 1, "evidence": [], "matched_conditions": []},
        {"suitable": True, "reason": "x", "evidence": [1], "matched_conditions": []},
    ):
        assert parse_backfill(bad) is None
