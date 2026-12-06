"""후속 요청 프롬프트의 예시: 원본(yaml)의 모양과, 요청 상황에 맞는 예시만 붙는지 본다."""

import pytest

from app import followup, prompt_examples, revise
from app.schemas import RagRequest
from tests.test_followup import (  # noqa: F401  (real은 pytest fixture)
    COMEDY,
    EXCLUDE,
    GENRES,
    SCREEN_LABELS,
    body,
    follow,
    go,
    interpretation,
    real,
    system_of,
    user_of,
    wire,
)

# 변경 표시 경로를 켠 상태를 시험한다(tests/conftest.py)
pytestmark = pytest.mark.usefixtures("followup_marks")

EXAMPLES = followup.EXAMPLES
NOTICE, SELECTED = frozenset({"notice"}), frozenset({"selected"})


def numbers(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("예시 ")]


def requests(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("<사용자 요청>")]


def test_the_prompt_file_holds_the_rules_and_no_example():
    # 예시는 원본에만 둔다. 프롬프트 파일은 [예시] 안내 줄에서 끝난다
    assert "<사용자 요청>" not in followup.PROMPT.split("[예시]")[1]
    assert followup.PROMPT.splitlines()[-1].startswith("[예시] ") and followup.PROMPT.endswith("\n")
    assert numbers(followup.PROMPT) == []


def test_every_example_says_why_and_when_it_is_there():
    for item in EXAMPLES:
        assert item["kind"] in prompt_examples.KINDS, item
        assert item["when"] in (prompt_examples.ALWAYS, *prompt_examples.SITUATIONS), item
        assert item["purpose"].strip() and item["request"].strip(), item
        assert set(item) <= {"kind", "when", "purpose", "request", "previous", "selected", "notice", "output"}, item


def test_an_example_is_attached_only_in_the_situation_it_shows():
    # 안내 뒤의 예시는 안내가 있을 때만, 화면 장르의 예시는 화면 장르가 있을 때만 붙는다
    for item in EXAMPLES:
        shown = "selected" if item.get("selected") else ("notice" if item["notice"] != "없음" else "always")
        assert item["when"] == shown, item


@pytest.mark.parametrize("item", EXAMPLES, ids=[item["request"][:20] for item in EXAMPLES])
def test_every_example_output_is_a_valid_mark(item):
    # 예시의 출력은 모델이 따라 하는 본이다. 코드가 받는 형식이고 표시 검사를 통과해야 한다
    marks = revise.parse_wire(item["output"])
    assert revise.check_marks(marks) == []
    assert item["notice"] == "없음" or item["notice"] in revise.NOTICE_TARGETS


@pytest.mark.parametrize("found", [frozenset(), NOTICE, SELECTED, NOTICE | SELECTED])
def test_each_situation_gets_the_rules_and_its_own_examples_numbered_in_order(found):
    text = followup.system(found)
    wanted = [item for item in EXAMPLES if item["when"] == "always" or item["when"] in found]
    assert text.startswith(followup.RULES) and wanted  # 항상 붙는 예시가 있어 [예시] 안내 줄이 비지 않는다
    assert requests(text[len(followup.RULES) :]) == [f"<사용자 요청>{item['request']}</사용자 요청>" for item in wanted]
    assert numbers(text) == [f"예시 {n}" for n in range(1, len(wanted) + 1)]


def test_without_a_situation_given_every_example_is_attached():
    assert followup.system() == followup.system(NOTICE | SELECTED)
    assert len(numbers(followup.system())) == len(EXAMPLES)
    assert len(numbers(followup.system(frozenset()))) < len(numbers(followup.system(NOTICE))) < len(EXAMPLES)


def situations(payload):
    return followup.situations(RagRequest.model_validate(payload), SCREEN_LABELS)


def test_the_situation_is_read_from_the_request_fields_and_not_from_the_sentence():
    chosen = interpretation(intent="refine", filters={"genresAny": [10749]}, effectiveConditions={"genreIds": [COMEDY]})
    assert situations(follow()) == frozenset()
    assert situations(follow(code=EXCLUDE, filters={"excludeTitles": ["어느 날"]})) == NOTICE
    assert situations(body(query="다음", previousInterpretation=chosen)) == SELECTED  # 이전 공개 조건의 장르
    assert situations(follow(conditions={"genreIds": [COMEDY]})) == SELECTED  # 이번 화면에서 고른 장르
    # 문장이 안내나 화면을 말해도 요청의 칸에 없으면 상황이 아니다
    assert situations(follow("방금 안내한 그 조건이랑 화면에서 고른 장르는 빼 줘")) == frozenset()


def test_the_selected_situation_follows_the_genres_the_model_input_shows():
    # 모델 입력의 <선택 조건>은 화면 선택에 최종 수정을 덮은 값이다. 예시도 그 값으로 고른다
    chosen = interpretation(intent="refine", filters={"genresAny": [10749]}, effectiveConditions={"genreIds": [COMEDY]})
    carried = body(query="다음", previousInterpretation=chosen)
    cases = [
        (follow(finalOverrides={"genreIds": [COMEDY]}), True),  # 최종 수정에만 장르가 있다
        (follow(conditions={"genreIds": [COMEDY]}, finalOverrides={"genreIds": []}), False),  # 화면 장르를 지웠다
        (carried | {"finalOverrides": {"genreIds": []}}, False),  # 이전 공개 장르를 지웠다
        (carried | {"conditions": {"genreIds": []}}, False),
        (carried | {"finalOverrides": {"maxRuntimeMinutes": 90}}, True),  # 장르를 말하지 않은 최종 수정은 덮지 않는다
    ]
    for payload, shown in cases:
        request = RagRequest.model_validate(payload)
        text = followup.user_input(request, SCREEN_LABELS)
        assert ("장르: 코미디" in text) is shown, text
        assert followup.situations(request, SCREEN_LABELS) == (SELECTED if shown else frozenset()), payload


def test_the_model_receives_only_the_examples_of_the_request_situation(real):  # noqa: F811
    plain, _ = go(real, wire(), follow())
    after_notice, _ = go(real, wire(), follow(code=EXCLUDE, filters={"excludeTitles": ["어느 날"]}))
    assert system_of(plain) == followup.system(frozenset())
    assert system_of(after_notice) == followup.system(NOTICE)
    assert "<직전 안내>EXCLUDE_TITLE_UNSUPPORTED</직전 안내>" not in system_of(plain).split("[예시]")[1]
    assert "<직전 안내>EXCLUDE_TITLE_UNSUPPORTED</직전 안내>" in system_of(after_notice).split("[예시]")[1]


def test_a_genre_given_only_by_the_final_override_brings_the_selected_example(real):  # noqa: F811
    overridden, _ = go(real, wire(), follow(finalOverrides={"genreIds": GENRES[:1]}))
    cleared, _ = go(real, wire(), follow(conditions={"genreIds": GENRES[:1]}, finalOverrides={"genreIds": []}))
    assert "<선택 조건>장르: " in user_of(overridden) and system_of(overridden) == followup.system(SELECTED)
    assert "장르: " not in user_of(cleared) and system_of(cleared) == followup.system(frozenset())


def test_no_examples_render_as_nothing():
    assert prompt_examples.render([]) == "" and prompt_examples.pick([], NOTICE) == []
