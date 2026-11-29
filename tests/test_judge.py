"""판정 도구(eval/judge.py). DB·모델·실제 평가 데이터 없이 가짜 값으로만 본다."""

import csv
import importlib
import io
import json
import shutil
from pathlib import Path

import httpx
import pytest

if not (Path(__file__).resolve().parents[1] / "eval" / "judge.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는 이유는 tests/test_search_eval.py와 같다(로컬과 Docker의 린트 결과가 달라진다).
judge = importlib.import_module("eval.judge")

KEY = "test-key-never-printed"
RUBRIC = {
    "common": "공통 기준",
    "external": "외부 지식 금지",
    "types": {"분위기": "분위기 기준"},
    "template": "Q={{question}} T={{type}} S={{structured}} C={{common}} R={{type_rubric}} E={{external}}"
    " K={{candidates}}",
}
RAW = {
    "media_type": "tv",
    "tv_type": "Scripted",
    "title": "제목",
    "original_title": "",
    "overview": "가" * 2000,
    "situations": "나" * 800,
    "tags": "태그",
    "keywords": "",
    "tagline": "",
    "genre_ids": [10765, 18],
    "major_cast_names": "배우",
    "major_cast_original_names": "",
    "is_adult": False,
    "people": ["배우", "Actor Name", "감독"],
    "countries": ["KR"],
    "original_language": "ko",
    "release_date": "2020-01-01",
    "runtime": None,
    "seasons": 1,
    "episodes": 8,
    "certification": "15",
    "otts": ["netflix"],
}


def question(qid="q1", gold="movie:1", semantic=("따뜻한",), kind="분위기", hard=None):
    query = {"hard_filters": hard or {}, "semantic_elements": list(semantic), "retrieval_query": "검색용 문장"}
    return {
        "qid": qid,
        "question": f"{qid} 질문",
        "question_type": kind,
        "structured_query": json.dumps(query, ensure_ascii=False),
        "relevant_content_keys": gold,
    }


def reply(items, status=200, tokens=(10, 5)):
    body = {
        "candidates": [{"content": {"parts": [{"text": json.dumps({"judgments": items})}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": tokens[0], "candidatesTokenCount": tokens[1]},
    }
    return httpx.Response(status, json=body)


def item(key, score=2, passed=True, violated=False):
    return {
        "content_key": key,
        "relevance_score": score,
        "hard_filter_passed": passed,
        "excluded_element_violated": violated,
    }


def model(handler, cap=10):
    return judge.Gemini(KEY, "m", "budget0", cap, httpx.MockTransport(handler), sleep=lambda _: None)


def asked(request: httpx.Request) -> list[str]:
    """프롬프트의 후보 작품 목록에서 작품 키를 꺼낸다."""
    text = json.loads(request.content)["contents"][0]["parts"][0]["text"]
    return [row["content_key"] for row in json.loads(text.split(" K=", 1)[1])]


def packets(keys):
    return {key: judge.packet(key, RAW) for key in keys}


def work(**changes):
    """조건 확인에 쓰는 작품 속성. 기본은 2020년 한국 TV 드라마(8부작, 15세, 넷플릭스)."""
    return RAW | changes


MOVIE = {"media_type": "movie", "tv_type": "", "genre_ids": [28], "runtime": 110, "seasons": None, "episodes": None}


# ---------------------------------------------------------------- 입력


def test_remaining_drops_gold_and_judged():
    questions = {"q1": question(gold="movie:1|movie:2")}
    pairs = [("q1", "movie:1"), ("q1", "movie:3"), ("q1", "movie:4")]
    assert judge.remaining(pairs, questions, {("q1", "movie:3"): 0}) == [("q1", "movie:4")]


def test_remaining_stops_on_unknown_question():
    with pytest.raises(SystemExit, match="문항 파일에 없는"):
        judge.remaining([("q9", "movie:1")], {"q1": question()}, {})


def test_search_pairs_takes_top_ten(tmp_path):
    keys = [f"movie:{n}" for n in range(1, 21)]
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"qid": "q1", "relevance": keys, "famous": ["tv:1"]}) + "\n", encoding="utf-8")
    assert judge.search_pairs(judge.search_rows(path)) == [("q1", key) for key in keys[:10]]


@pytest.mark.parametrize(
    "lines",
    [
        ['{"qid": "q1"}'],
        ['{"qid": "q1", "relevance": ["bad"]}'],
        ["not json"],
        ["[]"],
        ['{"qid": "q1", "relevance": ["tv:1", "tv:1"]}'],
        ['{"qid": "q1", "relevance": []}', '{"qid": "q1", "relevance": ["tv:1"]}'],
    ],
)
def test_search_rows_rejects_other_shapes_and_repeats(tmp_path, lines):
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="입력 파일이 맞지 않는다"):
        judge.search_rows(path)


def test_load_pairs_rejects_duplicates_and_bad_keys(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("qid,content_key\nq1,movie:1\nq1,movie:1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="두 번"):
        judge.load_pairs(path)
    path.write_text("qid,content_key\nq1,영화1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="작품 키"):
        judge.load_pairs(path)


@pytest.mark.parametrize(
    "change",
    [
        {"common": ""},
        {"types": {}},
        {"types": {"분위기": 3}},
        {"template": "{{question}}"},
        {"template": RUBRIC["template"] + " {{question}}"},
        {"template": RUBRIC["template"] + " {{other}}"},
    ],
)
def test_load_rubric_rejects_incomplete_files(tmp_path, change):
    path = tmp_path / "judge_rubric.json"
    path.write_text(json.dumps(RUBRIC | change, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="입력 파일이 맞지 않는다"):
        judge.load_rubric(path)


def test_load_rubric_accepts_complete_file(tmp_path):
    path = tmp_path / "judge_rubric.json"
    path.write_text(json.dumps(RUBRIC, ensure_ascii=False), encoding="utf-8")
    rubric, sha = judge.load_rubric(path)
    assert rubric["types"] == RUBRIC["types"] and sha == judge.digest(path)


def test_load_rubric_hash_is_of_the_bytes_it_parsed(tmp_path, monkeypatch):
    """읽은 직후 파일이 바뀌어도 검사한 내용과 해시가 같은 바이트에서 나온다(F-J004)."""
    path = tmp_path / "judge_rubric.json"
    path.write_text(json.dumps(RUBRIC | {"common": "바뀐 기준"}, ensure_ascii=False), encoding="utf-8")
    changed = judge.digest(path)
    real = Path.read_bytes

    def read_then_restore(self):
        raw = real(self)
        self.write_text(json.dumps(RUBRIC, ensure_ascii=False), encoding="utf-8")  # 승인된 내용으로 되돌아온 상황
        return raw

    monkeypatch.setattr(Path, "read_bytes", read_then_restore)
    rubric, sha = judge.load_rubric(path)
    monkeypatch.undo()
    assert rubric["common"] == "바뀐 기준" and sha == changed and sha != judge.digest(path)


# ---------------------------------------------------------------- 조건 확인


@pytest.mark.parametrize(
    ("hard", "changes", "expected"),
    [
        ({}, {}, "pass"),
        ({}, {"is_adult": True}, "fail"),
        ({"media_type": "tv"}, {}, "pass"),
        ({"media_type": "movie"}, {}, "fail"),
        ({"media_type": "movie"}, MOVIE, "pass"),
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, {}, "pass"),
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {}, "fail"),
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {"tv_type": "Reality"}, "pass"),
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {"genre_ids": [10764]}, "pass"),  # 장르로도 예능이다
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, {"genre_ids": [10767]}, "fail"),  # 예능은 시리즈가 아니다
        ({"media_type": "tv", "tv_type_any": ["Documentary"]}, {"tv_type": "News"}, "pass"),  # v4: 그 밖은 TV 전체
        ({"media_type": "기타"}, {}, "unknown"),
        ({"genres_any": ["드라마", "코미디"]}, {}, "pass"),
        ({"genres_any": ["코미디"]}, {}, "fail"),
        ({"genres_any": ["스포츠", "드라마"]}, {}, "pass"),  # 모르는 이름이 섞여도 아는 이름으로 통과가 확인된다
        ({"genres_any": ["스포츠", "코미디"]}, {}, "unknown"),  # 모르는 이름 쪽으로 통과했을 수 있다
        ({"genres_any": ["Fantasy"]}, {}, "pass"),  # 영어로 적힌 장르
        ({"genres_all": ["SF", "드라마"]}, {}, "pass"),
        ({"genres_all": ["SF", "코미디"]}, {}, "fail"),
        ({"genres_all": ["SF", "스포츠"]}, {}, "unknown"),
        ({"genres_all": ["코미디", "스포츠"]}, {}, "fail"),  # 아는 이름에서 이미 위반이다
        ({"genres_none": ["코미디"]}, {}, "pass"),
        ({"genres_none": ["드라마"]}, {}, "fail"),
        ({"genres_none": ["스포츠"]}, {}, "unknown"),  # 모르는 이름은 작품에 있는지 알 수 없다
        ({"genres_none": ["스포츠", "드라마"]}, {}, "fail"),  # 아는 이름에서 이미 위반이다
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, {"tv_type": ""}, "unknown"),  # 종류 값이 DB에 없다
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {"tv_type": ""}, "unknown"),
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {"tv_type": "", "genre_ids": [10764]}, "pass"),
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, {"tv_type": "", "genre_ids": [10764]}, "fail"),
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, {"tv_type": "News"}, "fail"),
        ({"media_type": "tv", "tv_type_any": ["Reality"]}, {"tv_type": "News"}, "fail"),
        ({"media_type": "tv"}, {"tv_type": ""}, "pass"),  # TV 전체에는 종류가 필요 없다
        ({"media_type": "tv", "tv_type_any": ["Scripted"]}, MOVIE, "fail"),
        ({"original_language": ""}, {"original_language": ""}, "pass"),  # 빈 문자열은 조건 없음
        ({"original_language": []}, {"original_language": ""}, "pass"),
        ({"original_language": 0}, {}, "unknown"),
        ({"content_group": "documentary"}, {}, "fail"),
        ({"content_group": "documentary"}, {"genre_ids": [99]}, "pass"),
        ({"content_group": "documentary", "genres_any": ["드라마"]}, {}, "pass"),  # v4: 다큐멘터리를 any에 더한다
        ({"content_group": "anime"}, {}, "unknown"),
        ({"runtime_max": 120}, MOVIE, "pass"),
        ({"runtime_max": 100}, MOVIE, "fail"),
        ({"runtime_min": 120}, MOVIE, "fail"),
        ({"runtime_max": 120}, MOVIE | {"runtime": None}, "unknown"),
        ({"runtime_max": 120}, MOVIE | {"runtime": 0}, "unknown"),
        ({"runtime_max": 120, "media_type": "tv", "tv_type_any": ["Scripted"]}, {}, "pass"),  # 규칙 13
        ({"runtime_max": 120, "media_type": "tv"}, {}, "unknown"),  # TV 전체에는 조건이 남고 값이 없다
        ({"seasons_max": 1, "episodes_max": 10}, {}, "pass"),
        ({"episodes_max": 7}, {}, "fail"),
        ({"seasons_min": 2}, {}, "fail"),
        ({"episodes_max": 10}, {"episodes": None}, "unknown"),
        ({"release_year_min": 2020, "release_year_max": 2020}, {}, "pass"),
        ({"release_year_max": 2019}, {}, "fail"),
        ({"release_year_min": 2021}, {}, "fail"),
        ({"release_year_min": 2020, "release_year_max": 2029}, {}, "pass"),  # 2026보다 큰 상한은 상한 없음
        ({"release_year_min": 2010, "release_year_max": 2029}, {"release_date": "2030-01-01"}, "pass"),
        ({"release_year_min": 2020}, {"release_date": ""}, "unknown"),
        ({"certification_any": ["15세"]}, {}, "pass"),
        ({"certification_any": ["전체관람가", 12]}, {}, "fail"),
        ({"certification_any": ["전체관람가", "19"]}, {}, "pass"),  # 가장 높은 등급 이하
        ({"certification_any": ["15"]}, {"certification": ""}, "unknown"),
        ({"certification_any": ["R"]}, {}, "unknown"),
        ({"origin_country_any": ["kr", "JP"]}, {}, "pass"),
        ({"origin_country_any": ["US"]}, {}, "fail"),
        ({"origin_country_any": ["US"]}, {"countries": []}, "unknown"),
        ({"original_language": "ko"}, {}, "pass"),
        ({"original_language": ["ja", "KO"]}, {}, "pass"),
        ({"original_language": "ja"}, {}, "fail"),
        ({"original_language": "ja"}, {"original_language": ""}, "unknown"),
        ({"cast_names_any": ["actor name"]}, {}, "pass"),  # 공백·대소문자를 빼고 원어 이름도 본다
        ({"cast_names_any": ["감 독"]}, {}, "pass"),
        ({"cast_names_any": ["다른 사람"]}, {}, "unknown"),  # TV 제작자는 DB에 없다
        ({"cast_names_any": ["다른 사람"]}, MOVIE, "fail"),
        ({"on_netflix": True}, {}, "pass"),
        ({"on_watcha": True}, {}, "fail"),
        ({"on_watcha": True, "on_netflix": True}, {}, "pass"),  # v4: 하나라도 있으면 통과
        ({"on_watcha": False, "media_type": None, "genres_any": []}, {}, "pass"),  # 값 없음은 조건이 아니다
        ({"new_condition": "x"}, {}, "unknown"),
        ({"new_condition": None}, {}, "pass"),
        ({"runtime_max": True}, MOVIE, "unknown"),
        ({"genres_any": "드라마"}, {}, "unknown"),
        ({"on_netflix": "true"}, {}, "unknown"),
        ({"media_type": "movie", "new_condition": "x"}, {}, "fail"),  # 위반이 확인되면 모르는 조건이 있어도 0점
        ({"media_type": "movie", "episodes_max": 10}, {"episodes": None}, "fail"),
    ],
)
def test_check_follows_v4_rules(hard, changes, expected):
    assert judge.check(hard, work(**changes))[0] == expected


def test_check_reason_names_conditions_not_values():
    verdict, reason = judge.check({"media_type": "movie", "cast_names_any": ["비밀 이름"]}, work())
    assert verdict == "fail" and reason == "media_type" and "비밀" not in reason


# ---------------------------------------------------------------- 나누기


def test_split_follows_v4_order():
    """조건 위반 → 코드 0점, 의미 요소 없음 → 코드 3점, 나머지 → LLM, 확인 불가·DB에 없음 → 판정 불가."""
    hard = {"media_type": "tv", "episodes_max": 10}
    questions = {"q1": question("q1", hard=hard), "q2": question("q2", semantic=(), hard=hard)}
    works = {"tv:1": work(), "movie:2": work(**MOVIE), "tv:3": work(episodes=None)}
    todo = [("q1", "tv:1"), ("q1", "movie:2"), ("q1", "tv:3"), ("q1", "tv:4")]
    todo += [("q2", "tv:1"), ("q2", "movie:2"), ("q2", "tv:3")]
    plan = judge.split(todo, questions, works)
    assert plan["code"] == [("q1", "movie:2", 0), ("q2", "tv:1", 3), ("q2", "movie:2", 0)]
    assert plan["groups"] == [("q1", ["tv:1"])]
    assert [(qid, key) for qid, key, _ in plan["skipped"]] == [("q1", "tv:3"), ("q1", "tv:4"), ("q2", "tv:3")]


def test_split_groups_fifteen_per_call():
    keys = [f"tv:{n}" for n in range(1, 33)]
    plan = judge.split([("q1", key) for key in keys], {"q1": question()}, {key: work() for key in keys})
    assert [len(group) for _, group in plan["groups"]] == [15, 15, 2]


def test_split_does_not_send_unreadable_question_to_llm():
    bad = question() | {"structured_query": '{"hard_filters": []}'}
    plan = judge.split([("q1", "tv:1")], {"q1": bad}, {"tv:1": work()})
    assert plan["groups"] == [] and plan["code"] == [] and len(plan["skipped"]) == 1


def test_split_never_gives_three_points_when_a_condition_is_unknown():
    """못 옮기는 조건이 있는 문항에서 의미 요소가 없다고 3점을 주지 않는다(F-J002)."""
    questions = {"q1": question(semantic=(), hard={"genres_all": ["스포츠"]})}
    plan = judge.split([("q1", "tv:1")], questions, {"tv:1": work()})
    assert plan["code"] == [] and plan["groups"] == [] and "genres_all" in plan["skipped"][0][2]


# ---------------------------------------------------------------- 작품 정보와 프롬프트


def test_packet_matches_v4_fields_and_limits():
    made = judge.packet("tv:1", RAW)
    assert list(made)[:5] == ["content_key", "media_type", "tv_type", "title", "original_title"]
    assert len(made["overview"]) == 1500 and len(made["situations"]) == 700
    assert made["genres"] == "SF, 드라마, 판타지"  # TV 공유 번호 10765는 이름이 둘이다
    assert made["runtime"] == "" and made["seasons"] == 1
    assert made["on_netflix"] is True and made["on_watcha"] is False
    assert made["origin_country"] == "KR" and not {"people", "is_adult", "countries", "genre_ids", "otts"} & set(made)


def test_build_prompt_fills_every_slot_and_hides_retrieval_query():
    prompt = judge.build_prompt(RUBRIC, question(), [judge.packet("tv:1", RAW)])
    assert "Q=q1 질문" in prompt and "R=분위기 기준" in prompt and '"content_key": "tv:1"' in prompt
    assert "검색용 문장" not in prompt and "{{" not in prompt


def test_build_prompt_does_not_expand_slots_inside_values():
    odd = question() | {"question": "{{common}} 같은 글자"}
    assert "Q={{common}} 같은 글자" in judge.build_prompt(RUBRIC, odd, [])


def test_build_prompt_rejects_unknown_type():
    with pytest.raises(ValueError, match="판정 기준에 없는"):
        judge.build_prompt(RUBRIC, question(kind="새 유형"), [])


# ---------------------------------------------------------------- 점수 읽기


def test_scores_zero_on_filter_or_exclusion_violation():
    answer = {"judgments": [item("a:1", 3, passed=False), item("a:2", 3, violated=True), item("a:3", 3)]}
    assert judge.scores(answer, ["a:1", "a:2", "a:3"]) == {"a:1": 0, "a:2": 0, "a:3": 3}


@pytest.mark.parametrize(
    "bad",
    [
        item("a:1", 4),
        item("a:1", -1),
        item("a:1", 2.0),
        item("a:1", True),
        item("a:1", "2"),
        item("a:9", 2),
        item("a:1", 2, passed="true"),
        item("a:1", 2, violated=None),
        "a:1",
    ],
)
def test_scores_drops_out_of_range_unasked_and_malformed(bad):
    assert judge.scores({"judgments": [bad]}, ["a:1"]) == {}


def test_scores_drops_work_answered_twice():
    answer = {"judgments": [item("a:1", 3), item("a:1", 0), item("a:2", 1)]}
    assert judge.scores(answer, ["a:1", "a:2"]) == {"a:2": 1}


@pytest.mark.parametrize("second", [item("a:1", 9), item("a:1", 2, passed="x"), {"content_key": "a:1"}])
def test_scores_drops_work_answered_twice_even_if_one_is_malformed(second):
    for answer in ([item("a:1", 3), second], [second, item("a:1", 3)]):
        assert judge.scores({"judgments": answer}, ["a:1"]) == {}


@pytest.mark.parametrize("answer", [None, [], {"judgments": "x"}, {}])
def test_scores_empty_on_other_shapes(answer):
    assert judge.scores(answer, ["a:1"]) == {}


# ---------------------------------------------------------------- 모델 호출과 상한


def test_ask_sends_v4_settings_and_key_only_in_header():
    seen = []

    def handler(request):
        seen.append(request)
        return reply([item("a:1")])

    answer, record = model(handler).ask("프롬프트")
    body = json.loads(seen[0].content)
    assert (
        seen[0].headers["x-goog-api-key"] == KEY and KEY not in str(seen[0].url) and KEY not in seen[0].content.decode()
    )
    assert body["generationConfig"]["temperature"] == 0
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert "systemInstruction" not in body
    assert answer == {"judgments": [item("a:1")]} and record["attempts"] == 1 and record["inputTokens"] == 10


def test_ask_retries_transient_errors_and_counts_each_send():
    statuses = iter([503, 429, 200])
    client = model(lambda request: reply([item("a:1")], status=next(statuses)))
    answer, record = client.ask("p")
    assert answer is not None and record["attempts"] == 3 and client.sent == 3


def test_ask_gives_up_after_three_attempts():
    client = model(lambda request: httpx.Response(503))
    answer, record = client.ask("p")
    assert answer is None and client.sent == 3 and record["status"] == 503


def test_ask_counts_transport_errors():
    def handler(request):
        raise httpx.ConnectError("끊김")

    client = model(handler)
    assert client.ask("p")[0] is None and client.sent == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_ask_stops_on_non_retryable_status(status):
    client = model(lambda request: httpx.Response(status))
    with pytest.raises(judge.Refused):
        client.ask("p")
    assert client.sent == 1


def test_ask_does_not_send_past_cap():
    sent = []

    def handler(request):
        sent.append(1)
        return httpx.Response(503)

    client = model(handler, cap=2)
    with pytest.raises(judge.CapReached):
        client.ask("p")
    assert len(sent) == 2 and client.sent == 2


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"candidates": []}),
        httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "{}"}]}}]}),
        httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"a": 1, "a": 2}'}]}}]}),
    ],
)
def test_ask_treats_malformed_reply_as_no_answer_without_retry(response):
    client = model(lambda request: response)
    assert client.ask("p")[0] is None and client.sent == 1


# ---------------------------------------------------------------- 묶음 실행


def run(groups, handler, cap=10):
    saved, logged = [], []
    questions = {qid: question(qid) for qid, _ in groups}
    keys = [key for _, group in groups for key in group]
    left, stopped = judge.run_groups(
        groups, questions, RUBRIC, packets(keys), model(handler, cap), saved.extend, logged.append
    )
    return saved, logged, left, stopped


def test_run_groups_asks_again_only_for_missing_works():
    requests = []

    def handler(request):
        requests.append(asked(request))
        return reply([item("tv:1", 3)] if len(requests) == 1 else [item("tv:2", 1)])

    saved, logged, left, stopped = run([("q1", ["tv:1", "tv:2"])], handler)
    assert requests == [["tv:1", "tv:2"], ["tv:2"]]
    assert saved == [("q1", "tv:1", 3, "llm"), ("q1", "tv:2", 1, "llm")]
    assert left == [] and stopped == "" and [row["round"] for row in logged] == [1, 2]


def test_run_groups_leaves_unanswered_after_two_rounds():
    saved, _, left, stopped = run([("q1", ["tv:1", "tv:2"])], lambda request: reply([item("tv:1")]))
    assert saved == [("q1", "tv:1", 2, "llm")] and left == [("q1", "tv:2")] and stopped == ""


def test_run_groups_stops_at_cap_and_keeps_what_was_saved():
    groups = [("q1", ["tv:1"]), ("q2", ["tv:2"]), ("q3", ["tv:3"])]
    sent = []

    def handler(request):
        sent.append(1)
        return reply([item(asked(request)[0])])

    saved, logged, left, stopped = run(groups, handler, cap=1)
    assert logged[-1] == {"group": 1, "qid": "q2", "round": 1, "asked": ["tv:2"], "stopped": stopped}
    assert len(sent) == 1 and saved == [("q1", "tv:1", 2, "llm")]
    assert left == [("q2", "tv:2"), ("q3", "tv:3")] and "승인한 전송 횟수" in stopped


def test_run_groups_stops_everything_when_refused():
    sent = []

    def handler(request):
        sent.append(1)
        return httpx.Response(400)

    _, logged, left, stopped = run([("q1", ["tv:1"]), ("q2", ["tv:2"])], handler)
    assert len(sent) == 1 and len(left) == 2 and "400" in stopped
    assert [row.get("stopped") for row in logged] == [stopped]  # 거절된 요청도 기록에 남는다


def test_run_groups_log_has_no_scores_or_key():
    _, logged, _, _ = run([("q1", ["tv:1"])], lambda request: reply([item("tv:1", 3)]))
    text = json.dumps(logged, ensure_ascii=False)
    assert KEY not in text and "relevance_score" not in text and logged[0]["scored"] == 1


# ---------------------------------------------------------------- 판정 기록에 더하기

HEADER = "qid,content_key,score,source\n"


def test_append_keeps_existing_lines(tmp_path):
    path = tmp_path / "judgments.csv"
    path.write_text(HEADER + "q1,movie:1,3,llm\n", encoding="utf-8")
    before = path.read_bytes()
    judge.append(path, [("q1", "movie:2", 0, "code")])
    assert path.read_bytes() == before + b"q1,movie:2,0,code\n"


def test_append_creates_file_with_header(tmp_path):
    path = tmp_path / "judgments.csv"
    judge.append(path, [("q1", "movie:2", 0, "code")])
    assert path.read_text(encoding="utf-8") == HEADER + "q1,movie:2,0,code\n"


def test_append_nothing_does_not_create_file(tmp_path):
    judge.append(tmp_path / "judgments.csv", [])
    assert not (tmp_path / "judgments.csv").exists()


@pytest.mark.parametrize("text", ["qid,content_key,score\nq1,movie:1,3\n", HEADER + "q1,movie:1,3,llm"])
def test_writable_refuses_other_columns_or_missing_newline(tmp_path, text):
    path = tmp_path / "judgments.csv"
    path.write_text(text, encoding="utf-8")
    for action in (lambda: judge.writable(path), lambda: judge.append(path, [("q1", "movie:2", 0, "code")])):
        with pytest.raises(SystemExit, match="더할 수 없다"):
            action()
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("partial", [True, False])
def test_append_leaves_no_half_written_line(tmp_path, monkeypatch, partial):
    """쓰는 중에 실패하면 쓰기 전 상태로 되돌린다(F-J003)."""
    path = tmp_path / "judgments.csv"
    path.write_text(HEADER + "q1,movie:1,3,llm\n", encoding="utf-8")
    before = path.read_bytes()
    real = judge.os.write

    def broken(descriptor, payload):
        real(descriptor, payload[:7])
        if partial:
            return 7
        raise OSError("디스크 오류")

    monkeypatch.setattr(judge.os, "write", broken)
    with pytest.raises(OSError):
        judge.append(path, [("q1", "movie:2", 0, "code"), ("q1", "movie:3", 1, "llm")])
    assert path.read_bytes() == before


@pytest.mark.parametrize("error", [OSError("디스크 오류"), KeyboardInterrupt()])
@pytest.mark.parametrize("existing", [True, False])
def test_append_restores_state_on_failure_or_interrupt(tmp_path, monkeypatch, error, existing):
    """쓰는 중 강제 중단돼도 끊긴 줄이 남지 않고, 이번에 만든 파일은 빈 채로 남지 않는다(F-J003)."""
    path = tmp_path / "judgments.csv"
    if existing:
        path.write_text(HEADER + "q1,movie:1,3,llm\n", encoding="utf-8")
    before = path.read_bytes() if existing else None
    real = judge.os.write

    def broken(descriptor, payload):
        real(descriptor, payload[:9])
        raise error

    monkeypatch.setattr(judge.os, "write", broken)
    with pytest.raises(type(error)):
        judge.append(path, [("q1", "movie:2", 0, "code")])
    monkeypatch.undo()
    assert (path.read_bytes() == before) if existing else not path.exists()
    judge.append(path, [("q1", "movie:2", 0, "code")])  # 다음 실행이 그대로 이어 쓸 수 있다
    assert path.read_text(encoding="utf-8").endswith("q1,movie:2,0,code\n")


def test_writable_refuses_read_only_record_and_folder(tmp_path):
    path = tmp_path / "judgments.csv"
    path.write_text(HEADER, encoding="utf-8")
    path.chmod(0o444)
    with pytest.raises(SystemExit, match="쓸 권한이 없어"):
        judge.writable(path)
    path.chmod(0o644)
    path.unlink()
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(SystemExit, match="만들 수 없는 폴더"):
            judge.writable(path)
    finally:
        tmp_path.chmod(0o755)


def test_lock_refuses_second_writer(tmp_path):
    first = judge.lock(tmp_path / "judgments.csv.lock")
    with pytest.raises(SystemExit, match="쓰는 중"):
        judge.lock(tmp_path / "judgments.csv.lock")
    judge.os.close(first)
    judge.os.close(judge.lock(tmp_path / "judgments.csv.lock"))


# ---------------------------------------------------------------- 판정 기준과 입력 실행


def test_check_standard_cases(tmp_path):
    meta, judgments = tmp_path / "judgments.meta.json", tmp_path / "judgments.csv"
    now = {"model": "m", "thinking": "budget0", "rubric": "abc"}
    assert judge.check_standard(meta, judgments, now) is True  # 둘 다 없으면 새로 쓴다
    judgments.write_text(HEADER, encoding="utf-8")
    with pytest.raises(SystemExit, match="어떤 기준의 기록인지"):
        judge.check_standard(meta, judgments, now)
    meta.write_text(json.dumps(now | {"note": "v4에서 이어 씀"}), encoding="utf-8")
    assert judge.check_standard(meta, judgments, now) is False  # 그 밖의 키는 보지 않는다
    for key, value in (("model", "other"), ("thinking", "minimal"), ("rubric", "def")):
        with pytest.raises(SystemExit, match=key):
            judge.check_standard(meta, judgments, now | {key: value})
    meta.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="섞지 않는다"):
        judge.check_standard(meta, judgments, now)


ROWS = [("q1", ["tv:1"]), ("q2", [])]


def search_summary(**changes):
    summary = {"errors": [], "empty": ["q2"], "전체": {"문항": 2}, "inputs": {"questions": "sha-q"}}
    return json.dumps(summary | changes, ensure_ascii=False)


@pytest.mark.parametrize(
    "text",
    [
        search_summary(errors=["q1"]),
        search_summary(errors="q1"),
        search_summary(empty=[]),  # 결과 파일에는 빈 문항이 있는데 요약에는 없다
        search_summary(empty=["q1", "q2"]),
        search_summary(empty="q2"),
        search_summary(**{"전체": {"문항": 3}}),  # 결과 파일이 잘렸거나 다른 실행의 것이다
        search_summary(**{"전체": {"문항": True}}),
        search_summary(inputs={"questions": "다른 해시"}),
        search_summary(inputs={}),
        '{"errors": []}',
        "{}",
        "not json",
        "[]",
    ],
)
def test_finished_refuses_runs_that_do_not_match(tmp_path, text):
    path = tmp_path / "summary.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        judge.finished(path, ROWS, "sha-q")


def test_finished_accepts_matching_run_with_empty_results(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(search_summary(), encoding="utf-8")
    judge.finished(path, ROWS, "sha-q")


# ---------------------------------------------------------------- 명령 전체


class FakeDatabase:
    """작품 속성 조회를 흉내 낸다. 작품은 모두 TV이고, `movies`의 작품만 영화다(TV 조건 문항에서 위반이 된다)."""

    def __init__(self, movies=(), missing=(), twice=()):
        self.movies, self.missing, self.twice, self.statements = set(movies), set(missing), set(twice), []

    def rows(self, statement):
        self.statements.append(statement)
        keys = [part.strip().strip("'") for part in statement.rsplit("in (", 1)[1].split(")")[0].split(",")]
        rows = [
            [key, json.dumps(work(**(MOVIE if key in self.movies else {})))] for key in keys if key not in self.missing
        ]
        return rows + [row for row in rows if row[0] in self.twice]


TV_ONLY = {"media_type": "tv"}


@pytest.fixture
def data(tmp_path, monkeypatch):
    """저장소 밖 데이터 폴더. 문항 둘(TV 조건), 검색 실행 하나, 판정 기록 한 줄과 그 기준 파일."""
    monkeypatch.setenv(judge.KEY_ENV, KEY)
    folder = tmp_path / "data"
    (folder / "out" / "search-1").mkdir(parents=True)
    rows = [question("q1", gold="tv:1", hard=TV_ONLY), question("q2", gold="tv:1", semantic=(), hard=TV_ONLY)]
    with open(folder / "questions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "judge_rubric.json").write_text(json.dumps(RUBRIC, ensure_ascii=False), encoding="utf-8")
    (folder / "judgments.csv").write_text(HEADER + "q1,tv:2,1,llm\n", encoding="utf-8")
    write_standard(folder)
    lines = [{"qid": "q1", "relevance": ["tv:1", "tv:2", "tv:3", "tv:4"]}, {"qid": "q2", "relevance": ["tv:5", "tv:6"]}]
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (folder / "out" / "search-1" / "results.jsonl").write_text(text, encoding="utf-8")
    write_search_summary(folder)
    return folder


def write_standard(folder):
    hashes = [judge.digest(folder / name) for name in ("judge_rubric.json", "questions.csv")]
    standard = judge.standard("m", "budget0", *hashes)
    (folder / "judgments.meta.json").write_text(json.dumps(standard), encoding="utf-8")


def write_search_summary(folder, **changes):
    """지금의 문항 파일·결과 파일과 맞는 검색 요약."""
    rows = judge.search_rows(folder / "out" / "search-1" / "results.jsonl")
    summary = {
        "errors": [],
        "empty": [qid for qid, ranked in rows if not ranked],
        "전체": {"문항": len(rows)},
        "inputs": {"questions": judge.digest(folder / "questions.csv")},
    }
    path = folder / "out" / "search-1" / "summary.json"
    path.write_text(json.dumps(summary | changes, ensure_ascii=False), encoding="utf-8")


def command(data, *extra):
    return ["--data", str(data), "--run", "judge-1", "--search-run", "search-1", "--model", "m", *extra]


def never(request):
    raise AssertionError("보내지 않는다")


def summary_of(data):
    return json.loads((data / "out" / "judge-1" / "summary.json").read_text(encoding="utf-8"))


def answer_all(request):
    return reply([item(key, 3) for key in asked(request)])


def test_dry_run_sends_nothing_and_leaves_judgments(data, capsys, monkeypatch):
    monkeypatch.delenv(judge.KEY_ENV)
    before = (data / "judgments.csv").read_bytes()
    code = judge.main(command(data, "--dry-run"), database=FakeDatabase(), transport=httpx.MockTransport(never))
    summary = summary_of(data)
    chars = summary["counts"].pop("프롬프트 글자 수(최초 시도)")
    assert code == 0 and (data / "judgments.csv").read_bytes() == before
    assert summary["counts"] == {
        "받은 쌍": 6,
        "판정할 쌍": 4,
        "코드 판정": 2,
        "LLM 판정 쌍": 2,
        "LLM 호출(최초 시도)": 1,
        "판정 불가": 0,
    }
    assert chars > 0 and "left" not in summary and "tv:" not in capsys.readouterr().out


def test_real_run_appends_code_and_llm_rows(data, capsys):
    database = FakeDatabase(movies={"tv:6"})
    code = judge.main(
        command(data, "--approve", "calls1"), database=database, transport=httpx.MockTransport(answer_all)
    )
    rows = (data / "judgments.csv").read_text(encoding="utf-8").splitlines()
    summary = summary_of(data)
    assert code == 0
    assert rows == [
        "qid,content_key,score,source",
        "q1,tv:2,1,llm",
        "q2,tv:5,3,code",
        "q2,tv:6,0,code",
        "q1,tv:3,3,llm",
        "q1,tv:4,3,llm",
    ]
    assert summary["sent"] == 1 and summary["left"] == [] and summary["judgmentsBefore"] != summary["judgmentsAfter"]
    assert summary["standard"]["model"] == "m"
    out = capsys.readouterr().out
    assert KEY not in out and KEY not in json.dumps(summary) and "tv:" not in out


def test_real_run_requires_approval_and_key(data, monkeypatch):
    with pytest.raises(SystemExit, match="--approve"):
        judge.main(command(data), database=FakeDatabase())
    with pytest.raises(SystemExit, match="--approve"):
        judge.main(command(data, "--approve", "calls0"), database=FakeDatabase())
    monkeypatch.delenv(judge.KEY_ENV)
    with pytest.raises(SystemExit, match=judge.KEY_ENV):
        judge.main(command(data, "--approve", "calls5"), database=FakeDatabase())
    assert not (data / "out" / "judge-1").exists()


def test_real_run_refuses_cap_below_first_attempts(data):
    pairs = "qid,content_key\n" + "".join(f"q1,tv:{n}\n" for n in range(10, 26))  # 16쌍 = 두 묶음
    (data / "pairs.csv").write_text(pairs, encoding="utf-8")
    before = (data / "judgments.csv").read_bytes()
    arguments = ["--data", str(data), "--run", "judge-1", "--pairs", "pairs.csv", "--model", "m", "--approve", "calls1"]
    with pytest.raises(SystemExit, match="보다 적다"):
        judge.main(arguments, database=FakeDatabase(), transport=httpx.MockTransport(never))
    assert (data / "judgments.csv").read_bytes() == before and not (data / "out" / "judge-1").exists()


def test_real_run_exits_nonzero_when_pairs_are_left(data):
    transport = httpx.MockTransport(lambda request: reply([]))
    code = judge.main(command(data, "--approve", "calls5"), database=FakeDatabase(), transport=transport)
    summary = summary_of(data)
    assert code == 1 and summary["sent"] == 2 and len(summary["left"]) == 2


def test_run_name_and_existing_run_are_refused(data):
    with pytest.raises(SystemExit, match="실행 이름"):
        judge.main(["--data", str(data), "--run", "../x", "--search-run", "search-1", "--dry-run"])
    (data / "out" / "judge-1").mkdir()
    with pytest.raises(SystemExit, match="이미 있는"):
        judge.main(command(data, "--dry-run"), database=FakeDatabase())


def test_dry_run_fails_when_pairs_cannot_be_checked(data):
    code = judge.main(command(data, "--dry-run"), database=FakeDatabase(missing={"tv:3", "tv:5"}))
    summary = summary_of(data)
    assert code == 1 and summary["counts"]["판정 불가"] == 2 and summary["counts"]["LLM 판정 쌍"] == 1
    assert {row["reason"] for row in summary["skipped"]} == {"DB에 없는 작품"}


def test_unknown_question_type_stops_before_sending(data):
    rubric = RUBRIC | {"types": {"다른 유형": "기준"}}
    (data / "judge_rubric.json").write_text(json.dumps(rubric, ensure_ascii=False), encoding="utf-8")
    write_standard(data)
    before = (data / "judgments.csv").read_bytes()
    with pytest.raises(SystemExit, match="프롬프트를 만들 수 없어"):
        judge.main(command(data, "--approve", "calls5"), database=FakeDatabase(), transport=httpx.MockTransport(never))
    assert (data / "judgments.csv").read_bytes() == before and not (data / "out" / "judge-1").exists()


# 아래는 Codex 1차 리뷰(F-J003~F-J008)의 경로다. 모두 모델 요청을 한 번도 보내기 전에 멈춰야 한다


@pytest.mark.parametrize("mode", [("--dry-run",), ("--approve", "calls5")])
@pytest.mark.parametrize(
    "break_it",
    [
        lambda data: (data / "judgments.csv").write_text("qid,content_key,score\nq1,tv:2,1\n", encoding="utf-8"),
        lambda data: (data / "judgments.csv").write_text(HEADER + "q1,tv:2,1,llm", encoding="utf-8"),
        lambda data: (data / "judgments.meta.json").unlink(),
        lambda data: (data / "judge_rubric.json").write_text(
            json.dumps(RUBRIC | {"common": "바뀐 기준"}, ensure_ascii=False), encoding="utf-8"
        ),
        lambda data: write_search_summary(data, errors=["q2"]),
        lambda data: write_search_summary(data, **{"전체": {"문항": 5}}),
        lambda data: write_search_summary(data, empty=["q2"]),
        lambda data: write_search_summary(data, inputs={"questions": "예전 문항 파일"}),
        lambda data: (data / "judgments.csv").chmod(0o444),
        lambda data: (data / "out" / "search-1" / "summary.json").unlink(),
    ],
)
def test_prechecks_stop_both_modes_before_any_request(data, mode, break_it):
    break_it(data)
    before = (data / "judgments.csv").read_bytes()
    with pytest.raises(SystemExit):
        judge.main(command(data, *mode), database=FakeDatabase(), transport=httpx.MockTransport(never))
    assert (data / "judgments.csv").read_bytes() == before and not (data / "out" / "judge-1").exists()


@pytest.mark.parametrize("option", [("--model", "other"), ("--thinking", "minimal")])
def test_other_model_or_thinking_is_not_mixed_into_same_record(data, option):
    with pytest.raises(SystemExit, match="섞지 않는다"):
        arguments = command(data, "--approve", "calls5", *option)
        judge.main(arguments, database=FakeDatabase(), transport=httpx.MockTransport(never))


def test_second_run_is_refused_while_first_holds_the_record(data):
    guard = judge.lock(data / "judgments.csv.lock")
    with pytest.raises(SystemExit, match="쓰는 중"):
        judge.main(command(data, "--dry-run"), database=FakeDatabase())
    judge.os.close(guard)
    assert judge.main(command(data, "--dry-run"), database=FakeDatabase()) == 0


def test_same_pairs_are_not_judged_twice_by_a_later_run(data):
    transport = httpx.MockTransport(answer_all)
    assert judge.main(command(data, "--approve", "calls1"), database=FakeDatabase(), transport=transport) == 0
    after = (data / "judgments.csv").read_bytes()
    again = [*command(data, "--approve", "calls1")]
    again[again.index("judge-1")] = "judge-2"
    assert judge.main(again, database=FakeDatabase(), transport=httpx.MockTransport(never)) == 0
    assert (data / "judgments.csv").read_bytes() == after


def test_first_run_without_record_creates_record_and_standard(data):
    (data / "judgments.csv").unlink()
    (data / "judgments.meta.json").unlink()
    transport = httpx.MockTransport(answer_all)
    assert judge.main(command(data, "--approve", "calls1"), database=FakeDatabase(), transport=transport) == 0
    saved = json.loads((data / "judgments.meta.json").read_text(encoding="utf-8"))
    hashes = [judge.digest(data / name) for name in ("judge_rubric.json", "questions.csv")]
    assert saved == judge.standard("m", "budget0", *hashes)
    assert (data / "judgments.csv").read_text(encoding="utf-8").startswith(HEADER)


def test_dry_run_without_record_writes_neither_record_nor_standard(data):
    (data / "judgments.csv").unlink()
    (data / "judgments.meta.json").unlink()
    assert judge.main(command(data, "--dry-run"), database=FakeDatabase()) == 0
    assert not (data / "judgments.csv").exists() and not (data / "judgments.meta.json").exists()


def test_nothing_to_judge_without_record_finishes_normally(data):
    """판정할 쌍이 없고 판정 기록 파일도 없을 때 정상으로 끝난다(F-J008)."""
    (data / "judgments.csv").unlink()
    (data / "judgments.meta.json").unlink()
    (data / "out" / "search-1" / "results.jsonl").write_text('{"qid": "q1", "relevance": ["tv:1"]}\n', encoding="utf-8")
    write_search_summary(data)
    transport = httpx.MockTransport(never)
    assert judge.main(command(data, "--approve", "calls1"), database=FakeDatabase(), transport=transport) == 0
    assert summary_of(data)["judgmentsAfter"] is None and not (data / "judgments.csv").exists()


def test_work_with_two_rows_stops_before_sending(data):
    with pytest.raises(SystemExit, match="두 줄 이상"):
        arguments = command(data, "--approve", "calls5")
        judge.main(arguments, database=FakeDatabase(twice={"tv:3"}), transport=httpx.MockTransport(never))


def test_two_data_folders_linking_the_same_record_share_one_lock(data, tmp_path):
    """상위 폴더가 링크로 하위 폴더의 판정 기록을 가리켜도 잠금과 기준 파일은 실제 기록 옆의 것이다(F-J003)."""
    wide = tmp_path  # data의 상위 폴더. 문항·기준·검색 실행은 복사하고 판정 기록만 링크한다
    for name in ("questions.csv", "judge_rubric.json"):
        shutil.copy(data / name, wide / name)
    shutil.copytree(data / "out", wide / "out")
    (wide / "judgments.csv").symlink_to(data / "judgments.csv")
    assert not (wide / "judgments.meta.json").exists()  # 기준 파일은 실제 기록 옆의 것을 써야 한다
    guard = judge.lock(data / "judgments.csv.lock")
    for folder in (data, wide):
        with pytest.raises(SystemExit, match="쓰는 중"):
            judge.main(command(folder, "--dry-run"), database=FakeDatabase())
    judge.os.close(guard)
    assert judge.main(command(wide, "--dry-run"), database=FakeDatabase()) == 0
    assert not (wide / "judgments.csv.lock").exists() and (data / "judgments.csv.lock").exists()


def swap_after_read(monkeypatch, target: Path, later: bytes):
    """`target`을 처음 읽은 직후 내용을 `later`로 바꾼다(읽는 사이에 파일이 바뀐 상황)."""
    real, done = Path.read_bytes, []

    def read(self):
        raw = real(self)
        if self == target and not done:
            done.append(1)
            self.write_bytes(later)
        return raw

    monkeypatch.setattr(Path, "read_bytes", read)


def test_questions_changed_between_parse_and_hash_are_refused(data, monkeypatch):
    """판정에 쓴 문항과 검색 요약에 맞춰 본 문항이 같은 내용이어야 한다(F-J006).

    문항을 영화 조건으로 읽은 직후 파일이 검색 때의 TV 조건으로 되돌아오는 상황이다. 예전에는 되돌아온 파일의 해시가
    검색 요약과 맞아 통과했고, TV 작품에 영화 조건의 0점이 저장됐다.
    """
    path = data / "questions.csv"
    searched = path.read_bytes()  # 검색 요약이 가리키는 문항(TV 조건)
    rows = [question("q1", gold="tv:1", hard={"media_type": "movie"}), question("q2", gold="tv:1", semantic=())]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    before = (data / "judgments.csv").read_bytes()
    swap_after_read(monkeypatch, path.resolve(), searched)
    with pytest.raises(SystemExit, match="문항 파일이 지금과 다르다"):
        arguments = command(data, "--approve", "calls5")
        judge.main(arguments, database=FakeDatabase(), transport=httpx.MockTransport(never))
    monkeypatch.undo()
    assert path.read_bytes() == searched and (data / "judgments.csv").read_bytes() == before


def test_summary_hashes_are_of_the_bytes_actually_used(data, monkeypatch):
    """요약의 입력 해시는 읽어서 쓴 내용의 해시다. 읽은 뒤 파일이 바뀌어도 바뀐 내용의 해시를 적지 않는다."""
    pairs = data / "out" / "search-1" / "results.jsonl"
    used = judge.digest(pairs)
    swap_after_read(monkeypatch, pairs.resolve(), pairs.read_bytes() + b'{"qid": "q9", "relevance": []}\n')
    assert judge.main(command(data, "--dry-run"), database=FakeDatabase()) == 0
    monkeypatch.undo()
    hashes = summary_of(data)["inputs"]
    assert hashes["pairs"] == used != judge.digest(pairs)
    assert hashes["questions"] == judge.digest(data / "questions.csv")
    assert set(hashes) == {"questions", "rubric", "pairs", "searchSummary"}


def test_questions_are_parsed_from_the_bytes_that_were_hashed(data, monkeypatch):
    """반대 방향: 해시를 잰 직후 문항 파일이 영화 조건으로 바뀌어도, 판정에는 해시를 잰 내용(TV 조건)을 쓴다."""
    path = data / "questions.csv"
    rows = [question("q1", gold="tv:1", hard={"media_type": "movie"}), question("q2", gold="tv:1", semantic=())]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    swap_after_read(monkeypatch, path.resolve(), buffer.getvalue().encode("utf-8"))
    transport = httpx.MockTransport(answer_all)
    assert judge.main(command(data, "--approve", "calls1"), database=FakeDatabase(), transport=transport) == 0
    monkeypatch.undo()
    added = (data / "judgments.csv").read_text(encoding="utf-8").splitlines()[2:]
    # 영화 조건으로 읽었다면 q1의 TV 작품이 코드 0점이 된다
    assert added == ["q2,tv:5,3,code", "q2,tv:6,3,code", "q1,tv:3,3,llm", "q1,tv:4,3,llm"]


def test_record_made_with_other_questions_is_not_extended(data):
    """판정은 문항 번호로 찾는다. 문항 파일이 판정 기록을 만들 때와 다르면 이어 쓰지 않는다(#65 채점 F-S003)."""
    (data / "pairs.csv").write_text("qid,content_key\nq1,tv:9\n", encoding="utf-8")
    argv = ["--data", str(data), "--run", "judge-2", "--pairs", "pairs.csv", "--model", "m", "--dry-run"]
    assert judge.main(argv, database=FakeDatabase()) == 0
    with open(data / "questions.csv", "a", encoding="utf-8") as handle:
        handle.write("\n")  # 내용이 한 글자라도 달라지면 다른 문항 파일이다
    argv[3] = "judge-3"
    with pytest.raises(SystemExit, match="기준이 이번 실행과 달라 섞지 않는다.*questions"):
        judge.main(argv, database=FakeDatabase())
    saved = json.loads((data / "judgments.meta.json").read_text(encoding="utf-8"))
    del saved["questions"]  # 문항 해시가 없는 옛 기준 파일도 그대로는 이어 쓰지 않는다
    (data / "judgments.meta.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit, match="questions"):
        judge.main(argv, database=FakeDatabase())
