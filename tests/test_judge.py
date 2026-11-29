"""판정 도구(eval/judge.py). DB·모델·실제 평가 데이터 없이 가짜 값으로만 본다."""

import csv
import importlib
import json
from pathlib import Path

import httpx
import pytest

from tests.test_search_v2 import make_result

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
    "origin_country": "KR",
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
    assert judge.search_pairs(path) == [("q1", key) for key in keys[:10]]


@pytest.mark.parametrize("line", ['{"qid": "q1"}', '{"qid": "q1", "relevance": ["bad"]}', "not json", "[]"])
def test_search_pairs_rejects_other_shapes(tmp_path, line):
    path = tmp_path / "results.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="입력 파일이 맞지 않는다"):
        judge.search_pairs(path)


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
    assert judge.load_rubric(path)["types"] == RUBRIC["types"]


# ---------------------------------------------------------------- 나누기


def test_split_follows_v4_order():
    """조건 위반 → 코드 0점, 의미 요소 없음 → 코드 3점, 나머지 → LLM, DB에 없음 → 판정 불가."""
    questions = {"q1": question("q1"), "q2": question("q2", semantic=())}
    verdict = {"movie:1": True, "movie:2": False, "movie:3": None}
    todo = [("q1", "movie:1"), ("q1", "movie:2"), ("q1", "movie:3"), ("q2", "movie:1"), ("q2", "movie:2")]
    plan = judge.split(todo, questions, lambda hard, key: verdict[key])
    assert plan["code"] == [("q1", "movie:2", 0), ("q2", "movie:1", 3), ("q2", "movie:2", 0)]
    assert plan["groups"] == [("q1", ["movie:1"])]
    assert [(qid, key) for qid, key, _ in plan["skipped"]] == [("q1", "movie:3")]


def test_split_groups_fifteen_per_call():
    keys = [f"movie:{n}" for n in range(1, 33)]
    plan = judge.split([("q1", key) for key in keys], {"q1": question()}, lambda hard, key: True)
    assert [len(group) for _, group in plan["groups"]] == [15, 15, 2]


def test_split_does_not_send_unreadable_question_to_llm():
    bad = question() | {"structured_query": '{"hard_filters": []}'}
    calls = []
    plan = judge.split([("q1", "movie:1")], {"q1": bad}, lambda hard, key: calls.append(key) or True)
    assert plan["groups"] == [] and plan["code"] == [] and len(plan["skipped"]) == 1 and calls == []


def test_split_keeps_going_when_one_check_fails():
    def passes(hard, key):
        if key == "movie:1":
            raise RuntimeError("DB 오류")
        return True

    plan = judge.split([("q1", "movie:1"), ("q1", "movie:2")], {"q1": question()}, passes)
    assert plan["groups"] == [("q1", ["movie:2"])] and plan["skipped"][0][:2] == ("q1", "movie:1")


# ---------------------------------------------------------------- 작품 정보와 프롬프트


def test_packet_matches_v4_fields_and_limits():
    made = judge.packet("tv:1", RAW)
    assert list(made)[:5] == ["content_key", "media_type", "tv_type", "title", "original_title"]
    assert len(made["overview"]) == 1500 and len(made["situations"]) == 700
    assert made["genres"] == "SF, 드라마, 판타지"  # TV 공유 번호 10765는 이름이 둘이다
    assert made["runtime"] == "" and made["seasons"] == 1
    assert made["on_netflix"] is True and made["on_watcha"] is False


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

    saved, _, left, stopped = run(groups, handler, cap=1)
    assert len(sent) == 1 and saved == [("q1", "tv:1", 2, "llm")]
    assert left == [("q2", "tv:2"), ("q3", "tv:3")] and "승인한 전송 횟수" in stopped


def test_run_groups_stops_everything_when_refused():
    sent = []

    def handler(request):
        sent.append(1)
        return httpx.Response(400)

    _, _, left, stopped = run([("q1", ["tv:1"]), ("q2", ["tv:2"])], handler)
    assert len(sent) == 1 and len(left) == 2 and "400" in stopped


def test_run_groups_log_has_no_scores_or_key():
    _, logged, _, _ = run([("q1", ["tv:1"])], lambda request: reply([item("tv:1", 3)]))
    text = json.dumps(logged, ensure_ascii=False)
    assert KEY not in text and "relevance_score" not in text and logged[0]["scored"] == 1


# ---------------------------------------------------------------- 판정 기록에 더하기


def test_append_keeps_existing_lines(tmp_path):
    path = tmp_path / "judgments.csv"
    path.write_text("qid,content_key,score,source\nq1,movie:1,3,llm\n", encoding="utf-8")
    before = path.read_bytes()
    judge.append(path, [("q1", "movie:2", 0, "code")])
    assert path.read_bytes() == before + b"q1,movie:2,0,code\n"


def test_append_creates_file_with_header(tmp_path):
    path = tmp_path / "judgments.csv"
    judge.append(path, [("q1", "movie:2", 0, "code")])
    assert path.read_text(encoding="utf-8") == "qid,content_key,score,source\nq1,movie:2,0,code\n"


def test_append_nothing_does_not_create_file(tmp_path):
    judge.append(tmp_path / "judgments.csv", [])
    assert not (tmp_path / "judgments.csv").exists()


@pytest.mark.parametrize(
    "text", ["qid,content_key,score\nq1,movie:1,3\n", "qid,content_key,score,source\nq1,movie:1,3,llm"]
)
def test_append_refuses_other_columns_or_missing_newline(tmp_path, text):
    path = tmp_path / "judgments.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="더하지 않는다"):
        judge.append(path, [("q1", "movie:2", 0, "code")])
    assert path.read_text(encoding="utf-8") == text


# ---------------------------------------------------------------- 명령 전체


class FakeDatabase:
    """조건 통과 확인과 작품 정보 조회를 흉내 낸다. `fails`의 작품은 조건에서 걸린 것으로 답한다."""

    def __init__(self, fails=()):
        self.fails, self.statements = set(fails), []

    def rows(self, statement):
        self.statements.append(statement)
        if "ott_providers where is_active" in statement:
            return [["netflix", "00000000-0000-7000-8000-000000000011"]]
        if "search_contents_v2" in statement:
            key = statement.split("external_id = '", 1)[1].split("'", 1)[0]
            body = json.loads(statement.split("$spec$")[1])
            found = make_result(body, relevance=0 if key in self.fails else 1, famous=0, preference=0.0)
            for row in found["relevance"]:
                row["content_key"], row["media_type"] = key, key.split(":")[0]
            return [[json.dumps(found)]]
        keys = [part.strip().strip("'") for part in statement.rsplit("in (", 1)[1].split(")")[0].split(",")]
        return [[key, json.dumps(RAW)] for key in keys]


@pytest.fixture
def data(tmp_path, monkeypatch):
    """저장소 밖 데이터 폴더. 문항 둘, 검색 실행 하나, 판정 기록 한 줄."""
    monkeypatch.setenv(judge.KEY_ENV, KEY)
    folder = tmp_path / "data"
    (folder / "out" / "search-1").mkdir(parents=True)
    rows = [question("q1", gold="movie:1"), question("q2", gold="movie:1", semantic=())]
    with open(folder / "questions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "judge_rubric.json").write_text(json.dumps(RUBRIC, ensure_ascii=False), encoding="utf-8")
    (folder / "judgments.csv").write_text("qid,content_key,score,source\nq1,movie:2,1,llm\n", encoding="utf-8")
    lines = [
        {"qid": "q1", "relevance": ["movie:1", "movie:2", "movie:3", "movie:4"]},
        {"qid": "q2", "relevance": ["movie:5", "movie:6"]},
    ]
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (folder / "out" / "search-1" / "results.jsonl").write_text(text, encoding="utf-8")
    return folder


def command(data, *extra):
    return ["--data", str(data), "--run", "judge-1", "--search-run", "search-1", *extra]


def test_dry_run_sends_nothing_and_leaves_judgments(data, capsys, monkeypatch):
    monkeypatch.delenv(judge.KEY_ENV)
    before = (data / "judgments.csv").read_bytes()

    def handler(request):
        raise AssertionError("모의 실행은 보내지 않는다")

    code = judge.main(command(data, "--dry-run"), database=FakeDatabase(), transport=httpx.MockTransport(handler))
    summary = json.loads((data / "out" / "judge-1" / "summary.json").read_text(encoding="utf-8"))
    assert code == 0 and (data / "judgments.csv").read_bytes() == before
    chars = summary["counts"].pop("프롬프트 글자 수(최초 시도)")
    assert summary["counts"] == {
        "받은 쌍": 6,
        "판정할 쌍": 4,
        "코드 판정": 2,
        "LLM 판정 쌍": 2,
        "LLM 호출(최초 시도)": 1,
        "판정 불가": 0,
    }
    assert chars > 0 and "movie:" not in capsys.readouterr().out


def test_real_run_appends_code_and_llm_rows(data, capsys):
    def handler(request):
        return reply([item(key, 3) for key in asked(request)])

    database = FakeDatabase(fails={"movie:6"})
    code = judge.main(command(data, "--approve", "calls1"), database=database, transport=httpx.MockTransport(handler))
    rows = (data / "judgments.csv").read_text(encoding="utf-8").splitlines()
    summary = json.loads((data / "out" / "judge-1" / "summary.json").read_text(encoding="utf-8"))
    assert code == 0
    assert rows == [
        "qid,content_key,score,source",
        "q1,movie:2,1,llm",
        "q2,movie:5,3,code",
        "q2,movie:6,0,code",
        "q1,movie:3,3,llm",
        "q1,movie:4,3,llm",
    ]
    assert summary["sent"] == 1 and summary["left"] == [] and summary["judgmentsBefore"] != summary["judgmentsAfter"]
    out = capsys.readouterr().out
    assert KEY not in out and KEY not in json.dumps(summary) and "movie:" not in out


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
    pairs = "qid,content_key\n" + "".join(f"q1,movie:{n}\n" for n in range(10, 26))  # 16쌍 = 두 묶음
    (data / "pairs.csv").write_text(pairs, encoding="utf-8")
    before = (data / "judgments.csv").read_bytes()
    arguments = ["--data", str(data), "--run", "judge-1", "--pairs", "pairs.csv", "--approve", "calls1"]
    with pytest.raises(SystemExit, match="보다 적다"):
        judge.main(arguments, database=FakeDatabase())
    assert (data / "judgments.csv").read_bytes() == before and not (data / "out" / "judge-1").exists()


def test_real_run_exits_nonzero_when_pairs_are_left(data):
    code = judge.main(
        command(data, "--approve", "calls5"),
        database=FakeDatabase(),
        transport=httpx.MockTransport(lambda request: reply([])),
    )
    summary = json.loads((data / "out" / "judge-1" / "summary.json").read_text(encoding="utf-8"))
    assert code == 1 and summary["sent"] == 2 and len(summary["left"]) == 2


def test_run_name_and_existing_run_are_refused(data):
    with pytest.raises(SystemExit, match="실행 이름"):
        judge.main(["--data", str(data), "--run", "../x", "--search-run", "search-1", "--dry-run"])
    (data / "out" / "judge-1").mkdir()
    with pytest.raises(SystemExit, match="이미 있는"):
        judge.main(command(data, "--dry-run"), database=FakeDatabase())


def test_dry_run_fails_when_pairs_cannot_be_checked(data):
    class Broken(FakeDatabase):
        def rows(self, statement):
            if "search_contents_v2" in statement:
                raise RuntimeError("DB 오류")
            return super().rows(statement)

    code = judge.main(command(data, "--dry-run"), database=Broken())
    summary = json.loads((data / "out" / "judge-1" / "summary.json").read_text(encoding="utf-8"))
    assert code == 1 and summary["counts"]["판정 불가"] == 4 and summary["counts"]["LLM 호출(최초 시도)"] == 0


def test_unknown_question_type_stops_before_sending(data):
    rubric = RUBRIC | {"types": {"다른 유형": "기준"}}
    (data / "judge_rubric.json").write_text(json.dumps(rubric, ensure_ascii=False), encoding="utf-8")
    before = (data / "judgments.csv").read_bytes()

    def handler(request):
        raise AssertionError("보내지 않는다")

    with pytest.raises(SystemExit, match="프롬프트를 만들 수 없어"):
        judge.main(
            command(data, "--approve", "calls5"), database=FakeDatabase(), transport=httpx.MockTransport(handler)
        )
    assert (data / "judgments.csv").read_bytes() == before and not (data / "out" / "judge-1").exists()
