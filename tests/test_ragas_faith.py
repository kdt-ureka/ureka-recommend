"""추천 이유의 ragas Faithfulness 도구(eval/ragas_faith.py). DB·모델·실제 평가 데이터 없이 가짜 값으로만 본다.

ragas와 openai 클라이언트는 평가 전용 의존성이라 CI에는 없다. 대상 추출·기록·비교·상한은 가짜 채점기로 보고, ragas를
거치는 시험은 설치돼 있을 때만 가짜 HTTP 응답으로 돈다. 어느 쪽도 실제 호출은 없다.
"""

import asyncio
import csv
import importlib
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

if not (Path(__file__).resolve().parents[1] / "eval" / "ragas_faith.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는 이유는 tests/test_search_eval.py와 같다(로컬과 Docker의 린트 결과가 달라진다).
faith = importlib.import_module("eval.ragas_faith")
reasons = importlib.import_module("eval.reason_judge")
helpers = importlib.import_module("tests.test_e2e_score")
FakeDatabase, write_run = helpers.FakeDatabase, helpers.write_run

KEY = "test-key-never-printed"
needs_ragas = pytest.mark.skipif(
    importlib.util.find_spec("ragas") is None or importlib.util.find_spec("openai") is None,
    reason="ragas가 설치돼 있지 않다",
)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """추천 문항 둘(추천 3편씩, AI 생성)과 그 밖 문항 넷을 돌린 실행 하나. 추천 이유는 6건이다."""
    monkeypatch.setenv(faith.KEY_ENV, KEY)
    folder = tmp_path / "data"
    folder.mkdir()
    helpers.write_csv(folder / "questions.csv", [helpers.question("q1"), helpers.question("q2")])
    helpers.write_csv(folder / "other_questions.csv", helpers.OTHERS)
    write_run(folder)
    return folder


def statements(*verdicts: int) -> list[dict]:
    return [{"statement": f"주장 {i}", "verdict": verdict, "reason": "사유"} for i, verdict in enumerate(verdicts)]


class Scorer:
    """가짜 채점기. `answers`를 차례로(없으면 주장 둘이 모두 근거 있음을) 돌려주고, 한 번에 요청 2회를 센다."""

    def __init__(self, *answers, cap=100):
        self.answers, self.asked = list(answers), []
        self.meter = faith.Meter(cap)

    async def score(self, question, reason, shown):
        self.asked.append((question, reason, shown))
        for _ in range(faith.CALLS_PER_REASON):
            await self.meter.before(httpx.Request("POST", faith.ENDPOINT + "chat/completions"))
        answer = self.answers.pop(0) if self.answers else {"score": 1.0, "statements": statements(1, 1)}
        if isinstance(answer, Exception):
            raise answer
        return answer

    def parts(self):
        return self.score, self.meter, "시험"


def start(data, *extra, scorer=None, run="r1", e2e="e2e-1"):
    argv = ["--data", str(data), "--run", run, "--e2e-run", e2e, *extra]
    return faith.main(argv, database=FakeDatabase(), scorer=(scorer or Scorer()).parts())


def summary_of(data, run="r1"):
    return json.loads((data / "out" / run / "summary.json").read_text(encoding="utf-8"))


def record_of(data):
    with open(data / faith.RECORD_FILE, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def judge(data, *supported: bool):
    """우리 추천 이유 판정 기록을 만든다. 실행 결과의 추천 순서대로 `supported`를 채운다."""
    rows = {row["qid"]: row for row in helpers.FULL}
    questions = {"q1": {}, "q2": {}}
    cards = reasons.load_cards(FakeDatabase(), reasons.reason_ids(rows, questions))
    items, _ = reasons.reason_items(rows, questions, cards)
    with open(data / reasons.RECORD_FILE, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(reasons.COLUMNS)
        for item, ok in zip(items, supported, strict=False):
            writer.writerow([*item[:3], str(ok).lower(), "false", "true", ""])
    return items


# ---------------------------------------------------------------- 무엇을 채점하나


def test_dry_run_counts_and_sends_nothing(data, capsys):
    scorer = Scorer()
    assert start(data, "--dry-run", scorer=scorer) == 0
    done = summary_of(data)
    assert done["counts"]["추천 이유"] == 6 and done["counts"]["채점할 이유"] == 6
    assert done["counts"]["LLM 호출(최초 시도)"] == 12 and done["counts"]["우리 판정 없음"] == 6 and done["left"] == 6
    assert scorer.asked == [] and scorer.meter.sent == 0
    assert not (data / faith.RECORD_FILE).exists() and not (data / faith.META_FILE).exists()
    shown = capsys.readouterr().out
    assert helpers.REASON not in shown and "잔잔한 영화" not in shown


def test_real_run_needs_an_approved_cap_that_covers_two_calls_per_reason(data):
    with pytest.raises(SystemExit, match="유료 호출"):
        start(data)
    with pytest.raises(SystemExit, match=r"승인한 전송 횟수\(11\)가 필요한 최초 시도\(12\)보다 적다"):
        start(data, "--approve", "calls11")
    assert not (data / "out" / "r1").exists() and not (data / faith.RECORD_FILE).exists()


def test_scorer_gets_the_question_the_reason_and_the_same_card_as_the_judge(data):
    scorer = Scorer()
    assert start(data, "--approve", "calls12", scorer=scorer) == 0
    question, reason, shown = scorer.asked[0]
    assert question == "q1 잔잔한 영화" and reason == helpers.REASON
    assert "- content_key: movie:1 | slot: -" in shown and "출연: 배우1, 배우2, 배우3 / 감독: 감독1" in shown
    assert len(scorer.asked) == 6 and summary_of(data)["sent"] == 12


def test_limit_scores_only_the_first_unscored_reasons(data):
    """한 건 확인: 앞의 1건만 채점하고 나머지는 건드리지 않는다. 다음 실행은 그 1건을 다시 묻지 않는다."""
    assert start(data, "--approve", "calls2", "--limit", "1") == 0
    assert len(record_of(data)) == 1 and summary_of(data)["comparison"]["채점 안 됨"] == 5
    second = Scorer()
    assert start(data, "--approve", "calls10", scorer=second, run="r2") == 0
    assert len(second.asked) == 5 and len(record_of(data)) == 6
    assert summary_of(data, "r2")["counts"]["이미 채점"] == 1


# ---------------------------------------------------------------- 기록


def test_scores_are_recorded_with_statement_counts_and_details_stay_in_the_data_folder(data, capsys):
    scorer = Scorer({"score": 0.5, "statements": statements(1, 0)}, {"score": float("nan"), "statements": []})
    assert start(data, "--approve", "calls12", scorer=scorer) == 0
    rows = record_of(data)
    assert (rows[0]["score"], rows[0]["statements"], rows[0]["faithful"]) == ("0.5", "2", "1")
    assert (rows[1]["score"], rows[1]["statements"], rows[1]["faithful"]) == ("", "0", "0")  # 주장이 없어 점수 없음
    assert (rows[2]["score"], rows[2]["statements"], rows[2]["faithful"]) == ("1.0", "2", "2")
    calls = [json.loads(line) for line in (data / "out" / "r1" / "calls.jsonl").read_text("utf-8").splitlines()]
    assert (
        calls[0]["statements"][1] == {"statement": "주장 1", "verdict": 0, "reason": "사유"} and calls[0]["sent"] == 2
    )
    meta = json.loads((data / faith.META_FILE).read_text(encoding="utf-8"))
    assert meta["endpoint"] == faith.ENDPOINT and meta["model"] == "gemini-3.1-flash-lite" and meta["ragas"] == "시험"
    shown = capsys.readouterr().out
    assert "주장" not in shown.replace("주장 없음", "") and "0.5" not in shown and helpers.REASON not in shown


@pytest.mark.parametrize(
    "answer",
    [
        {"score": 1.0, "statements": statements(1, 0)},  # 점수와 주장별 판정이 다르다
        {"score": 0.5, "statements": []},  # 점수는 있는데 주장이 없다
        {"score": float("nan"), "statements": statements(1)},  # 주장은 있는데 점수가 없다
        RuntimeError("ragas 안에서 난 오류"),
    ],
)
def test_inconsistent_or_failed_scores_are_not_recorded_and_stay_for_the_next_run(data, answer):
    assert start(data, "--approve", "calls12", scorer=Scorer(answer)) == 1
    done = summary_of(data)
    assert done["left"] == 1 and len(record_of(data)) == 5 and done["comparison"]["채점 안 됨"] == 1
    assert start(data, "--approve", "calls2", run="r2") == 0 and len(record_of(data)) == 6


def test_stops_at_the_cap_and_keeps_what_was_scored(data):
    scorer = Scorer(cap=5)  # 세 번째 추천의 첫 요청에서 닿는다
    assert (
        faith.main(
            ["--data", str(data), "--run", "r1", "--e2e-run", "e2e-1", "--approve", "calls12"],
            database=FakeDatabase(),
            scorer=(wrap(scorer), scorer.meter, "시험"),
        )
        == 1
    )
    done = summary_of(data)
    assert done["stopped"] == "승인한 전송 횟수에 닿았다" and done["sent"] == 5
    assert len(record_of(data)) == 2 and done["left"] == 4 and len(scorer.asked) == 3


def wrap(scorer):
    """계수기가 막은 요청을 클라이언트처럼 다른 예외로 감싸 올린다(실제 클라이언트는 연결 오류로 바꾼다)."""

    async def score(question, reason, shown):
        try:
            return await scorer.score(question, reason, shown)
        except httpx.RequestError as exc:
            raise RuntimeError("감싼 오류") from exc

    return score


def test_stops_after_consecutive_failures_and_on_refusal(data):
    broken = Scorer(*[RuntimeError("x")] * 6)
    assert start(data, "--approve", "calls12", scorer=broken) == 1
    assert summary_of(data)["stopped"] == "연달아 3번 채점하지 못했다" and len(broken.asked) == 3
    refused = Scorer(RuntimeError("401"))
    asyncio.run(refused.meter.after(httpx.Response(401)))
    assert start(data, "--approve", "calls12", scorer=refused, run="r2") == 1
    assert summary_of(data, "r2")["stopped"] == "모델이 요청을 거절했다(HTTP 401)" and len(refused.asked) == 1


def test_record_of_another_standard_is_not_mixed(data):
    assert start(data, "--approve", "calls2", "--limit", "1") == 0
    with pytest.raises(SystemExit, match=r"기준이 이번 실행과 다르다\(\['model'\]\)"):
        start(data, "--approve", "calls10", "--model", "other-model", run="r2")
    (data / faith.META_FILE).unlink()
    with pytest.raises(SystemExit, match="기준 파일"):
        start(data, "--approve", "calls10", run="r3")
    assert len(record_of(data)) == 1


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (["a", "q1", "movie:1", "0.5", "x", "1"], "숫자가 아니다"),
        (["a", "q1", "movie:1", "0.5", "2", "3"], "맞지 않는다"),
        (["a", "q1", "movie:1", "", "2", "1"], "맞지 않는다"),
        (["a", "q1", "movie:1", "1.5", "2", "2"], "0~1이 아니다"),
        (["", "q1", "movie:1", "1.0", "1", "1"], "id가 비었거나"),
    ],
)
def test_broken_record_lines_are_refused(tmp_path, row, reason):
    path = tmp_path / faith.RECORD_FILE
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([faith.COLUMNS, row])
    with pytest.raises(SystemExit, match=reason):
        faith.load_record(path)


# ---------------------------------------------------------------- 우리 판정과 맞춰 보기


def test_comparison_counts_agreement_only_where_both_exist(data):
    """ragas 1.0 ↔ 우리 supported. 주장이 없는 추천과 우리 판정이 없는 추천은 분모에서 빠진다."""
    judge(data, True, True, False, False, True)  # 여섯 번째 추천은 우리 판정이 없다
    scorer = Scorer(
        {"score": 1.0, "statements": statements(1)},  # 둘 다 근거 있음
        {"score": 0.5, "statements": statements(1, 0)},  # ragas만 근거 없음
        {"score": 1.0, "statements": statements(1, 1)},  # 우리만 근거 없음
        {"score": 0.0, "statements": statements(0)},  # 둘 다 근거 없음
        {"score": float("nan"), "statements": []},  # 주장 없음
    )
    assert start(data, "--approve", "calls12", scorer=scorer) == 0
    stats = summary_of(data)["comparison"]
    assert stats["비교한 추천"] == 4 and stats["일치"] == 2 and stats["일치율"] == 0.5
    assert stats["표"] == {"둘 다 근거 있음": 1, "ragas만 근거 없음": 1, "우리만 근거 없음": 1, "둘 다 근거 없음": 1}
    assert stats["주장 없음"] == 1 and stats["우리 판정 없음"] == 1 and stats["ragas 채점"] == 5
    assert stats["ragas 평균"] == 0.7 and stats["ragas 1.0 비율"] == 0.6 and stats["우리 충실도(같은 추천)"] == 0.5
    with open(data / "out" / "r1" / "comparison.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["일치"] for row in rows] == ["True", "False", "False", "True", "", ""]


# ---------------------------------------------------------------- 요청 계수기


def test_meter_blocks_requests_to_other_hosts_and_past_the_cap():
    async def go():
        meter = faith.Meter(1)
        await meter.before(httpx.Request("POST", faith.ENDPOINT + "chat/completions"))
        with pytest.raises(httpx.RequestError):
            await meter.before(httpx.Request("POST", faith.ENDPOINT + "chat/completions"))
        other = faith.Meter(5)
        for url in ("https://api.openai.com/v1/chat/completions", f"http://{faith.HOST}/v1beta/openai/x"):
            with pytest.raises(httpx.RequestError):
                await other.before(httpx.Request("POST", url))
        return meter, other

    meter, other = asyncio.run(go())
    assert meter.sent == 1 and meter.blocked == "승인한 전송 횟수에 닿았다"
    assert other.sent == 0 and "주소 밖" in other.blocked


# ---------------------------------------------------------------- ragas를 거치는 길(가짜 HTTP 응답)


def chat(content: dict, status: int = 200) -> httpx.Response:
    message = {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "usage": None}
    body["choices"] = [{"index": 0, "finish_reason": "stop", "message": message}]
    return httpx.Response(status, json=body)


@needs_ragas
def test_real_ragas_sends_two_requests_per_reason_to_the_fixed_address(data):
    seen = []

    def handle(request):
        seen.append(request)
        if len(seen) % 2:
            return chat({"statements": ["주장 하나", "주장 둘"]})
        verdicts = [{"statement": "주장 하나", "reason": "r", "verdict": 1}]
        return chat({"statements": [*verdicts, {"statement": "주장 둘", "reason": "r", "verdict": 0}]})

    argv = ["--data", str(data), "--run", "r1", "--e2e-run", "e2e-1", "--approve", "calls2", "--limit", "1"]
    assert faith.main(argv, database=FakeDatabase(), transport=httpx.MockTransport(handle)) == 0
    assert len(seen) == 2 and {str(request.url) for request in seen} == {faith.ENDPOINT + "chat/completions"}
    assert all(request.headers["authorization"] == f"Bearer {KEY}" for request in seen)
    sent = json.loads(seen[0].content)
    assert sent["model"] == "gemini-3.1-flash-lite" and sent["temperature"] == 0
    assert helpers.REASON in json.dumps(sent, ensure_ascii=False)
    assert "- content_key: movie:1" in json.dumps(json.loads(seen[1].content), ensure_ascii=False)
    row = record_of(data)[0]
    assert (row["score"], row["statements"], row["faithful"]) == ("0.5", "2", "1")
    done = summary_of(data)
    assert done["sent"] == 2 and done["standard"]["ragas"] != "시험" and KEY not in json.dumps(done)


@needs_ragas
def test_real_ragas_stops_on_a_refused_key_without_retrying(data):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(401, json={"error": {"message": "bad key", "code": 401}})

    argv = ["--data", str(data), "--run", "r1", "--e2e-run", "e2e-1", "--approve", "calls12"]
    assert faith.main(argv, database=FakeDatabase(), transport=httpx.MockTransport(handle)) == 1
    done = summary_of(data)
    assert done["stopped"] == "모델이 요청을 거절했다(HTTP 401)" and len(seen) == done["sent"] <= 3
    assert not (data / faith.RECORD_FILE).exists()
