"""추천 이유 판정 도구(eval/reason_judge.py). DB·모델·실제 평가 데이터 없이 가짜 값으로만 본다(외부 호출 없음)."""

import csv
import importlib
import json
from pathlib import Path

import httpx
import pytest

if not (Path(__file__).resolve().parents[1] / "eval" / "reason_judge.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는 이유는 tests/test_search_eval.py와 같다(로컬과 Docker의 린트 결과가 달라진다).
reasons = importlib.import_module("eval.reason_judge")
score = importlib.import_module("eval.e2e_score")
helpers = importlib.import_module("tests.test_e2e_score")
FULL, FakeDatabase, rec, write_run, sha = (
    helpers.FULL,
    helpers.FakeDatabase,
    helpers.rec,
    helpers.write_run,
    helpers.sha,
)

KEY = "test-key-never-printed"
RUBRIC = {
    "system": "검수 지시 원문",
    "template": "[요청] {{question}}\n[작품]\n{{card}}\n[이유] {{reason}}",
}
GOOD = {"supported": True, "unsupported_part": "", "spoiler": False, "connects_to_request": True}


@pytest.fixture
def data(tmp_path, monkeypatch):
    """추천 문항 둘(추천 3편씩, AI 생성)과 그 밖 문항 넷을 돌린 실행 하나. 추천 이유는 6건이다."""
    monkeypatch.setenv(reasons.KEY_ENV, KEY)
    folder = tmp_path / "data"
    folder.mkdir()
    helpers.write_csv(folder / "questions.csv", [helpers.question("q1"), helpers.question("q2")])
    helpers.write_csv(folder / "other_questions.csv", helpers.OTHERS)
    (folder / "score_rules.json").write_text(json.dumps({"leakWords": ["[규칙]"]}), encoding="utf-8")
    (folder / "reason_rubric_v2.json").write_text(json.dumps(RUBRIC, ensure_ascii=False), encoding="utf-8")
    write_run(folder)
    return folder


def reply(answer, status=200):
    body = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
    }
    return httpx.Response(status, json=body)


class Model:
    """가짜 Gemini. 받은 요청을 기록하고 `answers`를 차례로(없으면 정상 판정을) 돌려준다."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(json.loads(request.content))
        answer = self.answers.pop(0) if self.answers else GOOD
        return answer if isinstance(answer, httpx.Response) else reply(answer)


def start(data, *extra, model=None, database=None, run="r1", e2e="e2e-1"):
    argv = ["--data", str(data), "--run", run, "--e2e-run", e2e, "--model", "m", *extra]
    transport = (model or Model()).transport
    return reasons.main(argv, database=database or FakeDatabase(), transport=transport)


def summary_of(data, run="r1"):
    return json.loads((data / "out" / run / "summary.json").read_text(encoding="utf-8"))


def record_of(data):
    with open(data / "reason_judgments_v2.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def never(request):
    raise AssertionError("보내지 않는다")


# ---------------------------------------------------------------- 무엇을 판정하나


def test_dry_run_counts_ai_reasons_of_recommendation_questions_and_sends_nothing(data, capsys):
    """추천 문항의 추천 이유만 센다. 그 밖 문항(o4)의 추천 3편은 대상이 아니다."""
    assert (
        reasons.main(
            ["--data", str(data), "--run", "r1", "--e2e-run", "e2e-1", "--dry-run"],
            database=FakeDatabase(),
            transport=httpx.MockTransport(never),
        )
        == 0
    )
    done = summary_of(data)
    assert done["counts"]["추천 이유"] == 6 and done["counts"]["판정할 이유"] == 6 and done["left"] == 6
    assert not (data / "reason_judgments_v2.csv").exists() and not (data / "reason_judgments_v2.meta.json").exists()
    shown = capsys.readouterr().out
    assert helpers.REASON not in shown and "잔잔한 영화" not in shown


def test_fallback_reasons_and_non_recommendations_are_left_out(data):
    rows = [rec("q1", ai=False, reason="고정 문구입니다.", code="M5"), helpers.error("q2"), *FULL[2:]]
    write_run(data, name="e2e-2", rows=rows)
    assert start(data, "--dry-run", e2e="e2e-2") == 0
    assert summary_of(data)["counts"]["추천 이유"] == 0


def test_real_run_with_nothing_to_judge_writes_neither_record_nor_standard(data):
    """판정할 추천 이유가 없으면 판정 기록도 기준 파일도 만들지 않는다(빈 기준 파일이 다음 실행의 기준이 되지 않게)."""
    write_run(data, name="e2e-2", rows=[helpers.error("q1"), helpers.error("q2"), *FULL[2:]])
    assert start(data, "--approve", "calls1", model=Model(), e2e="e2e-2") == 0
    assert not (data / "reason_judgments_v2.csv").exists() and not (data / "reason_judgments_v2.meta.json").exists()


def test_prompt_carries_question_card_and_reason_but_no_evidence(data):
    model = Model()
    assert start(data, "--approve", "calls6", model=model) == 0
    request = model.requests[0]
    text = request["contents"][0]["parts"][0]["text"]
    assert request["systemInstruction"] == {"parts": [{"text": "검수 지시 원문"}]}
    assert request["generationConfig"]["maxOutputTokens"] == 250 and request["generationConfig"]["temperature"] == 0
    assert request["generationConfig"]["responseSchema"] == reasons.SCHEMA
    assert "[요청] q1 잔잔한 영화" in text and f"[이유] {helpers.REASON}" in text
    assert "evidence" not in json.dumps(request, ensure_ascii=False)  # 근거는 묻지 않는다(이슈 #76)
    # 작품 정보는 서비스의 후보 카드 형식이다. 칸의 위치는 비워 보여 준다
    assert "- content_key: movie:1 | slot: -" in text and "줄거리: " + "가" * 250 + "\n" in text
    # 서비스의 후보 카드와 같은 값이다: 검색 함수가 주는 장르 이름·OTT 이름, 출연 앞의 3명과 감독(Codex F-RJ001)
    assert "영화 | 제목: 꿈의 설계자 (2020) | 장르: Drama | 110분 | 등급: 15 | OTT: Netflix" in text
    assert "출연: 배우1, 배우2, 배우3 / 감독: 감독1\n" in text and "배우4" not in text
    assert "근거 가능" not in text and text.count("\n  출연: ") == 1  # 서비스 카드처럼 근거 이름 목록이 없다


def test_card_of_a_tv_series_names_its_kind_and_creator(data):
    write_run(data, name="e2e-2", rows=[rec("q1", picks=("tv:1", "movie:2", "movie:3")), *FULL[1:]])
    tv = {"content_key": "tv:1", "media_type": "tv", "tv_kind": "series", "runtime_minutes": None, "crew": "작가1"}
    database = FakeDatabase(cards={"movie:1": tv | {"seasons": 2, "episodes": 16}})  # 가짜 ID는 번호만 본다
    model = Model()
    start(data, "--approve", "calls6", model=model, database=database, e2e="e2e-2")
    text = model.requests[0]["contents"][0]["parts"][0]["text"]
    assert "드라마 | 제목: 꿈의 설계자 (2020) | 장르: Drama | 2시즌 16화" in text and "/ 제작: 작가1\n" in text


def test_old_runs_with_evidence_are_judged_the_same_way(data):
    """예전 실행 결과에 evidence가 남아 있어도 읽지 않는다. 판정 ID와 질문이 같다(기준 실행을 새 기준으로 다시 판정)."""
    plain = Model()
    start(data, "--approve", "calls6", model=plain)
    rows = [rec("q1"), *FULL[1:]]
    rows[0]["response"]["recommendations"][0]["evidence"] = ["overview", "tags"]
    write_run(data, name="e2e-2", rows=rows)
    again = Model()
    assert start(data, "--approve", "calls6", model=again, run="r2", e2e="e2e-2") == 0
    assert again.requests == []  # 이미 같은 판정이 있다(evidence가 ID에 들어가지 않는다)


# ---------------------------------------------------------------- 판정 기록


def test_real_run_records_every_verdict_and_the_standard(data):
    bad = GOOD | {"supported": False, "unsupported_part": "수상 내역은\n정보에 없다", "spoiler": True}
    model = Model(GOOD, bad)
    assert start(data, "--approve", "calls6", model=model) == 0
    rows, done = record_of(data), summary_of(data)
    assert len(rows) == 6 and len(model.requests) == 6 and done["sent"] == 6 and done["left"] == 0
    assert [rows[1][name] for name in reasons.VERDICTS] == ["false", "true", "true"]
    assert rows[1]["note"] == "수상 내역은 정보에 없다" and rows[0]["note"] == ""
    assert {row["qid"] for row in rows} == {"q1", "q2"} and len({row["id"] for row in rows}) == 6
    saved = json.loads((data / "reason_judgments_v2.meta.json").read_text(encoding="utf-8"))
    assert saved == {
        "model": "m",
        "thinking": "budget0",
        "rubric": sha(data / "reason_rubric_v2.json"),
        "questions": sha(data / "questions.csv"),
    }
    assert done["recordAfter"] == sha(data / "reason_judgments_v2.csv") and done["recordBefore"] is None


def test_second_run_judges_nothing_already_recorded(data):
    start(data, "--approve", "calls6")
    model = Model()
    assert start(data, "--approve", "calls6", model=model, run="r2") == 0
    assert model.requests == [] and summary_of(data, "r2")["counts"]["이미 판정"] == 6 and len(record_of(data)) == 6


def test_changed_reason_is_a_new_judgment(data):
    """추천 이유가 달라지면 옛 판정을 쓰지 않는다. 같은 문항·같은 작품이어도 다시 판정한다."""
    start(data, "--approve", "calls6")
    write_run(data, name="e2e-2", rows=[rec("q1", reason="다른 이유예요."), *FULL[1:]])
    model = Model()
    assert start(data, "--approve", "calls6", model=model, run="r2", e2e="e2e-2") == 0
    counts = summary_of(data, "r2")["counts"]
    assert (
        (counts["이미 판정"], counts["판정할 이유"]) == (3, 3)
        and len(model.requests) == 3
        and len(record_of(data)) == 9
    )


def test_missing_or_malformed_verdicts_are_not_recorded(data):
    """판정이 하나라도 빠진 응답은 판정하지 않은 것으로 남긴다(Codex F-RJ002). 근거 판정은 묻지 않는다(이슈 #76)."""
    assert reasons.SCHEMA["required"] == ["supported", "spoiler", "connects_to_request"]
    partial = {"supported": True, "spoiler": False}  # connects_to_request가 없다
    wrong = GOOD | {"supported": "yes"}
    model = Model(partial, wrong, {"spoiler": False}, httpx.Response(200, text="JSON이 아니다"))
    assert start(data, "--approve", "calls6", model=model) == 1
    rows, done = record_of(data), summary_of(data)
    assert len(rows) == 2 and done["left"] == 4 and done["stopped"] == ""


def test_cap_is_checked_before_sending_and_stops_the_run_when_reached(data):
    with pytest.raises(SystemExit, match="필요한 최초 시도"):
        start(data, "--approve", "calls5", model=Model())
    assert not (data / "out" / "r1").exists() and not (data / "reason_judgments_v2.csv").exists()
    busy = httpx.Response(503)
    model = Model(busy, busy, GOOD)  # 첫 이유에 3번을 쓴다. 상한 6이면 네 번째 이유에서 멈춘다
    assert start(data, "--approve", "calls6", model=model) == 1
    done = summary_of(data)
    assert done["sent"] == 6 and done["stopped"] == "승인한 전송 횟수에 닿았다" and done["left"] == 2
    assert len(record_of(data)) == 4


def test_refusal_stops_the_run_and_keeps_what_was_judged(data):
    model = Model(GOOD, httpx.Response(401))
    assert start(data, "--approve", "calls6", model=model) == 1
    done = summary_of(data)
    assert "HTTP 401" in done["stopped"] and done["sent"] == 2 and done["left"] == 5 and len(record_of(data)) == 1


def test_without_approval_or_key_nothing_is_sent(data, monkeypatch):
    with pytest.raises(SystemExit, match="유료 호출"):
        start(data, model=Model())
    monkeypatch.delenv(reasons.KEY_ENV)
    with pytest.raises(SystemExit, match=reasons.KEY_ENV):
        start(data, "--approve", "calls6", model=Model())
    assert not (data / "out" / "r1").exists()


# ---------------------------------------------------------------- 쓸 수 없는 입력


def test_work_missing_from_the_database_is_reported_and_not_judged(data):
    model = Model()
    assert start(data, "--approve", "calls6", model=model, database=FakeDatabase(missing=["movie:2"])) == 1
    done = summary_of(data)
    assert done["counts"]["작품 정보를 만들지 못함"] == 2 and len(model.requests) == 4
    assert done["broken"] == [
        {"qid": "q1", "content_key": "movie:2", "reason": "KeyError"},
        {"qid": "q2", "content_key": "movie:2", "reason": "KeyError"},
    ]


def test_work_whose_key_differs_from_the_run_or_fails_the_service_check_is_not_judged(data):
    """DB의 작품 키가 실행 결과와 다르거나, 서비스가 받지 않는 값(러닝타임 0분)이면 판정하지 않고 알린다."""
    cards = {"movie:1": {"content_key": "movie:99"}, "movie:3": {"runtime_minutes": 0}}
    model = Model()
    assert start(data, "--approve", "calls6", model=model, database=FakeDatabase(cards=cards)) == 1
    done = summary_of(data)
    assert len(model.requests) == 2 and done["counts"]["작품 정보를 만들지 못함"] == 4
    assert {(item["content_key"], item["reason"]) for item in done["broken"]} == {
        ("movie:1", "ValueError"),
        ("movie:3", "ValidationError"),
    }


def test_both_queries_join_only_the_document_the_service_searches():
    """다시 적재해 옛 문서가 완료 상태로 남아도 한 작품이 한 줄이 되게, 서비스 설정의 활성·완료 임베딩이 붙은 문서만
    붙인다(Codex F-RJ004). 조인의 실제 동작은 가짜 DB로 볼 수 없어 인계 문서의 임시 PostgreSQL 확인으로 대신한다."""
    judge = importlib.import_module("eval.judge")
    profile = importlib.import_module("app.mapping").PROFILE
    clause = judge.CURRENT_DOCUMENT
    for value in (profile["model"], profile["document_format"], profile["document_task"]):
        assert f"'{value}'" in clause and "'" not in value
    assert "e.is_active and e.status = 'completed'" in clause and "d.generation_status = 'completed'" in clause
    for query in (judge.WORKS, reasons.CARDS):
        assert clause in query and query.count("rag.content_search_documents") == 1


def test_record_made_with_other_questions_or_another_rubric_is_not_extended(data):
    start(data, "--approve", "calls6")
    (data / "reason_rubric_v2.json").write_text(json.dumps(RUBRIC | {"system": "다른 지시"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="기준이 이번 실행과 달라 섞지 않는다.*rubric"):
        start(data, "--approve", "calls6", run="r2")
    (data / "reason_judgments_v2.meta.json").unlink()
    with pytest.raises(SystemExit, match="기준 파일"):
        start(data, "--approve", "calls6", run="r3")


@pytest.mark.parametrize(
    "rubric",
    [
        {"system": "지시"},
        {"system": "", "template": RUBRIC["template"]},
        RUBRIC | {"template": "[요청] {{question}} {{card}}"},
        RUBRIC | {"template": RUBRIC["template"] + " {{evidence}}"},  # 근거는 더 묻지 않는다
        RUBRIC | {"template": RUBRIC["template"] + " {{question}}"},
        RUBRIC | {"template": RUBRIC["template"] + " {{other}}"},
    ],
)
def test_rubric_must_have_the_instruction_and_the_three_placeholders_once(data, rubric):
    (data / "reason_rubric_v2.json").write_text(json.dumps(rubric, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="reason_rubric_v2.json") as caught:
        start(data, "--dry-run")
    if "template" in rubric and rubric["system"]:  # 틀이 틀린 경우: 필요한 세 이름을 알려 준다(Codex F-E7602)
        assert "{{question}}·{{card}}·{{reason}}" in str(caught.value)


def test_unfinished_run_is_refused(data):
    write_run(data, name="e2e-2", finished=False)
    with pytest.raises(SystemExit, match="끝까지 간 실행이 아니다"):
        start(data, "--dry-run", e2e="e2e-2")


# ---------------------------------------------------------------- 채점 도구와의 연결


def scored(data, name="s1", run="e2e-1"):
    assert score.main(["--data", str(data), "--run", run, "--name", name], database=FakeDatabase()) == 0
    return json.loads((data / "out" / name / "score.json").read_text(encoding="utf-8"))


def judged(done, name):
    return next(item for item in done["limits"] if item["지표"] == name)


def test_score_reports_the_reason_metrics_once_every_reason_is_judged(data):
    before = scored(data, "s0")
    assert [judged(before, name)["판정"] for name in score.NOT_JUDGED] == ["판정 없음"] * 2
    assert "미판정 6건" in judged(before, "충실도")["참고"] and before["summary"]["충실도"] is None
    bad = GOOD | {"supported": False, "spoiler": True, "connects_to_request": False}
    start(data, "--approve", "calls6", model=Model(bad))
    done = scored(data)
    summary = done["summary"]
    assert summary["추천 이유 판정"] == {"대상": 6, "판정됨": 6, "미판정": 0}
    assert (summary["충실도"], summary["스포일러"]) == (0.833, 0.167) and "출처 근거율" not in summary
    assert summary["요청과 연결(참고)"] == 0.833
    assert judged(done, "충실도") == {"지표": "충실도", "값": 0.833, "건수": "5/6", "기준": ">= 0.98", "판정": "미달"}
    assert judged(done, "스포일러")["판정"] == "미달"
    assert all(item["지표"] != "출처 근거율" for item in done["limits"])
    assert done["inputs"]["reasonJudgments"] == sha(data / "reason_judgments_v2.csv")


def test_score_gives_no_value_while_any_reason_is_unjudged(data):
    start(data, "--approve", "calls6", model=Model(GOOD, GOOD, {"spoiler": False}))
    done = scored(data)
    assert done["summary"]["추천 이유 판정"] == {"대상": 6, "판정됨": 5, "미판정": 1}
    assert done["summary"]["충실도"] is None and judged(done, "스포일러")["판정"] == "판정 없음"


def test_score_lists_which_reasons_are_unjudged_and_why(data):
    """세 지표가 빈 까닭을 찾을 수 있게 빠진 이유마다 문항·작품·판정 id·까닭을 남긴다(Codex F-RJ003)."""
    start(data, "--approve", "calls6", model=Model(GOOD, {"spoiler": False}))
    database = FakeDatabase(missing=["movie:3"])
    assert score.main(["--data", str(data), "--run", "e2e-1", "--name", "s1"], database=database) == 0
    with open(data / "out" / "s1" / "unjudged_reasons.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    judged_ids = {row["id"] for row in record_of(data)}
    assert [(row["run"], row["qid"], row["content_key"], row["why"]) for row in rows] == [
        ("e2e-1", "q1", "movie:2", "판정 없음"),
        ("e2e-1", "q1", "movie:3", "작품 정보를 만들지 못함(KeyError)"),
        ("e2e-1", "q2", "movie:3", "작품 정보를 만들지 못함(KeyError)"),
    ]
    assert len(rows[0]["id"]) == 24 and rows[0]["id"] not in judged_ids
    assert [row["id"] for row in rows[1:]] == ["", ""]
    assert helpers.REASON not in (data / "out" / "s1" / "unjudged_reasons.csv").read_text(encoding="utf-8")
    done = json.loads((data / "out" / "s1" / "score.json").read_text(encoding="utf-8"))
    assert done["summary"]["추천 이유 판정"] == {"대상": 6, "판정됨": 3, "미판정": 3}


def test_score_passes_when_every_reason_is_fine(data):
    start(data, "--approve", "calls6")
    done = scored(data)
    assert [judged(done, name)["판정"] for name in score.NOT_JUDGED] == ["통과"] * 2


def test_score_does_not_reuse_judgments_of_other_reasons_or_other_questions(data):
    start(data, "--approve", "calls6")
    write_run(data, name="e2e-2", rows=[rec("q1", reason="다른 이유예요."), *FULL[1:]])
    done = scored(data, run="e2e-2")
    assert done["summary"]["추천 이유 판정"] == {"대상": 6, "판정됨": 3, "미판정": 3}
    meta = data / "reason_judgments_v2.meta.json"
    meta.write_text(
        json.dumps(json.loads(meta.read_text(encoding="utf-8")) | {"questions": "0" * 64}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="추천 이유 판정 기록이 지금 문항 파일로 만든 것이 아니다"):
        score.main(["--data", str(data), "--run", "e2e-1", "--name", "s9"], database=FakeDatabase())


def test_malformed_record_is_refused(data):
    start(data, "--approve", "calls6")
    path = data / "reason_judgments_v2.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")  # 같은 판정이 두 번
    with pytest.raises(SystemExit, match="같은 판정이 두 번"):
        start(data, "--dry-run", run="r2")
    path.write_text("\n".join([lines[0], lines[1].replace("true", "yes", 1)]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="true·false"):
        score.main(["--data", str(data), "--run", "e2e-1", "--name", "s9"], database=FakeDatabase())
