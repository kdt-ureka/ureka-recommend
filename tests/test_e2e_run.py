"""실행 도구(eval/e2e_run.py). Gemini·DB·실제 평가 데이터 없이 가짜 값으로만 본다(외부 호출 없음)."""

import asyncio
import csv
import importlib
import json
from pathlib import Path

import httpx
import pytest

from app.errors import SearchError
from tests.test_interpret import gemini_reply, model_output
from tests.test_recommend import gen, pick
from tests.test_reference_titles import FOUND, with_titles
from tests.test_search_v2 import make_result, uid

if not (Path(__file__).resolve().parents[1] / "eval" / "e2e_run.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는 이유는 tests/test_search_eval.py와 같다(로컬과 Docker의 린트 결과가 달라진다).
e2e = importlib.import_module("eval.e2e_run")

KEY = "AIzaSyntheticKeyNeverPrinted0000"
DSN = "postgresql://synthetic-user:synthetic-password@db.test/content_db"
RULES = json.loads((Path(e2e.ROOT) / "app" / "mappings" / "genre-map-v1.json").read_text(encoding="utf-8"))
NETFLIX = RULES["activeOttProviderIds"][0]
INACTIVE = uid(900)
GENERATE = "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent"
EMBED = "https://generativelanguage.googleapis.com/v1beta/models/m:embedContent"


def question(qid="q1", hard=None):
    query = {"hard_filters": hard or {}, "semantic_elements": ["잔잔한"]}
    return {
        "qid": qid,
        "question": f"{qid} 잔잔한 영화",
        "question_type": "분위기",
        "structured_query": json.dumps(query, ensure_ascii=False),
        "relevant_content_keys": "movie:1",
    }


def picks():
    """가짜 검색 결과(관련도 2 + 유명작 1)에서 3편을 고르는 생성 응답."""
    return gen(pick("movie:101"), pick("movie:102"), pick("movie:121", "famous"))


class World:
    """가짜 Gemini와 가짜 검색 함수. 받은 요청을 기록한다. `replies`는 생성 호출이 차례로 받을 응답이다."""

    def __init__(self, monkeypatch, replies):
        self.replies, self.generate, self.embed, self.searches, self.probes = list(replies), [], [], [], []
        self.probe_error = self.search_error = self.embed_reply = None
        monkeypatch.setattr("app.search_v2.search_v2", self.search)
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == KEY
        if request.url.path.endswith(":embedContent"):
            self.embed.append(json.loads(request.content)["content"]["parts"][0]["text"])
            return httpx.Response(200, json=self.embed_reply or {"embedding": {"values": [1] + [0] * 1023}})
        self.generate.append(json.loads(request.content))
        reply = self.replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else gemini_reply(reply)

    async def search(self, settings, vector, spec, deadline):
        assert settings.pg_dsn.get_secret_value() == DSN
        if self.search_error:
            raise self.search_error
        if (spec["relevance_limit"], spec["famous_limit"]) == (1, 0):  # 시작 전 검색 함수 확인
            self.probes.append(spec)
            if self.probe_error:
                raise self.probe_error
            return make_result(spec, 1, 0, 0.0)
        self.searches.append(spec)
        return make_result(spec, 2, 1, 0.0)


class FakeDatabase:
    """작품 정보를 읽는 DB. 가짜 검색 결과의 작품 ID(uid(n, 4))를 작품 키(movie:100+n)로 돌려준다."""

    def __init__(self, unknown=(), twice=()):
        self.unknown, self.twice, self.statements = set(unknown), set(twice), []

    def rows(self, statement):
        self.statements.append(statement)
        if "ott_providers" in statement:
            return [["netflix", NETFLIX], ["watcha", INACTIVE]]
        if "preference_options" in statement:
            return [["GENRE", uid(1), "드라마"], ["MOOD", uid(2), "우울"], ["CONTENT_TYPE", uid(3), "영화"]]
        if "is_searchable" in statement:
            return [["42"]]
        ids = [part.strip().strip("'") for part in statement.rsplit("in (", 1)[1].split(")")[0].split(",")]
        rows = [[value, f"movie:{100 + int(value[-12:])}"] for value in ids if value not in self.unknown]
        return rows + [[value, "tv:1"] for value in ids if value in self.twice]


@pytest.fixture
def data(tmp_path, monkeypatch):
    """저장소 밖 데이터 폴더. 추천 문항 둘과 그 밖 문항 하나."""
    monkeypatch.setenv(e2e.KEY_ENV, KEY)
    monkeypatch.setenv(e2e.DSN_ENV, DSN)
    folder = tmp_path / "data"
    folder.mkdir()
    write_questions(folder, [question("q1"), question("q2", {"on_netflix": True})])
    other = "qid,question,intent_label,question_type,expected_answer\nq9,기생충 결말 알려줘,데이터 밖,의도 분류,\n"
    (folder / "other_questions.csv").write_text(other, encoding="utf-8")
    return folder


def write_questions(folder, rows):
    with open(folder / "questions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def command(data, *extra):
    return ["--data", str(data), "--run", "e2e-1", *extra]


def start(data, world, *extra, database=None):
    return e2e.main(command(data, *extra), database=database or FakeDatabase(), transport=world.transport)


def summary_of(data):
    return json.loads((data / "out" / "e2e-1" / "summary.json").read_text(encoding="utf-8"))


def rows_of(data):
    text = (data / "out" / "e2e-1" / "results.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def never(request):
    raise AssertionError("보내지 않는다")


OUT_OF_SCOPE = model_output(intent="out_of_scope")
THREE = [model_output(), picks(), model_output(), picks(), OUT_OF_SCOPE]  # q1, q2, q9가 차례로 받는 응답


# ---------------------------------------------------------------- 전송 감시


def guarded(cap, handler):
    return e2e.Guard(cap, lambda: httpx.MockTransport(handler))


def send(guard, url=GENERATE, method="POST"):
    async def go():
        async with httpx.AsyncClient(transport=guard) as client:
            return await client.request(method, url, json={})

    return asyncio.run(go())


def test_guard_counts_each_send_by_kind():
    guard = guarded(5, lambda request: httpx.Response(200, json={"ok": True}))
    assert (
        send(guard).json() == {"ok": True} and send(guard, EMBED).status_code == 200 and send(guard).status_code == 200
    )
    assert guard.sent == {"generate": 2, "embed": 1} and guard.total() == 3


def test_guard_does_not_send_past_cap():
    sent = []
    guard = guarded(2, lambda request: sent.append(1) or httpx.Response(503))
    send(guard)
    send(guard, EMBED)
    with pytest.raises(e2e.CapReached):
        send(guard)
    assert len(sent) == 2 and guard.total() == 2


@pytest.mark.parametrize(
    ("url", "method"),
    [
        ("https://example.com/v1beta/models/m:generateContent", "POST"),
        ("http://generativelanguage.googleapis.com/v1beta/models/m:generateContent", "POST"),
        ("https://generativelanguage.googleapis.com/v1beta/models/m:countTokens", "POST"),
        ("https://generativelanguage.googleapis.com/v1beta/files", "POST"),
        (GENERATE, "GET"),
        ("https://cloud.langfuse.com/api/public/ingestion", "POST"),
    ],
)
def test_guard_blocks_everything_but_gemini_generate_and_embed(url, method):
    guard = guarded(5, never)
    with pytest.raises(e2e.Blocked):
        send(guard, url, method)
    assert guard.total() == 0


def test_guard_stop_is_not_swallowed_by_service_error_handling():
    """서비스 코드는 통신 오류를 잡아 재시도한다. 감시가 멈춘 것은 그 처리에 잡히지 않아야 한다."""
    for stop in (e2e.CapReached, e2e.Blocked):
        assert not issubclass(stop, Exception)


# ---------------------------------------------------------------- 요청과 설정


def test_build_request_is_a_first_chat_request_that_the_contract_accepts():
    body = e2e.build_request("r1", "q1", "잔잔한 영화", [NETFLIX], e2e.datetime.now(e2e.UTC))
    request = e2e.RagRequest.model_validate(body)
    assert request.requestId == "eval-r1-q1" and request.requestKind == "CHAT" and request.targetCount == 3
    assert request.previousInterpretation is None and request.preferences.ottProviderIds == [NETFLIX]
    assert body["conditions"] == {} and body["finalOverrides"] == {} and body["excludedContentIds"] == []


def test_fixed_settings_ignore_environment_and_dotenv(monkeypatch):
    for name, value in (("MOCK_MODE", "true"), ("SEARCH_ENABLED", "false"), ("CONDITION_NOTICE_ENABLED", "true")):
        monkeypatch.setenv(name, value)
    for name, value in (("GENERATION_MODEL", "other-model"), ("MAX_ATTEMPTS", "1"), ("CANDIDATE_LIMIT", "99")):
        monkeypatch.setenv(name, value)
    for name, value in (("LANGFUSE_ENABLED", "true"), ("LANGFUSE_PUBLIC_KEY", "pk"), ("LANGFUSE_SECRET_KEY", "sk")):
        monkeypatch.setenv(name, value)
    for name, value in (("LANGFUSE_ENVIRONMENT", "잘못된 값"), ("MOCK_CONTENT_IDS", "not json"), ("PG_DSN", "env-dsn")):
        monkeypatch.setenv(name, value)  # 쓰지 않는 설정에 틀린 값이 있어도 설정 생성이 달라지지 않는다
    settings = e2e.fixed_settings(KEY, DSN)
    assert settings.langfuse_environment == "" and len(settings.mock_content_ids) == 3
    assert (settings.mock_mode, settings.search_enabled, settings.condition_notice_enabled) == (False, True, False)
    assert settings.condition_limit_notice_enabled is False and settings.langfuse_enabled is False
    assert (settings.generation_model, settings.max_attempts, settings.candidate_limit) == (
        "gemini-3.1-flash-lite",
        3,
        20,
    )
    assert (
        settings.langfuse_public_key.get_secret_value() == "" and settings.langfuse_secret_key.get_secret_value() == ""
    )
    assert settings.gemini_api_key.get_secret_value() == KEY and settings.pg_dsn.get_secret_value() == DSN
    assert Path(settings.mapping_file).is_file()


def test_every_setting_is_either_fixed_here_or_a_secret():
    """서비스에 설정이 새로 생기면 이 도구가 환경 변수를 따르게 된다. 그때 이 시험이 실패해 알려 준다."""
    known = set(e2e.SWITCHES) | set(e2e.DEFAULTS)
    known |= {"gemini_api_key", "pg_dsn", "internal_service_token", "content_base_url", "mapping_file"}
    known |= {"langfuse_public_key", "langfuse_secret_key"}
    not_used = {
        "langfuse_base_url",
        "langfuse_environment",
        "mock_content_ids",
        "legacy_internal_token",
        "recommend_metrics_token",
    }  # 꺼 둔 기능과 모의 모드의 값, 지표 주소(HTTP 진입점)에서만 쓰는 토큰(이슈 #116)
    assert set(e2e.Settings.model_fields) - known == not_used


def test_labels_come_from_active_options_of_the_four_kinds():
    table = e2e.labels_from(FakeDatabase())
    assert table == {"genres": {uid(1): "드라마"}, "situations": {}, "moods": {uid(2): "우울"}, "eras": {}}


def test_plan_moves_ott_flags_to_subscribed_providers_and_keeps_unreadable_questions_out():
    rows = [question("q1"), question("q2", {"on_netflix": True}), question("q3", {"on_watcha": True})]
    rows += [question("q4", {"on_tving": True}), question("q5") | {"structured_query": "{}"}]
    rows += [question("q6", {"on_netflix": "yes"}), question("q7") | {"structured_query": '{"hard_filters": []}'}]
    rows += [question("q8") | {"structured_query": "not json"}]
    providers = {"netflix": NETFLIX, "watcha": INACTIVE}
    items, broken = e2e.plan("r1", rows, [], providers, set(RULES["activeOttProviderIds"]))
    assert [(item["qid"], item["otts"]) for item in items] == [("q1", []), ("q2", [NETFLIX])]
    assert [item["qid"] for item in broken] == ["q3", "q4", "q5", "q6", "q7", "q8"]
    assert "매핑" in broken[0]["reason"] and "DB에 없는" in broken[1]["reason"]


def test_plan_reports_requests_the_contract_rejects_without_echoing_the_question():
    """질문이 계약의 길이를 넘으면 보내기 전에 걸러내고, 사유에 질문을 싣지 않는다(F-R004)."""
    secret = "비밀스러운질문" * 300  # 2,000자를 넘는다
    rows = [question("q1") | {"question": secret}]
    other = [{"qid": "q9", "question": secret, "intent_label": "데이터 밖", "expected_answer": ""}]
    items, broken = e2e.plan("r1", rows, other, {}, set())
    assert items == [] and [item["qid"] for item in broken] == ["q1", "q9"]
    for item in broken:
        assert "query" in item["reason"] and "비밀" not in item["reason"] and len(item["reason"]) < 200


# ---------------------------------------------------------------- 문항 하나


def one(monkeypatch, replies, body=None, **settings):
    world = World(monkeypatch, replies)
    config = e2e.fixed_settings(KEY, DSN).model_copy(update=settings)
    guard = e2e.Guard(50, lambda: world.transport)
    app = e2e.prepare(config, e2e.labels_from(FakeDatabase()), guard)
    body = body or e2e.build_request("r1", "q1", "잔잔한 영화", [], e2e.datetime.now(e2e.UTC))
    return asyncio.run(e2e.run_one(app, config, body)), world, guard


def test_run_one_runs_the_real_pipeline_to_three_recommendations(monkeypatch):
    row, world, guard = one(monkeypatch, [model_output(), picks()])
    assert row["outcome"] == "OK" and row["status"] == 200 and row["response"]["responseType"] == "RECOMMEND"
    assert e2e.picked(row["response"]) == [uid(1, 4), uid(2, 4), uid(21, 4)]
    assert set(row["response"]["metadata"]["execution"]) == {"interpret", "embedding", "search", "generate"}
    assert guard.sent == {"generate": 2, "embed": 1} and len(world.searches) == 1
    assert (
        world.searches[0]["policy_version"] == "rag-rerank-v2"
        and world.searches[0]["mapping_version"] == "genre-map-v1"
    )


def test_run_one_records_service_errors_as_results(monkeypatch):
    row, _, guard = one(monkeypatch, [httpx.Response(503)] * 3)  # 일시 오류가 이어지면 서비스가 오류로 끝낸다
    assert (row["outcome"], row["status"]) == ("service_error", 503) and row["code"]
    assert row["response"] is None and guard.sent == {"generate": 3, "embed": 0}


KEY_INVALID = {
    "error": {
        "code": 400,
        "message": "API key not valid. Please pass a valid API key.",
        "status": "INVALID_ARGUMENT",
        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
    }
}
BAD_REQUEST = {"error": {"code": 400, "message": "Request contains an invalid argument.", "status": "INVALID_ARGUMENT"}}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401),
        httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED"}}),
        httpx.Response(404, json={"error": {"message": "models/m is not found"}}),
        httpx.Response(400, json=KEY_INVALID),
        httpx.Response(400, json={"error": {"details": [{"reason": "API_KEY_INVALID"}]}}),
        httpx.Response(400, json={"error": {"message": "API Key not found. Please pass a valid API key."}}),
        httpx.Response(400, json={"error": {"message": "API key expired. Please renew the API key."}}),
        httpx.Response(400, json={"error": {"message": "Invalid API key provided."}}),
        httpx.Response(400, json={"error": {"status": "UNAUTHENTICATED"}}),
    ],
)
def test_guard_stops_when_the_key_or_model_is_refused(response):
    """키·권한·모델 이름이 틀리면 모든 요청이 같은 응답이다. 서비스의 오류 처리에 잡히지 않고 올라온다."""
    guard = guarded(5, lambda request: response)
    with pytest.raises(e2e.Refused) as stopped:
        send(guard)
    assert stopped.value.args == (response.status_code,) and guard.total() == 1
    assert not issubclass(e2e.Refused, Exception)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, json=BAD_REQUEST),
        httpx.Response(400),
        httpx.Response(400, text="not json"),
        httpx.Response(400, json=[]),
        httpx.Response(400, json={"error": "문자열"}),
        httpx.Response(400, json={"error": {"details": ["x", None], "message": None}}),
        # "api key"라는 글자가 있어도 키가 틀렸다는 말이 아니면 그 요청만의 문제다
        httpx.Response(400, json={"error": {"message": "Invalid value at contents.parts.text: mentions api key"}}),
        httpx.Response(
            400, json={"error": {"message": "Do not include an API key in the prompt.", "status": "INVALID_ARGUMENT"}}
        ),
        httpx.Response(413),
        httpx.Response(422, json=BAD_REQUEST),
    ],
)
def test_guard_hands_a_request_specific_rejection_back_to_the_service(response):
    """그 요청만의 문제일 수 있는 거절은 서비스가 정한 결과(오류나 대체 추천)가 평가에 남아야 한다(F-R010)."""
    guard = guarded(5, lambda request: response)
    assert send(guard).status_code == response.status_code and guard.total() == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_guard_passes_retryable_failures_back_to_the_service(status):
    guard = guarded(5, lambda request: httpx.Response(status))
    assert send(guard).status_code == status


def test_run_one_records_non_search_answers(monkeypatch):
    row, world, guard = one(monkeypatch, [OUT_OF_SCOPE])
    assert row["outcome"] == "OK" and row["response"]["responseType"] == "OUT_OF_SCOPE"
    assert e2e.picked(row["response"]) == [] and guard.sent == {"generate": 1, "embed": 0} and world.searches == []


def test_run_one_records_unexpected_service_exceptions_as_500_like_the_server(monkeypatch):
    world = World(monkeypatch, [model_output(), picks()])

    async def broken(settings, vector, spec, deadline):
        raise RuntimeError("비밀 내용이 든 오류 문구")

    monkeypatch.setattr("app.search_v2.search_v2", broken)
    config = e2e.fixed_settings(KEY, DSN)
    app = e2e.prepare(config, e2e.labels_from(FakeDatabase()), e2e.Guard(50, lambda: world.transport))
    body = e2e.build_request("r1", "q1", "잔잔한 영화", [], e2e.datetime.now(e2e.UTC))
    row = asyncio.run(e2e.run_one(app, config, body))
    # 서버의 미들웨어는 이런 예외에 500 INTERNAL_ERROR로 답한다. 사유는 종류 이름만 남긴다
    assert (row["outcome"], row["status"], row["code"]) == ("service_error", 500, "INTERNAL_ERROR")
    assert row["error"] == "RuntimeError" and "비밀" not in json.dumps(row, ensure_ascii=False)


def test_run_one_marks_a_request_it_cannot_build_as_a_tool_error(monkeypatch):
    body = e2e.build_request("r1", "q1", "잔잔한 영화", ["not-a-uuid"], e2e.datetime.now(e2e.UTC))
    row, world, guard = one(monkeypatch, [], body=body)
    assert (row["outcome"], row["status"]) == ("tool_error", None) and "ValidationError" in row["error"]
    assert guard.total() == 0 and world.searches == []


def test_run_one_records_a_database_failure_as_the_service_would_answer(monkeypatch):
    world = World(monkeypatch, [model_output(), picks()])

    async def down(settings, vector, spec, deadline):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")

    monkeypatch.setattr("app.search_v2.search_v2", down)
    config = e2e.fixed_settings(KEY, DSN)
    app = e2e.prepare(config, e2e.labels_from(FakeDatabase()), e2e.Guard(50, lambda: world.transport))
    body = e2e.build_request("r1", "q1", "잔잔한 영화", [], e2e.datetime.now(e2e.UTC))
    row = asyncio.run(e2e.run_one(app, config, body))
    assert (row["outcome"], row["status"], row["code"]) == ("service_error", 503, "COMMON_SERVICE_UNAVAILABLE")


def test_run_one_never_calls_the_content_service(monkeypatch):
    """화면 선택지 이름은 DB에서 채워 둔 값을 쓴다. content 주소로 나가면 감시가 막는다."""
    row, _, _ = one(monkeypatch, [model_output(), picks()])
    assert row["outcome"] == "OK"


def test_masked_hides_key_shaped_text_anywhere():
    row = {"a": [f"앞 {KEY} 뒤"], "b": {"c": KEY}, "n": 3, "none": None}
    assert e2e.masked(row) == {"a": ["앞 [MASKED] 뒤"], "b": {"c": "[MASKED]"}, "n": 3, "none": None}


def test_keys_of_rejects_values_that_are_not_ids():
    with pytest.raises(ValueError, match="작품 ID"):
        e2e.keys_of(FakeDatabase(), ["x'; drop table"])
    assert e2e.keys_of(FakeDatabase(), []) == {}
    with pytest.raises(ValueError, match="둘 이상"):
        e2e.keys_of(FakeDatabase(twice={uid(1, 4)}), [uid(1, 4)])


# ---------------------------------------------------------------- 명령 전체


def test_dry_run_sends_nothing_and_needs_no_key(data, monkeypatch, capsys):
    monkeypatch.delenv(e2e.KEY_ENV)
    monkeypatch.delenv(e2e.DSN_ENV)
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    assert start(data, world, "--dry-run") == 0
    summary = summary_of(data)
    assert (
        summary["dryRun"] is True
        and summary["finished"] is False
        and not (data / "out" / "e2e-1" / "results.jsonl").exists()
    )
    assert (
        summary["counts"]["문항"] == 3 and summary["counts"]["추천 문항"] == 2 and summary["counts"]["그 밖 문항"] == 1
    )
    assert summary["counts"]["전송(재시도 포함 최대)"] == 36 and world.searches == []
    assert summary["fixed"]["settings"]["search_enabled"] is True and summary["fixed"]["promptVersions"]["generate"]
    printed = capsys.readouterr().out
    assert "잔잔한" not in printed and "기생충" not in printed


def test_real_run_writes_one_row_per_question_and_a_finished_summary(data, monkeypatch, capsys):
    world = World(monkeypatch, THREE)
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [(row["qid"], row["set"], row["label"], row["outcome"]) for row in rows] == [
        ("q1", "rec", "", "OK"),
        ("q2", "rec", "", "OK"),
        ("q9", "other", "데이터 밖", "OK"),
    ]
    assert rows[0]["picks"] == ["movie:101", "movie:102", "movie:121"] and rows[2]["picks"] == []
    assert rows[0]["sends"] == {"generate": 2, "embed": 1} and rows[2]["sends"] == {"generate": 1, "embed": 0}
    assert rows[1]["ottProviderIds"] == [NETFLIX] and world.searches[1]["ott_provider_ids"] == [NETFLIX]
    assert world.searches[0]["ott_provider_ids"] == []
    assert rows[0]["requestId"] == "eval-e2e-1-q1" and rows[0]["response"]["recommendations"][0]["reason"]
    assert summary["finished"] is True and summary["stopped"] == "" and summary["done"] == 3
    assert summary["scope"] == "full" and summary["only"] == [] and len(world.probes) == 1
    assert summary["outcomes"]["internalError"] == 0 and summary["outcomes"]["dbFailure"] == 0
    assert all(row["dbFailure"] is False for row in rows)
    assert summary["sent"] == {"generate": 5, "embed": 2} and summary["outcomes"]["OK"] == 3
    text = json.dumps(summary) + json.dumps(rows) + capsys.readouterr().out
    assert KEY not in text and "synthetic-password" not in text


def test_real_run_prints_counts_only(data, monkeypatch, capsys):
    world = World(monkeypatch, THREE)
    start(data, world, "--approve", "calls20")
    printed = capsys.readouterr().out
    for hidden in ("잔잔한", "기생충", "movie:", "좋아요", NETFLIX):
        assert hidden not in printed


def test_real_run_stops_at_cap_without_writing_the_interrupted_question(data, monkeypatch):
    world = World(monkeypatch, THREE)
    assert start(data, world, "--approve", "calls4") == 1  # q1이 3번 쓰고, q2는 해석 뒤 임베딩에서 멈춘다
    rows, summary = rows_of(data), summary_of(data)
    assert [row["qid"] for row in rows] == ["q1"] and summary["done"] == 1
    assert summary["finished"] is False and "승인한 전송 횟수" in summary["stopped"]
    assert summary["sent"] == {"generate": 3, "embed": 0} or sum(summary["sent"].values()) == 4
    assert len(world.generate) + len(world.embed) == 4


def test_real_run_requires_approval_key_and_dsn(data, monkeypatch):
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit, match="--approve"):
        start(data, world)
    with pytest.raises(SystemExit, match="문항 수"):
        start(data, world, "--approve", "calls2")
    for name in (e2e.KEY_ENV, e2e.DSN_ENV):
        monkeypatch.delenv(name)
        with pytest.raises(SystemExit, match=name):
            start(data, world, "--approve", "calls20")
        monkeypatch.setenv(name, "x")
    assert not (data / "out" / "e2e-1").exists()


@pytest.mark.parametrize("database", [FakeDatabase(unknown={uid(2, 4)}), FakeDatabase(twice={uid(2, 4)})])
def test_recommended_work_without_one_key_makes_the_run_unfinished(data, monkeypatch, database):
    """추천된 작품을 평가의 작품 키에 연결하지 못하면 정상 완료로 남기지 않는다(F-R002)."""
    world = World(monkeypatch, THREE)
    assert start(data, world, "--approve", "calls20", database=database) == 1
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["outcome"] == "tool_error" and rows[0]["response"]["recommendations"]
    assert rows[2]["outcome"] == "OK" and rows[2]["picks"] == []  # 정상적으로 0편인 문항은 그대로다
    assert summary["finished"] is False and summary["outcomes"]["tool_error"] == 2 and summary["done"] == 3


def test_unrunnable_question_stops_the_real_run_before_any_request(data, monkeypatch, capsys):
    """돌릴 수 없는 문항이 있으면 이미 비교에 쓸 수 없는 실행이다. 나머지를 유료로 돌리지 않는다(F-R003)."""
    write_questions(data, [question("q1"), question("q2", {"on_watcha": True})])
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit, match="q2") as stopped:
        start(data, world, "--approve", "calls20")
    assert "잔잔한" not in str(stopped.value) and world.probes == [] and not (data / "out" / "e2e-1").exists()


def test_dry_run_reports_unrunnable_questions_and_fails(data, monkeypatch):
    write_questions(
        data, [question("q1"), question("q2", {"on_watcha": True}), question("q3") | {"question": "가" * 2001}]
    )
    assert start(data, World(monkeypatch, []), "--dry-run") == 1
    summary = summary_of(data)
    assert [item["qid"] for item in summary["broken"]] == ["q2", "q3"] and summary["counts"]["돌리지 못하는 문항"] == 2
    assert "가가가" not in json.dumps(summary, ensure_ascii=False)


def test_search_database_is_checked_before_any_model_request(data, monkeypatch):
    """검색 DB에 닿지 않으면 해석·임베딩을 보내기 전에 멈춘다(F-R001)."""
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    world.probe_error = SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    with pytest.raises(SystemExit, match="검색 DB 확인에 실패"):
        start(data, world, "--approve", "calls20")
    world.probe_error = RuntimeError("접속 정보가 든 오류 문구")
    with pytest.raises(SystemExit, match="RuntimeError") as stopped:
        start(data, world, "--approve", "calls20")
    assert "접속 정보" not in str(stopped.value) and len(world.probes) == 2 and not (data / "out" / "e2e-1").exists()


def test_search_database_failure_during_the_run_makes_it_unfinished(data, monkeypatch):
    """실행 중 검색 DB 쪽 실패는 서비스가 503으로 답하지만 평가 환경의 문제다. 완료로 남기지 않는다(F-R001)."""
    world = World(monkeypatch, THREE)
    real = world.search

    async def flaky(settings, vector, spec, deadline):
        if len(world.searches) == 1 and spec["relevance_limit"] != 1:  # 두 번째 문항의 검색에서 DB가 끊긴다
            world.searches.append(spec)
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        return await real(settings, vector, spec, deadline)

    monkeypatch.setattr("app.search_v2.search_v2", flaky)
    world.replies = [model_output(), picks(), model_output(), OUT_OF_SCOPE]
    assert start(data, world, "--approve", "calls20") == 1
    rows, summary = rows_of(data), summary_of(data)
    assert [(row["qid"], row["outcome"], row["status"], row["dbFailure"]) for row in rows] == [
        ("q1", "OK", 200, False),
        ("q2", "service_error", 503, True),
        ("q9", "OK", 200, False),
    ]
    assert summary["finished"] is False and summary["outcomes"]["dbFailure"] == 1


def test_search_timeout_is_a_service_result_not_a_database_failure(data, monkeypatch):
    world = World(monkeypatch, THREE)
    real = world.search

    async def slow(settings, vector, spec, deadline):
        if len(world.searches) == 1 and spec["relevance_limit"] != 1:
            world.searches.append(spec)
            raise SearchError(504, "AI_TIMEOUT", transient=True)
        return await real(settings, vector, spec, deadline)

    monkeypatch.setattr("app.search_v2.search_v2", slow)
    world.replies = [model_output(), picks(), model_output(), OUT_OF_SCOPE]
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[1]["outcome"], rows[1]["status"], rows[1]["dbFailure"]) == ("service_error", 504, False)
    assert summary["finished"] is True


def test_service_exception_is_counted_as_500_and_the_run_still_finishes(data, monkeypatch):
    """서비스 코드의 예외는 평가에 쓰는 결과다(추천 0편). 실행을 버리지 않고 요약에 따로 센다(F-R006, L-069)."""
    world = World(monkeypatch, THREE)
    real = e2e.pipeline.run
    calls = []

    async def buggy(app, settings, request, deadline):
        calls.append(request.requestId)
        if len(calls) == 2:
            raise KeyError("후보 코드의 버그")
        return await real(app, settings, request, deadline)

    monkeypatch.setattr(e2e.pipeline, "run", buggy)
    world.replies = [model_output(), picks(), OUT_OF_SCOPE]
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[1]["outcome"], rows[1]["status"], rows[1]["code"], rows[1]["picks"]) == (
        "service_error",
        500,
        "INTERNAL_ERROR",
        [],
    )
    assert summary["finished"] is True and summary["outcomes"]["internalError"] == 1


def test_real_run_reads_everything_through_the_service_database_address(data, monkeypatch):
    """본 실행은 작품 키도 서비스가 검색하는 주소로 읽는다. 다른 DB를 볼 수 있는 --docker는 받지 않는다(F-R001)."""
    seen = []

    class Recording(FakeDatabase):
        def __init__(self, dsn):
            super().__init__()
            seen.append(dsn)

    monkeypatch.setattr(e2e, "Reader", Recording)
    monkeypatch.setenv("EVAL_PG_DSN", "postgresql://other-database")
    world = World(monkeypatch, THREE)
    assert e2e.main(command(data, "--approve", "calls20"), transport=world.transport) == 0
    assert seen == [DSN]
    with pytest.raises(SystemExit, match="--docker"):
        e2e.main(["--data", str(data), "--run", "e2e-2", "--approve", "calls20", "--docker", "x"])


def test_only_runs_the_named_questions_and_marks_the_run_partial(data, monkeypatch):
    world = World(monkeypatch, [model_output(), picks()])
    assert start(data, world, "--approve", "calls5", "--only", "q2") == 0
    summary = summary_of(data)
    assert [row["qid"] for row in rows_of(data)] == ["q2"]
    assert summary["scope"] == "partial" and summary["only"] == ["q2"] and summary["finished"] is True


@pytest.mark.parametrize("only", ["q7", "q1,q7", "q1,q1", ","])
def test_only_rejects_unknown_or_repeated_ids_before_any_request(data, monkeypatch, only):
    """없는 번호를 조용히 빼면 일부만 돈 실행이 전체처럼 남는다(F-R007)."""
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit, match="--only"):
        start(data, world, "--approve", "calls5", "--only", only)
    assert world.probes == [] and not (data / "out" / "e2e-1").exists()


def test_both_question_files_are_required_and_ids_must_not_overlap(data, monkeypatch):
    (data / "other_questions.csv").write_text(
        "qid,question,intent_label,expected_answer\nq1,겹치는 번호,데이터 밖,\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="같은 문항 번호"):
        start(data, World(monkeypatch, []), "--dry-run")
    (data / "other_questions.csv").unlink()
    for mode in (("--dry-run",), ("--approve", "calls20")):
        with pytest.raises(SystemExit, match="other_questions.csv"):
            start(data, World(monkeypatch, []), *mode)
    assert not (data / "out" / "e2e-1").exists()


def test_run_name_and_existing_run_are_refused(data, monkeypatch):
    with pytest.raises(SystemExit, match="실행 이름"):
        e2e.main(["--data", str(data), "--run", "../x", "--dry-run"], database=FakeDatabase())
    (data / "out" / "e2e-1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="이미 있는"):
        start(data, World(monkeypatch, []), "--dry-run")


def test_summary_hash_is_of_the_question_bytes_that_were_run(data, monkeypatch):
    path = (data / "questions.csv").resolve()
    used = e2e.digest(path)
    real, done = Path.read_bytes, []

    def read(self):
        raw = real(self)
        if self == path and not done:
            done.append(1)
            self.write_bytes(b"qid\nbroken\n")
        return raw

    monkeypatch.setattr(Path, "read_bytes", read)
    assert start(data, World(monkeypatch, []), "--dry-run") == 0
    monkeypatch.undo()
    assert summary_of(data)["inputs"]["questions"] == used != e2e.digest(path)


def test_key_shaped_text_in_a_model_answer_is_masked_before_it_is_written(data, monkeypatch):
    """모델이 키처럼 생긴 글자를 답에 넣어도 결과 파일에는 가려서 쓴다."""
    leaked = gen(pick("movie:101", reason=f"잔잔해요. {KEY} 이런 글자가 섞였어요."), pick("movie:102"))
    world = World(monkeypatch, [model_output(), leaked])
    start(data, world, "--approve", "calls5", "--only", "q1")
    text = (data / "out" / "e2e-1" / "results.jsonl").read_text(encoding="utf-8")
    assert KEY not in text and "[MASKED]" in text


@pytest.mark.parametrize("error", [OSError("연결이 끊겼다"), e2e.psycopg.OperationalError("접속 실패")])
def test_driver_and_connection_errors_in_search_are_database_failures(data, monkeypatch, error):
    """검색 호출에서 난 DB 드라이버·연결 오류는 평가 환경의 문제로 센다."""
    world = World(monkeypatch, [model_output(), picks(), model_output(), OUT_OF_SCOPE])
    real = world.search

    async def broken(settings, vector, spec, deadline):
        if len(world.searches) == 1 and spec["relevance_limit"] != 1:
            world.searches.append(spec)
            raise error
        return await real(settings, vector, spec, deadline)

    monkeypatch.setattr("app.search_v2.search_v2", broken)
    assert start(data, world, "--approve", "calls20") == 1
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[1]["status"], rows[1]["error"], rows[1]["dbFailure"]) == (500, type(error).__name__, True)
    assert summary["finished"] is False and summary["outcomes"]["dbFailure"] == 1


def test_a_bug_in_search_code_is_a_service_500_not_a_database_failure(data, monkeypatch):
    """검색 코드의 버그는 다른 서비스 코드의 버그와 똑같이 평가에 쓰는 500이다. 실행을 무효로 만들지 않는다(F-R006)."""
    world = World(monkeypatch, [model_output(), picks(), model_output(), OUT_OF_SCOPE])
    real = world.search

    async def buggy(settings, vector, spec, deadline):
        if len(world.searches) == 1 and spec["relevance_limit"] != 1:
            world.searches.append(spec)
            raise RuntimeError("후보 검색 코드의 버그")
        return await real(settings, vector, spec, deadline)

    monkeypatch.setattr("app.search_v2.search_v2", buggy)
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[1]["outcome"], rows[1]["status"], rows[1]["dbFailure"]) == ("service_error", 500, False)
    assert summary["finished"] is True and summary["outcomes"] == {
        "OK": 2,
        "service_error": 1,
        "tool_error": 0,
        "internalError": 1,
        "dbFailure": 0,
    }


HEAD_Q = "qid,question,question_type,structured_query,relevant_content_keys\n"
HEAD_O = "qid,question,intent_label,expected_answer\n"


@pytest.mark.parametrize("empty", [("questions.csv", HEAD_Q), ("other_questions.csv", HEAD_O)])
@pytest.mark.parametrize("mode", [("--dry-run",), ("--approve", "calls20")])
def test_question_file_with_only_a_header_is_refused(data, monkeypatch, empty, mode):
    """문항이 0개인 파일로 "전체 완료"가 남지 않게 한다(F-R007)."""
    (data / empty[0]).write_text(empty[1], encoding="utf-8")
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    database = FakeDatabase()
    with pytest.raises(SystemExit, match="문항이 없다"):
        start(data, world, *mode, database=database)
    assert database.statements == [] and world.probes == [] and not (data / "out" / "e2e-1").exists()


def test_database_address_never_reaches_the_screen_when_it_is_wrong(data, monkeypatch, capsys):
    """DB 주소가 틀려 드라이버가 오류를 내도 접속 정보는 화면에 찍히지 않는다(F-R009)."""
    monkeypatch.setenv(e2e.DSN_ENV, "postgresql://eval-user:SECRET-PASSWORD@db.invalid:not-a-port/content_db")
    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit) as stopped:
        e2e.main(command(data, "--approve", "calls20"), transport=world.transport)  # 실제 Reader를 쓴다
    printed = str(stopped.value) + "".join(capsys.readouterr())
    assert "DB 조회에 실패" in printed and "OTT" in printed
    for hidden in ("SECRET-PASSWORD", "eval-user", "db.invalid", "not-a-port"):
        assert hidden not in printed
    assert stopped.value.__cause__ is None and stopped.value.__suppress_context__ is True
    assert not (data / "out" / "e2e-1").exists()


@pytest.mark.parametrize("failing", ["ott_providers", "preference_options", "is_searchable"])
def test_every_startup_read_reports_stage_and_kind_only(data, monkeypatch, failing):
    class Broken(FakeDatabase):
        def rows(self, statement):
            if failing in statement:
                raise RuntimeError("postgresql://user:SECRET-PASSWORD@host/db 에 접속하지 못했다")
            return super().rows(statement)

    world = World(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit, match="RuntimeError") as stopped:
        start(data, world, "--approve", "calls20", database=Broken())
    assert "SECRET-PASSWORD" not in str(stopped.value) and stopped.value.__suppress_context__ is True
    assert not (data / "out" / "e2e-1").exists()


def test_refused_key_stops_the_run_at_the_first_request_and_it_is_not_finished(data, monkeypatch):
    """키가 틀리면 첫 요청에서 멈춘다. 모든 문항이 502인 실행이 완료로 남거나 문항 수만큼 요청을 쓰지 않는다."""
    world = World(monkeypatch, [httpx.Response(400, json=KEY_INVALID)] * 10)
    assert start(data, world, "--approve", "calls20") == 1
    summary = summary_of(data)
    assert len(world.generate) == 1 and summary["sent"] == {"generate": 1, "embed": 0}
    assert summary["finished"] is False and summary["done"] == 0 and "HTTP 400" in summary["stopped"]
    assert (data / "out" / "e2e-1" / "results.jsonl").read_text(encoding="utf-8") == ""


def test_generation_rejected_for_one_question_is_recorded_as_the_service_fallback(data, monkeypatch):
    """추천 이유 생성만 400이면 서비스는 검색 순위대로 고른 대체 추천을 준다. 그 결과를 기록하고 계속한다(F-R010)."""
    replies = [model_output(), httpx.Response(400, json=BAD_REQUEST), model_output(), picks(), OUT_OF_SCOPE]
    world = World(monkeypatch, replies)
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["outcome"] == "OK" and rows[0]["response"]["aiGenerated"] is False and len(rows[0]["picks"]) == 3
    assert rows[1]["response"]["aiGenerated"] is True and [row["qid"] for row in rows] == ["q1", "q2", "q9"]
    assert summary["finished"] is True and summary["stopped"] == "" and summary["sent"] == {"generate": 5, "embed": 2}


def test_interpretation_rejected_for_one_question_is_a_service_error_and_the_run_goes_on(data, monkeypatch):
    replies = [httpx.Response(400, json=BAD_REQUEST), model_output(), picks(), OUT_OF_SCOPE]
    world = World(monkeypatch, replies)
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[0]["outcome"], rows[0]["status"], rows[0]["code"]) == ("service_error", 502, "AI_UPSTREAM_ERROR")
    assert rows[1]["outcome"] == "OK" and summary["finished"] is True and summary["done"] == 3


def test_first_questions_all_rejected_at_interpretation_do_not_stop_the_run(data, monkeypatch):
    """알아보지 못한 모양의 거절은 문항마다 서비스의 오류로 남는다. 도구가 짐작해서 멈추지 않는다(F-R012)."""
    write_questions(data, [question(f"q{n}") for n in range(1, 6)])
    world = World(monkeypatch, [httpx.Response(400, text="알 수 없는 모양의 거절")] * 10)
    assert start(data, world, "--approve", "calls30") == 0
    summary = summary_of(data)
    assert len(world.generate) == 6 and summary["done"] == 6 and summary["stopped"] == ""
    assert [row["status"] for row in rows_of(data)] == [502] * 6
    assert summary["finished"] is True and summary["outcomes"]["OK"] == 0 and summary["outcomes"]["service_error"] == 6


def test_interpretation_refused_by_the_service_for_the_first_questions_does_not_stop_the_run(data, monkeypatch):
    """모델의 답은 정상인데 서비스의 해석 검증이 거절한 502가 처음 세 문항에서 이어져도 뒤 문항을 돌린다(F-R012)."""
    write_questions(data, [question(f"q{n}") for n in range(1, 5)])
    long = model_output(semantic_query="가" * 2001)
    world = World(monkeypatch, [long, long, long, model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls30") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [row["status"] for row in rows[:3]] == [502] * 3
    assert rows[3]["outcome"] == "OK" and len(rows[3]["picks"]) == 3
    assert summary["done"] == 5 and summary["stopped"] == "" and summary["finished"] is True


def test_run_whose_every_question_is_a_service_exception_is_finished(data, monkeypatch):
    """고친 코드가 모든 문항에서 예외를 내도 완료다. 전부 추천 0편이라는 결과가 비교에 쓰인다(F-R013, L-069)."""
    world = World(monkeypatch, [])

    async def buggy(app, settings, request, deadline):
        raise RuntimeError("후보 코드의 버그")

    monkeypatch.setattr(e2e.pipeline, "run", buggy)
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [(row["status"], row["code"], row["picks"]) for row in rows] == [(500, "INTERNAL_ERROR", [])] * 3
    assert summary["finished"] is True and summary["stopped"] == "" and summary["sent"] == {"generate": 0, "embed": 0}
    assert summary["outcomes"] == {"OK": 0, "service_error": 3, "tool_error": 0, "internalError": 3, "dbFailure": 0}


def test_a_one_question_run_that_fails_at_interpretation_is_recorded_and_finished(data, monkeypatch):
    """전체 실행 전에 한 문항으로 확인할 때, 실패는 멈춤이 아니라 그 문항의 결과 종류로 드러난다."""
    world = World(monkeypatch, [httpx.Response(400, json=BAD_REQUEST)] * 3)
    assert start(data, world, "--approve", "calls5", "--only", "q1") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert (rows[0]["outcome"], rows[0]["status"]) == ("service_error", 502) and summary["done"] == 1
    assert summary["stopped"] == "" and summary["finished"] is True and summary["outcomes"]["OK"] == 0


def test_generation_rejected_for_every_question_is_recorded_as_the_service_fallback(data, monkeypatch):
    """해석은 되고 생성만 거절되면 문항마다 대체 추천을 기록하며 끝까지 간다."""
    write_questions(data, [question(f"q{n}") for n in range(1, 5)])
    bad = httpx.Response(400, json=BAD_REQUEST)
    world = World(monkeypatch, [model_output(), bad] * 4 + [OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls30") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [row["response"]["aiGenerated"] for row in rows[:4]] == [False] * 4 and summary["done"] == 5
    assert summary["finished"] is True and summary["stopped"] == ""


def test_key_shaped_words_in_a_request_error_do_not_stop_the_run(data, monkeypatch):
    """키와 무관한 400 메시지에 "api key"라는 글자가 있어도 그 문항의 대체 추천을 남기고 계속한다(F-R010 4차)."""
    odd = httpx.Response(400, json={"error": {"message": "Invalid value at contents.parts.text: mentions api key"}})
    world = World(monkeypatch, [model_output(), odd, model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["response"]["aiGenerated"] is False and summary["finished"] is True


def test_each_row_keeps_the_candidates_the_model_saw_in_search_order(data, monkeypatch):
    """추천 검색이 돌려준 관련도·유명작 후보를 순서대로 남긴다(#93). 검색하지 않은 문항은 None이다."""
    world = World(monkeypatch, THREE)
    assert start(data, world, "--approve", "calls20") == 0
    rows = rows_of(data)
    assert rows[0]["candidates"] == {"relevance": ["movie:101", "movie:102"], "famous": ["movie:121"]}
    assert rows[1]["candidates"] == rows[0]["candidates"] and rows[2]["candidates"] is None  # q9는 범위 밖 안내


def test_readiness_probe_searches_do_not_overwrite_the_candidates():
    """준비 점검의 검색(관련도 1편)은 후보 기록에 남기지 않는다. 추천 검색의 결과만 남는다."""

    async def search(settings, vector, spec, deadline):
        count = spec["relevance_limit"] if spec["relevance_limit"] == 1 else 2
        return {"relevance": [{"content_key": f"movie:{100 + n}"} for n in range(1, count + 1)], "famous": []}

    watch = e2e.SearchWatch()
    watch.originals["search_v2"] = search
    body = {"relevance_limit": e2e.search_module.RELEVANCE_LIMIT, "famous_limit": 5}
    for spec in (body, {"relevance_limit": 1, "famous_limit": 0}):
        asyncio.run(watch(None, [], spec, None))
    assert watch.seen == {"relevance": ["movie:101", "movie:102"], "famous": []}


@pytest.mark.parametrize("result", [None, [], {"relevance": "x"}, {"relevance": [1, {"content_key": "movie:1"}]}])
def test_candidate_keys_of_a_strange_result_do_not_raise(result):
    """모양이 다른 결과에서도 예외 없이 None·빈 값으로 남긴다. 실패 판정은 서비스의 결과 검사가 한다."""
    keys = e2e.candidate_keys(result, "relevance")
    assert keys in (None, [None, "movie:1"])


def test_a_question_whose_request_cannot_be_built_is_a_tool_error_and_the_rest_run(monkeypatch):
    """요청을 만들지 못한 문항은 아무것도 보내지 않고 도구 오류로 남는다. 앞뒤 문항은 그대로 돈다."""
    bad = httpx.Response(400, json=BAD_REQUEST)
    world = World(monkeypatch, [bad, bad, bad])
    config = e2e.fixed_settings(KEY, DSN)
    guard = e2e.Guard(50, lambda: world.transport)
    app = e2e.prepare(config, e2e.labels_from(FakeDatabase()), guard)
    items = [{"qid": f"q{n}", "set": "rec", "label": "", "question": "잔잔한 영화", "otts": []} for n in range(1, 5)]
    items[1]["otts"] = ["not-a-uuid"]  # 이 문항은 요청 조립에서 끝나 아무것도 보내지 않는다
    rows = []
    with e2e.SearchWatch() as watch:
        stopped = asyncio.run(e2e.run_all(items, "r1", app, config, guard, watch, lambda ids: {}, rows.append))
    assert [row["outcome"] for row in rows] == ["service_error", "tool_error", "service_error", "service_error"]
    assert stopped == "" and guard.total() == 3


EMPTY_200 = httpx.Response(200, json={"error": {"code": 500, "message": "internal"}})  # 200인데 후보가 없는 본문


def test_http_200_with_an_unreadable_body_is_a_service_error_for_each_question(data, monkeypatch):
    """HTTP 200이어도 서비스가 읽지 못하는 본문이면 그 문항은 서비스의 오류다. 문항마다 기록하고 끝까지 간다."""
    write_questions(data, [question(f"q{n}") for n in range(1, 6)])
    world = World(monkeypatch, [EMPTY_200] * 10)
    assert start(data, world, "--approve", "calls30") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert len(world.generate) == 6
    assert [(row["outcome"], row["status"]) for row in rows] == [("service_error", 502)] * 6
    assert summary["finished"] is True and summary["outcomes"]["OK"] == 0 and "modelAnswers" not in summary


def test_ok_and_failed_questions_are_counted_by_kind_in_a_finished_run(data, monkeypatch):
    """일부 문항이 해석에서 실패해도 그것은 서비스의 결과다. 요약에 결과 종류별로 세어진다."""
    write_questions(data, [question(f"q{n}") for n in range(1, 4)])
    world = World(monkeypatch, [model_output(), picks(), EMPTY_200, EMPTY_200, EMPTY_200])
    assert start(data, world, "--approve", "calls30") == 0
    summary = summary_of(data)
    assert summary["finished"] is True and summary["outcomes"] == {
        "OK": 1,
        "service_error": 3,
        "tool_error": 0,
        "internalError": 0,
        "dbFailure": 0,
    }


def test_embedding_answers_the_service_cannot_read_are_recorded_for_each_question(data, monkeypatch):
    """해석은 되고 임베딩 응답을 읽지 못해 502로 끝나는 문항도 서비스의 결과다. 이어져도 멈추지 않고 기록한다."""
    write_questions(data, [question(f"q{n}") for n in range(1, 5)])
    world = World(monkeypatch, [model_output()] * 4 + [OUT_OF_SCOPE])
    world.embed_reply = {"embedding": {"values": "숫자 목록이 아니다"}}
    assert start(data, world, "--approve", "calls30") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [(row["status"], row["sends"]["embed"]) for row in rows[:4]] == [(502, 1)] * 4
    assert summary["done"] == 5 and summary["stopped"] == "" and summary["finished"] is True


# ---------------------------------------------------------------- 준비 점검 루프와 유사 작품 검색
# (--readiness, --reference-title)

TITLE_Q = model_output(reference_titles=["인셉션"])
SENT = {"sent": True, "ready": True, "sendable": True, "blockedByProbe": False}


class Probe:
    """서비스의 준비 점검(app.readiness)이 부르는 가짜 검색 함수.

    `answer(호출 번호)`가 응답을 정한다(True: 제목 입력 지원, False: 미지원, 예외: 그 예외). 점검 주기를 아주 짧게 줄여
    두고, 시험은 시간이 아니라 "점검이 몇 번 돌았는가·실패했는가"를 기다려 순서를 맞춘다.
    """

    def __init__(self, monkeypatch, answer=lambda number: True):
        self.answer, self.calls, self.failures = answer, 0, 0
        monkeypatch.setattr("app.readiness.search_v2", self.search)
        for name in ("FIRST_PROBE_SPREAD_SECONDS", "SUCCESS_INTERVAL_SECONDS", "FAILURE_INITIAL_INTERVAL_SECONDS"):
            monkeypatch.setattr(f"app.readiness.{name}", 0.001 if name != "FIRST_PROBE_SPREAD_SECONDS" else 0)

    async def search(self, settings, vector, spec, deadline):
        answer = self.answer(self.calls)
        self.calls += 1
        if isinstance(answer, Exception):
            self.failures += 1
            raise answer
        result = make_result(spec, 0, 0, 0.0)
        names = result["metadata"]["capabilities"]["filters"]
        result["metadata"]["capabilities"]["filters"] = sorted({*names, *(e2e.TITLE_CAPABILITIES if answer else ())})
        return result


async def until(condition, seconds=5.0):
    """조건이 참이 될 때까지 이벤트 루프를 양보한다. 순서를 맞추는 용도이고 시간은 안전 상한일 뿐이다."""
    limit = asyncio.get_running_loop().time() + seconds
    while not condition():
        assert asyncio.get_running_loop().time() < limit, "기다리던 일이 일어나지 않았다"
        await asyncio.sleep(0.001)


def titled(monkeypatch, replies, hold=None):
    """기준 작품을 받은 검색에는 찾은 작품을 함께 돌려주는 가짜 환경. hold는 문항의 검색이 돌아오기 전에 기다릴 일."""
    world = World(monkeypatch, replies)
    plain = world.search

    async def search(settings, vector, spec, deadline):
        result = await plain(settings, vector, spec, deadline)
        if hold and spec["relevance_limit"] != 1:
            await hold(world)
        if "reference_titles" in spec:
            return with_titles(spec, result, [FOUND] * len(spec["reference_titles"]))
        return result

    monkeypatch.setattr("app.search_v2.search_v2", search)
    return world


def fails_after_first_search(world_holder):
    """첫 문항의 검색이 시작된 뒤부터 점검이 실패한다(그 전의 시작 전 확인과 루프의 점검은 성공)."""
    return lambda number: RuntimeError("끊김") if world_holder and world_holder[0].searches else True


def test_options_are_off_by_default_and_recorded_when_given(data, monkeypatch):
    assert e2e.fixed_settings(KEY, DSN).reference_title_search_enabled is False
    assert e2e.fixed_settings(KEY, DSN, True).reference_title_search_enabled is True
    recorded = {}
    for name, options in (("plain", ()), ("loop", ("--readiness",)), ("on", ("--reference-title",))):
        arguments = ["--data", str(data), "--run", name, "--dry-run", *options]
        assert e2e.main(arguments, database=FakeDatabase()) == 0
        recorded[name] = json.loads((data / "out" / name / "summary.json").read_text(encoding="utf-8"))["fixed"]
    plain = recorded["plain"]["settings"]
    assert plain == e2e.SWITCHES | {name: e2e.Settings.model_fields[name].default for name in e2e.DEFAULTS}
    assert list(plain) == [*e2e.SWITCHES, *e2e.DEFAULTS]  # 옵션이 없으면 설정 기록의 항목과 순서까지 전과 같다
    assert recorded["loop"]["settings"] == plain and recorded["on"]["settings"] == plain | {
        "reference_title_search_enabled": True
    }
    assert [recorded[name]["readinessLoop"] for name in ("plain", "loop", "on")] == [False, True, True]


def test_without_options_a_reference_title_request_never_reaches_search(data, monkeypatch):
    """옵션이 없으면 전과 같다: 준비 점검을 돌리지 않고, 기준 작품 요청은 검색 전에 끝나며, 새 기록 칸이 없다."""
    probe = Probe(monkeypatch)
    world = titled(monkeypatch, [TITLE_Q, model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls20") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["outcome"] == "service_error" and rows[0]["picks"] == [] and len(world.searches) == 1
    assert probe.calls == 0 and all("titleSearch" not in row and "probeValid" not in row for row in rows)
    assert "titleSearchNotReady" not in summary["outcomes"] and summary["finished"] is True
    assert "readinessProbes" not in summary and "titleSearch" not in summary


def test_readiness_option_runs_the_loop_without_turning_title_search_on(data, monkeypatch):
    """끈 실행에도 서버처럼 점검 루프를 띄울 수 있다. 켠 실행과 견줄 때 DB 점검의 부하 조건을 맞추기 위해서다."""
    probe = Probe(monkeypatch)
    world = titled(monkeypatch, [TITLE_Q, model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls20", "--readiness") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["outcome"] == "service_error" and len(world.searches) == 1  # 스위치는 꺼져 있다
    assert all(row["probeValid"] == {"before": True, "after": True} and "titleSearch" not in row for row in rows)
    assert summary["fixed"]["readinessLoop"] is True and summary["fixed"]["settings"] == e2e.SWITCHES | {
        name: e2e.Settings.model_fields[name].default for name in e2e.DEFAULTS
    }
    assert summary["readinessProbes"]["ok"] == probe.calls >= 1 and summary["readinessProbes"]["fatal"] == 0
    assert "titleSearchNotReady" not in summary["outcomes"] and summary["finished"] is True


def test_reference_title_run_sends_the_title_to_search_like_the_server(data, monkeypatch):
    probe = Probe(monkeypatch)
    world = titled(monkeypatch, [TITLE_Q, picks(), model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls20", "--reference-title") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert world.searches[0]["reference_titles"] == ["인셉션"] and "reference_titles" not in world.searches[1]
    assert [row["outcome"] for row in rows] == ["OK"] * 3 and rows[0]["picks"] == [
        "movie:101",
        "movie:102",
        "movie:121",
    ]
    assert [row["titleSearch"] for row in rows] == [SENT, None, None]  # 제목 조건이 있던 문항에만 남는다
    assert summary["fixed"]["settings"]["reference_title_search_enabled"] is True
    assert summary["titleSearch"] == {"asked": 1, "sent": 1, "unsendable": 0}
    assert summary["outcomes"]["titleSearchNotReady"] == 0 and summary["finished"] is True
    assert summary["readinessProbes"]["ok"] >= 1 and probe.calls >= 2  # 시작 전 확인 1회 + 루프


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (False, "지원하지 않아"),
        (SearchError(503, "COMMON_SERVICE_UNAVAILABLE"), "준비 점검이 실패해"),
        (RuntimeError("접속 정보가 든 오류 문구"), "결과: fatal"),
    ],
)
def test_reference_title_option_stops_before_any_request_and_says_why(data, monkeypatch, answer, message):
    """켰는데 두 입력을 넘길 수 없는 환경이면 보내기 전에 멈춘다. 미지원과 점검 실패는 조치가 달라 문구를 가른다."""
    Probe(monkeypatch, lambda number: answer)
    world = titled(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    with pytest.raises(SystemExit, match=message) as stopped:
        start(data, world, "--approve", "calls20", "--reference-title")
    assert "접속 정보" not in str(stopped.value) and not (data / "out" / "e2e-1").exists()
    assert ("지원하지 않아" in str(stopped.value)) is (answer is False)


def test_probe_failing_after_the_title_was_sent_does_not_spoil_the_run(data, monkeypatch):
    """제목을 검색에 넘겨 정상 응답한 문항과 제목 조건이 없는 문항은 그 뒤에 점검이 끊겨도 유효한 결과다(F-086-001)."""
    holder = []
    probe = Probe(monkeypatch, fails_after_first_search(holder))

    async def hold(world):  # 첫 문항의 검색이 돌아오기 전에 점검이 실패해 있게 한다
        await until(lambda: probe.failures >= 1)

    holder.append(titled(monkeypatch, [TITLE_Q, picks(), model_output(), picks(), OUT_OF_SCOPE], hold))
    assert start(data, holder[0], "--approve", "calls20", "--reference-title") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert [row["outcome"] for row in rows] == ["OK"] * 3 and rows[0]["titleSearch"] == SENT
    assert rows[0]["probeValid"] == {"before": True, "after": False} and rows[1]["probeValid"]["before"] is False
    assert summary["outcomes"]["titleSearchNotReady"] == 0 and summary["finished"] is True
    assert summary["readinessProbes"]["fatal"] >= 1  # 점검 실패는 기록에 남아 시간 초과를 읽을 때 본다


def test_title_not_sent_because_the_probe_was_invalid_makes_the_run_unfinished(data, monkeypatch):
    """보낼 수 있는 제목인데 판정 순간에 점검이 유효하지 않으면 서비스는 넘기지 않는다. 스위치를 켠 결과가 아니다."""
    holder = []
    probe = Probe(monkeypatch, fails_after_first_search(holder))

    async def hold(world):
        await until(lambda: probe.failures >= 1)

    holder.append(titled(monkeypatch, [model_output(), picks(), TITLE_Q, OUT_OF_SCOPE], hold))  # 둘째 문항이 기준 작품
    assert start(data, holder[0], "--approve", "calls20", "--reference-title") == 1
    rows, summary = rows_of(data), summary_of(data)
    assert rows[1]["titleSearch"] == {"sent": False, "ready": False, "sendable": True, "blockedByProbe": True}
    assert rows[1]["outcome"] == "service_error" and len(holder[0].searches) == 1  # 둘째 문항은 검색에 가지 못했다
    assert summary["titleSearch"] == {"asked": 1, "sent": 0, "unsendable": 0}
    assert summary["outcomes"]["titleSearchNotReady"] == 1 and summary["finished"] is False and summary["stopped"] == ""


def test_titles_the_service_cannot_send_are_a_service_result_not_an_environment_failure(data, monkeypatch):
    """기준 제목이 4개 이상이면 서비스 규칙으로 넘기지 않는다. 점검은 유효했으므로 실행은 유효하다."""
    Probe(monkeypatch)
    many = model_output(reference_titles=["가", "나", "다", "라"])
    world = titled(monkeypatch, [many, model_output(), picks(), OUT_OF_SCOPE])
    assert start(data, world, "--approve", "calls20", "--reference-title") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[0]["titleSearch"] == {"sent": False, "ready": True, "sendable": False, "blockedByProbe": False}
    assert summary["titleSearch"] == {"asked": 1, "sent": 0, "unsendable": 1}
    assert summary["outcomes"]["titleSearchNotReady"] == 0 and summary["finished"] is True


EPISODE_Q = model_output(reference_titles=["인셉션"], scope_note="episode")
TV_TIME_Q = model_output(reference_titles=["인셉션"], filters={"media": "tv", "runtime_max": 60})


@pytest.mark.parametrize("probe_fails", [False, True])
def test_title_request_that_ends_on_an_earlier_condition_never_spoils_the_run(data, monkeypatch, probe_fails):
    """특정 회차는 기준 작품보다 먼저 걸린다(공통 스키마 5.1절). 그런 요청은 준비 점검과 상관없이 검색 전에 끝나므로,
    점검이 유효했든 아니든 같은 결과이고 실행을 무효로 만들지 않는다(F-086-001 반영분 재검토)."""
    holder = []
    probe = Probe(monkeypatch, fails_after_first_search(holder) if probe_fails else lambda number: True)

    async def hold(world):
        if probe_fails:
            await until(lambda: probe.failures >= 1)

    holder.append(titled(monkeypatch, [model_output(), picks(), EPISODE_Q, OUT_OF_SCOPE], hold))  # 둘째 문항
    assert start(data, holder[0], "--approve", "calls20", "--reference-title") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[1]["titleSearch"] == {
        "sent": False,
        "ready": not probe_fails,
        "sendable": True,
        "blockedByProbe": False,
    }
    assert rows[1]["outcome"] == "service_error" and len(holder[0].searches) == 1  # 어느 쪽이든 검색에 가지 않는다
    assert summary["titleSearch"] == {"asked": 1, "sent": 0, "unsendable": 0}
    assert summary["outcomes"]["titleSearchNotReady"] == 0 and summary["finished"] is True


def test_probe_that_changes_which_condition_ends_the_request_is_counted(data, monkeypatch):
    """기준 작품 + TV 시간 조건: 점검이 유효하면 TV 시간 조건으로, 아니면 기준 작품으로 끝난다. 결과가 달라진 것이다."""
    holder = []
    probe = Probe(monkeypatch, fails_after_first_search(holder))

    async def hold(world):
        await until(lambda: probe.failures >= 1)

    holder.append(titled(monkeypatch, [model_output(), picks(), TV_TIME_Q, OUT_OF_SCOPE], hold))
    assert start(data, holder[0], "--approve", "calls20", "--reference-title") == 1
    rows, summary = rows_of(data), summary_of(data)
    assert rows[1]["titleSearch"]["blockedByProbe"] is True and rows[1]["titleSearch"]["sent"] is False
    assert summary["outcomes"]["titleSearchNotReady"] == 1 and summary["finished"] is False


def test_loop_keeps_title_search_valid_past_the_lifetime_of_one_probe(data, monkeypatch):
    """점검 결과는 마지막 성공에서 일정 시간이 지나면 무효다. 한 번만 점검하면 긴 실행의 뒤쪽 문항이 달라진다."""
    monkeypatch.setattr("app.readiness.MAX_AGE_SECONDS", 0.05)
    probe = Probe(monkeypatch)

    async def hold(world):  # 첫 문항이 점검 한 번의 유효 시간보다 오래 걸린다
        seen = probe.calls
        await asyncio.sleep(0.12)
        await until(lambda: probe.calls > seen)

    world = titled(monkeypatch, [model_output(), picks(), TITLE_Q, picks(), OUT_OF_SCOPE], hold)
    assert start(data, world, "--approve", "calls20", "--reference-title") == 0
    rows, summary = rows_of(data), summary_of(data)
    assert rows[1]["titleSearch"] == SENT and world.searches[1]["reference_titles"] == ["인셉션"]
    assert summary["readinessProbes"]["ok"] > 2 and summary["finished"] is True


@pytest.mark.parametrize(("option", "what"), [("--reference-title", "기준 작품"), ("--readiness", "검색 준비")])
def test_run_does_not_start_when_the_loop_never_confirms(data, monkeypatch, option, what):
    monkeypatch.setattr(e2e, "READY_WAIT_SECONDS", 0.2)
    Probe(monkeypatch, lambda number: True if number == 0 and option == "--reference-title" else RuntimeError("끊김"))
    world = titled(monkeypatch, [])
    world.transport = httpx.MockTransport(never)
    assert start(data, world, "--approve", "calls20", option) == 1
    summary = summary_of(data)
    assert "준비 점검 루프" in summary["stopped"] and what in summary["stopped"]
    assert summary["done"] == 0 and summary["finished"] is False and summary["sent"] == {"generate": 0, "embed": 0}


def test_plot_search_option_turns_on_the_plot_switch_with_the_two_interpretation_switches():
    """줄거리 찾기(이슈 #110)는 두 해석 스위치가 켜진 환경에서만 켤 수 있다. 옵션이 셋을 함께 켠다."""
    off = e2e.fixed_settings("", "")
    on = e2e.fixed_settings("", "", plot_search=True)
    names = ("plot_search_enabled", "exclusion_filters_enabled", "followup_marks_enabled")
    assert [getattr(off, name) for name in names] == [False, False, False]
    assert [getattr(on, name) for name in names] == [True, True, True]
    assert on.reference_title_search_enabled is False and on.search_enabled is True


def test_server_options_pick_the_search_function_mapping_and_notices():
    """지금 서버와 같게 돌릴 때 주는 옵션. 주지 않으면 지난 기준선과 같은 값(v2·매핑 v1·안내 꺼짐)이다."""
    base = e2e.fixed_settings("", "")
    assert (base.search_function, base.condition_notice_enabled, base.condition_limit_notice_enabled) == (
        "v2",
        False,
        False,
    )
    assert base.mapping_file.endswith("genre-map-v1.json")
    server = e2e.fixed_settings("", "", True, True, search_function="v3", mapping="v2", notices=True)
    assert server.search_function == "v3" and server.search_policy_v3 == "rag-rerank-v3"
    assert server.condition_notice_enabled and server.condition_limit_notice_enabled
    assert server.mapping_file.endswith("genre-map-v2.json") and Path(server.mapping_file).is_file()
    assert server.reference_title_search_enabled and server.plot_search_enabled
    with pytest.raises(ValueError):
        e2e.fixed_settings("", "", search_function="v4")
    with pytest.raises(ValueError):
        e2e.fixed_settings("", "", mapping="v3")


def test_summary_names_the_contract_of_the_chosen_search_function():
    """요약의 검색 계약과 정책은 실제로 고른 검색 함수의 값이다."""
    v2 = e2e.fixed_settings("", "")
    v3 = e2e.fixed_settings("", "", search_function="v3", mapping="v2")
    rules = {"mappingVersion": "m"}
    assert e2e.describe(v2, rules)["search"] == {"contract": "rag-search-v2", "policy": "rag-rerank-v2", "mapping": "m"}
    assert e2e.describe(v3, rules)["search"] == {"contract": "rag-search-v3", "policy": "rag-rerank-v3", "mapping": "m"}
    assert e2e.describe(v3, rules)["settings"]["search_function"] == "v3"


def test_search_watch_also_records_the_candidates_of_v3_searches(monkeypatch):
    """v3 검색도 감싸 후보를 남긴다. 감시가 끝나면 원래 함수로 돌려 둔다."""

    async def search(settings, vector, spec, deadline):
        return {"relevance": [{"content_key": "movie:7"}], "famous": [{"content_key": "tv:8"}]}

    monkeypatch.setattr(e2e.search_module, "search_v3", search)
    watch = e2e.SearchWatch()
    body = {"relevance_limit": e2e.search_module.RELEVANCE_LIMIT, "famous_limit": 5}
    with watch:
        assert e2e.search_module.search_v3 is not search
        asyncio.run(e2e.search_module.search_v3(None, [], body, None))
    assert watch.seen == {"relevance": ["movie:7"], "famous": ["tv:8"]}
    assert e2e.search_module.search_v3 is search
