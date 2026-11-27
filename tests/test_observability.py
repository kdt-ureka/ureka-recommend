"""Langfuse 추적 시험(이슈 #61). 실제 Langfuse로는 보내지 않는다: 메모리 내보내기나 닫힌 주소를 쓴다."""

import asyncio
import builtins
import contextlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import observability
from app.config import Settings, get_settings
from app.embedding import embed
from app.errors import SearchError
from app.genai import generate_json
from app.interpret import PROMPT_VERSION, SYSTEM
from app.main import app
from tests.test_interpret import Fakes, gemini_reply, model_output, post, real_settings
from tests.test_rag_api import body

SENTENCE = "비밀스러운 합성 문장 QX7 추천해 줘"
SYSTEM_TEXT = "합성 시스템 지시문 ZK3"
OUTPUT_TEXT = "합성 출력 문장 WV9"
KEYS = {"langfuse_enabled": True, "langfuse_public_key": "pk-synthetic", "langfuse_secret_key": "sk-synthetic"}
CLOSED = "http://127.0.0.1:9"  # 아무도 듣지 않는 주소(연결 거부)
COUNTER = itertools.count(1)


def settings(**changes):
    return Settings(_env_file=None, gemini_api_key="synthetic", max_attempts=2, retry_base_delay=0, **changes)


def bare_app():
    application = type("App", (), {})()
    application.state = type("State", (), {})()
    return application


@pytest.fixture
def traced():
    """추적을 켠 앱 객체와, 보낸 기록을 모으는 메모리 내보내기."""
    started = []

    def start(application=None, **changes):
        application = application or bare_app()
        exporter = InMemorySpanExporter()
        application.state.langfuse_exporter = exporter
        # SDK는 공개 키마다 전송 통로를 하나만 만들어 다시 쓴다. 시험마다 다른 키를 써서 서로 섞이지 않게 한다
        keys = {**KEYS, "langfuse_public_key": f"pk-test-{next(COUNTER)}"}
        observability.start(application, settings(**{**keys, "langfuse_base_url": CLOSED, **changes}))
        started.append(application)
        return application, exporter

    yield start
    for application in started:
        asyncio.run(observability.stop(application))
        for name in ("langfuse_exporter", "langfuse", "langfuse_capture_text"):
            if hasattr(application.state, name):
                delattr(application.state, name)


def spans(application, exporter):
    application.state.langfuse.flush()
    return {span.name: span for span in exporter.get_finished_spans()}, exporter.get_finished_spans()


def attributes(span):
    return {key.removeprefix("langfuse.observation."): value for key, value in span.attributes.items()}


def leaked(finished, *texts):
    """내보낸 기록의 어느 값에든 들어 있는 문장. JSON으로 실린 값은 한글이 \\uXXXX로 바뀌므로 그 모양도 찾는다."""
    values = [str(value) for span in finished for value in span.attributes.values()]
    return [text for text in texts if any(text in value or json.dumps(text)[1:-1] in value for value in values)]


def deadline(seconds=5.0):
    return datetime.now(UTC) + timedelta(seconds=seconds)


def call_model(application, transport, config=None, label=("interpret", PROMPT_VERSION)):
    application.state.genai_transport = transport
    return asyncio.run(
        generate_json(
            application, config or settings(), SYSTEM_TEXT, SENTENCE, {"type": "object"}, deadline(), label=label
        )
    )


def ok_reply(request):
    return gemini_reply({"answer": OUTPUT_TEXT})


# --- 꺼져 있을 때 ---


def test_switch_is_off_by_default_and_nothing_is_created():
    application = bare_app()
    observability.start(application, settings())
    assert application.state.langfuse is None
    result, metrics = call_model(application, httpx.MockTransport(ok_reply))  # 추적 없이 그대로 동작한다
    assert result == {"answer": OUTPUT_TEXT} and metrics["attempts"] == 1


def test_importing_the_service_does_not_import_langfuse():
    # 다른 시험이 langfuse를 가져오므로 새 프로세스에서 확인한다
    code = "import sys, app.main, app.genai, app.embedding; sys.exit(1 if 'langfuse' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_server_image_dependencies_do_not_include_langfuse():
    # langfuse는 로컬·평가 전용이다. 실행용 고정 파일(서버 이미지에 설치되는 목록)에 들어가면 안 된다
    runtime = (Path(__file__).parents[1] / "requirements.txt").read_text(encoding="utf-8")
    assert not [line for line in runtime.splitlines() if line.startswith(("langfuse", "opentelemetry-sdk"))]


def test_enabled_without_the_package_stays_off_and_says_why(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "langfuse", None)  # 서버 이미지처럼 패키지가 없는 상태(import가 ImportError)
    application = bare_app()
    with caplog.at_level("WARNING"):
        observability.start(application, settings(**KEYS))
    assert application.state.langfuse is None
    assert "langfuse package is not installed" in caplog.text


def test_other_errors_while_importing_the_sdk_do_not_stop_the_service_from_starting(monkeypatch, caplog):
    # 패키지는 있는데 가져오는 중에 ImportError가 아닌 오류가 나는 경우. 서비스는 추적 없이 시작해야 한다
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "langfuse":
            raise RuntimeError("sdk import is broken")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    monkeypatch.setattr("app.main.get_settings", lambda: settings(**KEYS))
    try:
        with caplog.at_level("WARNING"), TestClient(app) as client:
            assert client.get("/healthz").status_code == 200
            assert app.state.langfuse is None
        assert "Langfuse client could not start" in caplog.text
    finally:
        if hasattr(app.state, "langfuse"):
            delattr(app.state, "langfuse")


def test_enabled_without_keys_stays_off():
    application = bare_app()
    observability.start(application, settings(langfuse_enabled=True))
    assert application.state.langfuse is None


def test_stop_without_start_is_harmless():
    asyncio.run(observability.stop(bare_app()))


# --- 켜져 있을 때 무엇을 보내는가 ---


def test_successful_call_records_numbers_and_versions(traced):
    application, exporter = traced()
    call_model(application, httpx.MockTransport(ok_reply))
    by_name, _ = spans(application, exporter)
    fields = attributes(by_name["interpret"])
    assert fields["type"] == "generation"
    assert fields["model.name"] == settings().generation_model
    assert json.loads(fields["metadata.promptVersion"]) == PROMPT_VERSION
    assert json.loads(fields["metadata.attempts"]) == 1
    assert json.loads(fields["usage_details"]) == {"input": 900, "output": 60}
    assert "level" not in fields
    assert by_name["interpret"].resource.attributes["service.name"] == "ureka-recommend"


def test_user_sentence_prompt_and_model_output_are_never_sent(traced):
    application, exporter = traced()
    with observability.request_span(application, "req-observability-1", "CHAT"):
        call_model(application, httpx.MockTransport(ok_reply))
    _, finished = spans(application, exporter)
    assert len(finished) == 2
    assert not leaked(finished, SENTENCE, SYSTEM_TEXT, OUTPUT_TEXT, "QX7", "ZK3", "WV9", "synthetic")
    assert all("input" not in key.split(".")[-1] or "usage" in key for span in finished for key in span.attributes)
    assert not any(key.endswith(".output") for span in finished for key in span.attributes)


def test_failed_call_records_the_error_code_and_attempts(traced):
    application, exporter = traced()
    application.state.genai_sleep = lambda seconds: asyncio.sleep(0)
    with pytest.raises(SearchError) as error:
        call_model(application, httpx.MockTransport(lambda request: httpx.Response(503)))
    assert (error.value.status, error.value.code) == (503, "AI_UNAVAILABLE") and error.value.metrics["attempts"] == 2
    by_name, _ = spans(application, exporter)
    fields = attributes(by_name["interpret"])
    assert fields["level"] == "ERROR" and fields["status_message"] == "AI_UNAVAILABLE"
    assert json.loads(fields["metadata.attempts"]) == 2 and json.loads(fields["metadata.httpStatus"]) == 503


def test_calls_of_one_request_share_one_trace_named_by_the_request_id(traced):
    application, exporter = traced()
    with observability.request_span(application, "req-observability-2", "CHAT") as record:
        call_model(application, httpx.MockTransport(ok_reply))
        call_model(application, httpx.MockTransport(ok_reply), label=("generate", "gen-v4.1"))
        record.status(200)
    by_name, finished = spans(application, exporter)
    expected = application.state.langfuse.create_trace_id(seed="req-observability-2")
    assert {format(span.context.trace_id, "032x") for span in finished} == {expected}
    root = by_name["recommend"]
    assert by_name["interpret"].parent.span_id == root.context.span_id
    assert by_name["generate"].parent.span_id == root.context.span_id
    fields = attributes(root)
    assert json.loads(fields["metadata.requestId"]) == "req-observability-2"
    assert json.loads(fields["metadata.requestKind"]) == "CHAT" and json.loads(fields["metadata.httpStatus"]) == 200


def test_embedding_call_is_recorded_without_the_query(traced):
    application, exporter = traced()
    vector = [1.0] + [0.0] * 1023
    application.state.embedding_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"embedding": {"values": vector}})
    )
    asyncio.run(embed(application, settings(), SENTENCE, deadline(), "req-observability-3"))
    by_name, finished = spans(application, exporter)
    fields = attributes(by_name["embed"])
    assert fields["type"] == "embedding" and fields["model.name"] == "gemini-embedding-001"
    assert json.loads(fields["metadata.attempts"]) == 1
    assert not leaked(finished, SENTENCE)


def test_failed_embedding_records_how_many_times_it_was_actually_sent(traced):
    application, exporter = traced()
    application.state.embedding_sleep = lambda seconds: asyncio.sleep(0)
    application.state.embedding_transport = httpx.MockTransport(lambda request: httpx.Response(503))
    with pytest.raises(SearchError) as error:
        asyncio.run(embed(application, settings(), SENTENCE, deadline(), "req-observability-6"))
    assert (error.value.status, error.value.code) == (503, "AI_UNAVAILABLE")
    by_name, _ = spans(application, exporter)
    fields = attributes(by_name["embed"])
    assert json.loads(fields["metadata.attempts"]) == 2  # max_attempts=2: 두 번 보냈다
    assert fields["level"] == "ERROR" and fields["status_message"] == "AI_UNAVAILABLE"


def test_embedding_that_was_never_sent_records_zero_attempts(traced):
    application, exporter = traced()
    calls = []
    application.state.embedding_transport = httpx.MockTransport(lambda request: calls.append(request))
    with pytest.raises(SearchError) as error:
        asyncio.run(embed(application, settings(), SENTENCE, deadline(-1.0), "req-observability-7"))
    assert error.value.status == 504 and calls == []
    by_name, _ = spans(application, exporter)
    fields = attributes(by_name["embed"])
    assert json.loads(fields["metadata.attempts"]) == 0 and fields["status_message"] == "AI_TIMEOUT"


def test_deadline_that_passes_between_the_two_time_checks_counts_as_not_sent(traced, monkeypatch):
    # 남은 시간을 두 번 확인한다. 첫 확인은 통과하고 둘째 확인에서 기한이 지난 경우: 보낸 적이 없으므로 0이다
    application, exporter = traced()
    calls, checks = [], []

    def remaining_then_expired(deadline):
        checks.append(deadline)
        if len(checks) >= 2:
            raise SearchError(504, "AI_TIMEOUT")
        return 5.0

    monkeypatch.setattr("app.embedding.remaining", remaining_then_expired)
    application.state.embedding_transport = httpx.MockTransport(lambda request: calls.append(request))
    with pytest.raises(SearchError) as error:
        asyncio.run(embed(application, settings(), SENTENCE, deadline(), "req-observability-8"))
    assert error.value.status == 504 and calls == [] and len(checks) == 2
    by_name, _ = spans(application, exporter)
    assert json.loads(attributes(by_name["embed"])["metadata.attempts"]) == 0


# --- 다른 계측이 만든 내용은 나가지 않는다 ---


GLOBAL_PROVIDER = """
import sys
from opentelemetry import trace
from app import observability
from app.config import Settings

before = trace.get_tracer_provider()
application = type("App", (), {})()
application.state = type("State", (), {})()
observability.start(application, Settings(_env_file=None, langfuse_enabled=True, langfuse_public_key="pk-global",
                                           langfuse_secret_key="sk", langfuse_base_url="http://127.0.0.1:9"))
assert application.state.langfuse is not None
after = trace.get_tracer_provider()
sys.exit(0 if after is before and type(after).__name__ == "ProxyTracerProvider" else 1)
"""


def test_tracing_does_not_register_on_the_process_wide_provider():
    # 공용 통로는 프로세스에서 한 번만 정해지므로 새 프로세스에서 확인한다
    done = subprocess.run([sys.executable, "-c", GLOBAL_PROVIDER], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def test_spans_from_other_instrumentation_are_not_exported(traced):
    application, exporter = traced()
    # 다른 LLM 계측이 같은 통로에 붙었다고 가정한다. SDK 내부의 통로를 꺼내 쓰는 것은 이 시험뿐이다
    provider = application.state.langfuse._resources.tracer_provider
    foreign = provider.get_tracer("some.llm.instrumentation").start_span("chat")
    foreign.set_attribute("gen_ai.input.messages", SENTENCE)
    foreign.set_attribute("gen_ai.output.messages", OUTPUT_TEXT)
    foreign.end()
    call_model(application, httpx.MockTransport(ok_reply))
    _, finished = spans(application, exporter)
    assert [span.name for span in finished] == ["interpret"]
    assert {span.instrumentation_scope.name for span in finished} == {observability.SDK_SCOPE}
    assert not leaked(finished, SENTENCE)


# --- 종료가 프로세스를 붙잡지 않는다 ---

SLOW_EXIT = """
import asyncio, sys, time
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from app import observability
from app.config import Settings

class Slow(SpanExporter):
    def export(self, spans):
        time.sleep(float(sys.argv[1]))
        return SpanExportResult.SUCCESS
    def shutdown(self):
        pass

application = type("App", (), {})()
application.state = type("State", (), {})()
application.state.langfuse_exporter = Slow()
observability.SHUTDOWN_SECONDS = 0.3
observability.start(application, Settings(_env_file=None, langfuse_enabled=True, langfuse_public_key="pk-slow-exit",
                                           langfuse_secret_key="sk", langfuse_base_url="http://127.0.0.1:9"))
assert application.state.langfuse is not None
with observability.model_call(application, "interpret", "model"):
    pass
started = time.monotonic()
asyncio.run(observability.stop(application))
print(f"stop={time.monotonic() - started:.2f}", flush=True)
"""


def test_slow_export_does_not_hold_the_process_after_the_shutdown_limit():
    # 전송 하나가 8초 걸리는 상황. 종료 대기(0.3초)가 지나면 못 보낸 기록을 버리고 프로세스가 끝나야 한다
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", SLOW_EXIT, "8"], capture_output=True, text=True, timeout=30)
    elapsed = time.monotonic() - started
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip().split("=")[1]) < 2.0  # stop()이 제한 시간 근처에서 돌아온다
    assert elapsed < 6.0, f"프로세스가 느린 전송(8초)을 기다렸다: {elapsed:.1f}s"


# --- 추적이 응답에 영향을 주지 않는다 ---


class Broken:
    """모든 호출이 실패하는 가짜 Langfuse 클라이언트."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError("langfuse is broken")

        return fail


def test_broken_client_does_not_change_the_result_or_the_error():
    application = bare_app()
    application.state.langfuse = Broken()
    with observability.request_span(application, "req-observability-4", "CHAT") as record:
        result, metrics = call_model(application, httpx.MockTransport(ok_reply))
        record.status(200)
    assert result == {"answer": OUTPUT_TEXT} and metrics["attempts"] == 1
    with pytest.raises(SearchError) as error:
        call_model(application, httpx.MockTransport(lambda request: httpx.Response(400)))
    assert (error.value.status, error.value.code) == (502, "AI_UPSTREAM_ERROR")
    asyncio.run(observability.stop(application))  # 종료 실패도 삼킨다


class FailingObservation:
    """만들어지기는 하지만 그 뒤의 모든 호출이 실패하는 관측."""

    def update(self, **fields):
        raise RuntimeError("update failed")

    def end(self):
        raise RuntimeError("end failed")


class HalfBroken:
    """관측을 만드는 데는 성공하고, 갱신·종료·묶기에서 실패하는 가짜 클라이언트."""

    def create_trace_id(self, seed=None):
        return "0" * 32

    def start_observation(self, **fields):
        return FailingObservation()

    def start_as_current_observation(self, **fields):
        @contextlib.contextmanager
        def current():
            yield FailingObservation()
            raise RuntimeError("closing the request span failed")

        return current()


def test_observation_that_fails_after_it_started_does_not_change_the_result_or_the_error():
    application = bare_app()
    application.state.langfuse = HalfBroken()
    with observability.request_span(application, "req-observability-5", "CHAT") as record:
        result, metrics = call_model(application, httpx.MockTransport(ok_reply))
        record.status(200)
        record.failed(502, "AI_UPSTREAM_ERROR")
    assert result == {"answer": OUTPUT_TEXT} and metrics["attempts"] == 1
    with pytest.raises(SearchError) as error:
        call_model(application, httpx.MockTransport(lambda request: httpx.Response(400)))
    assert (error.value.status, error.value.code) == (502, "AI_UPSTREAM_ERROR")


def test_unreachable_langfuse_does_not_slow_or_change_the_api_response():
    # 메모리 내보내기 없이 실제 전송 경로를 쓰되 주소는 닫혀 있다. 전송은 뒤에서 실패하고 응답은 그대로여야 한다
    fakes = Fakes([model_output(intent="clarify", semantic_query="", clarify_question="어떤 작품을 찾으세요?")])
    config = real_settings(**{**KEYS, "langfuse_public_key": "pk-test-unreachable"}, langfuse_base_url=CLOSED)
    app.dependency_overrides[get_settings] = lambda: config
    app.state.genai_transport = httpx.MockTransport(fakes.gemini)
    app.state.catalog_transport = httpx.MockTransport(fakes.catalog)
    app.state.catalog_cache = None
    observability.start(app, config)
    try:
        assert app.state.langfuse is not None
        started = time.monotonic()
        response = post(TestClient(app), body(query=SENTENCE))
        elapsed = time.monotonic() - started
        assert response.status_code == 200 and response.json()["responseType"] == "CLARIFY"
        assert response.json()["metadata"]["promptVersions"]["interpret"] == PROMPT_VERSION
        assert elapsed < 2.0  # 전송 제한 시간(5초)을 기다리지 않는다
        stopping = time.monotonic()
        asyncio.run(observability.stop(app))
        assert time.monotonic() - stopping < observability.SHUTDOWN_SECONDS + 1.0
    finally:
        asyncio.run(observability.stop(app))
        app.dependency_overrides.clear()
        for name in ("genai_transport", "catalog_transport", "catalog_cache", "langfuse"):
            if hasattr(app.state, name):
                delattr(app.state, name)
        get_settings.cache_clear()


def test_api_error_is_recorded_on_the_request_span(traced):
    fakes = Fakes([httpx.Response(400)])
    config = real_settings(**KEYS, langfuse_base_url=CLOSED)
    app.dependency_overrides[get_settings] = lambda: config
    app.state.genai_transport = httpx.MockTransport(fakes.gemini)
    app.state.catalog_transport = httpx.MockTransport(fakes.catalog)
    app.state.catalog_cache = None
    try:
        _, exporter = traced(app)
        payload = body(query=SENTENCE)
        response = post(TestClient(app), payload)
        assert response.status_code == 502 and response.json()["error"]["code"] == "AI_UPSTREAM_ERROR"
        by_name, finished = spans(app, exporter)
        root = attributes(by_name["recommend"])
        assert root["level"] == "ERROR" and root["status_message"] == "AI_UPSTREAM_ERROR"
        assert json.loads(root["metadata.requestId"]) == payload["requestId"]
        assert by_name["interpret"].parent.span_id == by_name["recommend"].context.span_id
        assert not leaked(finished, SENTENCE)
    finally:
        app.dependency_overrides.clear()
        for name in ("genai_transport", "catalog_transport", "catalog_cache"):
            if hasattr(app.state, name):
                delattr(app.state, name)
        get_settings.cache_clear()


# --- 문장 스위치(LANGFUSE_CAPTURE_TEXT): 기본 꺼짐, 켜면 질문과 해석 결과만 ---


def test_text_capture_is_off_by_default_and_needs_a_running_client():
    assert settings().langfuse_capture_text is False
    application = bare_app()
    observability.start(application, settings(langfuse_capture_text=True))  # 추적 스위치는 꺼져 있다
    assert application.state.langfuse is None and application.state.langfuse_capture_text is False


def test_without_the_text_switch_question_and_answer_are_dropped(traced):
    application, exporter = traced()
    with observability.request_span(application, "req-text-off", "CHAT") as record:
        record.question(SENTENCE)
        application.state.genai_transport = httpx.MockTransport(ok_reply)
        asyncio.run(
            generate_json(
                application, settings(), SYSTEM_TEXT, SENTENCE, {"type": "object"}, deadline(), trace_output=True
            )
        )
    _, finished = spans(application, exporter)
    assert len(finished) == 2 and not leaked(finished, SENTENCE, OUTPUT_TEXT, SYSTEM_TEXT)


def test_text_switch_sends_the_question_and_the_requested_output_but_never_the_prompt(traced):
    application, exporter = traced(langfuse_capture_text=True)
    application.state.genai_transport = httpx.MockTransport(ok_reply)
    with observability.request_span(application, "req-text-on", "CHAT") as record:
        record.question(SENTENCE)
        for stage, wanted in (("interpret", True), ("generate", False)):
            asyncio.run(
                generate_json(
                    application,
                    settings(),
                    SYSTEM_TEXT,
                    "모델에 보낸 사용자 입력 블록 HB5",
                    {"type": "object"},
                    deadline(),
                    label=(stage, "v-test"),
                    trace_output=wanted,
                )
            )
    by_name, finished = spans(application, exporter)
    assert attributes(by_name["recommend"])["input"] == SENTENCE
    assert json.loads(attributes(by_name["interpret"])["output"]) == {"answer": OUTPUT_TEXT}
    assert "output" not in attributes(by_name["generate"])  # 호출한 쪽이 요청하지 않은 단계의 출력은 보내지 않는다
    assert not leaked(finished, SYSTEM_TEXT, "HB5")  # 프롬프트 본문과 모델에 보낸 입력 블록은 켜도 보내지 않는다


def test_text_switch_on_the_api_records_the_question_and_the_interpretation(traced):
    question = "어떤 작품을 찾으세요?"
    fakes = Fakes([model_output(intent="clarify", semantic_query="", clarify_question=question)])
    config = real_settings(**KEYS, langfuse_base_url=CLOSED, langfuse_capture_text=True)
    app.dependency_overrides[get_settings] = lambda: config
    app.state.genai_transport = httpx.MockTransport(fakes.gemini)
    app.state.catalog_transport = httpx.MockTransport(fakes.catalog)
    app.state.catalog_cache = None
    try:
        _, exporter = traced(app, langfuse_capture_text=True)
        response = post(TestClient(app), body(query=SENTENCE))
        assert response.status_code == 200 and response.json()["responseType"] == "CLARIFY"
        by_name, finished = spans(app, exporter)
        assert attributes(by_name["recommend"])["input"] == SENTENCE
        assert json.loads(attributes(by_name["interpret"])["output"])["clarify_question"] == question
        assert not leaked(finished, SYSTEM[:40])  # 해석 프롬프트 본문은 나가지 않는다
    finally:
        app.dependency_overrides.clear()
        for name in ("genai_transport", "catalog_transport", "catalog_cache"):
            if hasattr(app.state, name):
                delattr(app.state, name)


def test_raw_model_output_is_sent_as_is_including_what_the_model_repeats(traced):
    # 문장 스위치를 켜면 모델 출력 원문이 실린다. 모델이 뽑은 조건과 모델이 되풀이한 입력도 그대로다(README의 범위)
    raw = {"intent": "refine", "filters": {"genres_any": ["드라마"]}, "unexpected": "되풀이한 입력 블록 HB5"}
    application, exporter = traced(langfuse_capture_text=True)
    application.state.genai_transport = httpx.MockTransport(lambda request: gemini_reply(raw))
    asyncio.run(
        generate_json(
            application,
            settings(),
            SYSTEM_TEXT,
            "모델에 보낸 사용자 입력 블록 HB5",
            {"type": "object"},
            deadline(),
            label=("interpret", "v-test"),
            trace_output=True,
        )
    )
    by_name, finished = spans(application, exporter)
    assert json.loads(attributes(by_name["interpret"])["output"]) == raw
    assert not leaked(finished, SYSTEM_TEXT)  # 프롬프트 본문은 모델이 되풀이하지 않는 한 실리지 않는다


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
DATA_URI = f"data:image/png;base64,{PNG}"


def test_text_is_sent_as_characters_only_and_nothing_is_queued_for_media_upload(traced):
    # SDK는 기록 값의 data URI와 미디어 모양 값(문자열 안의 JSON 포함)을 풀어 파일로 따로 올린다.
    # 문장 경로에서는 그 작업이 생기면 안 된다
    encoded = DATA_URI.split(",", 1)[1]
    raw = {
        "note": DATA_URI,
        "image": {"type": "base64", "media_type": "image/png", "data": encoded},
        "part": {"inline_data": {"mime_type": "image/png", "data": encoded}},
    }
    application, exporter = traced(langfuse_capture_text=True)
    application.state.genai_transport = httpx.MockTransport(lambda request: gemini_reply(raw))
    queue = application.state.langfuse._resources._media_upload_queue
    with observability.request_span(application, "req-media", "CHAT") as record:
        record.question(DATA_URI)
        asyncio.run(
            generate_json(
                application,
                settings(),
                SYSTEM_TEXT,
                SENTENCE,
                {"type": "object"},
                deadline(),
                label=("interpret", "v-test"),
                trace_output=True,
            )
        )
    by_name, finished = spans(application, exporter)
    assert queue.qsize() == 0
    assert attributes(by_name["recommend"])["input"] == DATA_URI  # 글자 그대로
    output = attributes(by_name["interpret"])["output"]
    assert isinstance(output, str) and json.loads(output) == raw  # 글자 그대로, 파일 참조로 바뀌지 않았다
    assert "@@@langfuseMedia" not in "".join(str(value) for span in finished for value in span.attributes.values())


def test_text_switch_stays_off_when_media_upload_is_not_confirmed_off(traced, monkeypatch, caplog):
    monkeypatch.setattr(observability, "_media_off", lambda client: False)  # SDK 내부가 바뀌어 확인할 수 없는 경우
    with caplog.at_level("WARNING"):
        application, exporter = traced(langfuse_capture_text=True)
    assert application.state.langfuse is not None and application.state.langfuse_capture_text is False
    assert "media upload is not confirmed off" in caplog.text
    with observability.request_span(application, "req-media-unknown", "CHAT") as record:
        record.question(SENTENCE)
    _, finished = spans(application, exporter)
    assert len(finished) == 1 and not leaked(finished, SENTENCE)


def test_output_that_cannot_be_written_as_json_is_not_sent_and_raises_nothing(traced, caplog):
    application, exporter = traced(langfuse_capture_text=True)
    with caplog.at_level("WARNING"), observability.model_call(application, "interpret", "model-x", "v-test") as record:
        record.answer({"value": object()})
    by_name, _ = spans(application, exporter)
    assert "output" not in attributes(by_name["interpret"]) and "could not be serialized" in caplog.text


def test_media_switch_is_only_changed_while_the_client_is_created(traced, monkeypatch):
    # 문장 스위치가 꺼져 있으면 건드리지 않고, 켜져 있어도 만든 뒤에는 원래 값으로 되돌린다
    for before in (None, "true"):
        if before is None:
            monkeypatch.delenv(observability.MEDIA_SWITCH, raising=False)
        else:
            monkeypatch.setenv(observability.MEDIA_SWITCH, before)
        plain, _ = traced()
        assert os.environ.get(observability.MEDIA_SWITCH) == before
        assert plain.state.langfuse._resources._media_manager._enabled is True  # 문장을 안 보내면 SDK 기본 그대로
        capturing, _ = traced(langfuse_capture_text=True)
        assert os.environ.get(observability.MEDIA_SWITCH) == before
        assert capturing.state.langfuse_capture_text is True


def test_media_switch_is_restored_when_the_client_cannot_be_created(monkeypatch):
    import langfuse

    def broken(**fields):
        assert os.environ[observability.MEDIA_SWITCH] == "false"  # 만드는 동안에는 꺼져 있다
        raise RuntimeError("client is broken")

    monkeypatch.setenv(observability.MEDIA_SWITCH, "true")
    monkeypatch.setattr(langfuse, "Langfuse", broken)
    application = bare_app()
    observability.start(application, settings(**KEYS, langfuse_capture_text=True))
    assert application.state.langfuse is None and application.state.langfuse_capture_text is False
    assert os.environ[observability.MEDIA_SWITCH] == "true"


def test_text_with_a_lone_surrogate_still_reaches_the_wire_format(traced):
    # 짝 없는 surrogate가 있으면 UTF-8로 못 바꿔 전송 인코더가 값 전체를 뺀다. 그 글자만 표기를 바꿔 나머지는 남긴다
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    raw = {"clarify_question": "깨진 글자 \ud83d 뒤의 문장 WV9"}
    application, exporter = traced(langfuse_capture_text=True)
    # 실제 응답처럼 짝 없는 surrogate가 \\uXXXX 이스케이프로 들어온다(본문은 ASCII)
    reply = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(raw)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 60},
    }
    wire = json.dumps(reply).encode("ascii")
    application.state.genai_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=wire, headers={"Content-Type": "application/json"})
    )
    with observability.request_span(application, "req-surrogate", "CHAT") as record:
        record.question("질문 \ud83d QX7")
        asyncio.run(
            generate_json(
                application,
                settings(),
                SYSTEM_TEXT,
                SENTENCE,
                {"type": "object"},
                deadline(),
                label=("interpret", "v-test"),
                trace_output=True,
            )
        )
    _, finished = spans(application, exporter)
    sent = {}
    for resource in encode_spans(finished).resource_spans:
        for scope in resource.scope_spans:
            for span in scope.spans:
                for item in span.attributes:
                    sent[(span.name, item.key.removeprefix("langfuse.observation."))] = item.value.string_value
    assert json.loads(sent[("interpret", "output")]) == raw  # 표기만 바뀌고 같은 값으로 읽힌다
    assert sent[("recommend", "input")] == "질문 \\ud83d QX7"


def test_two_starts_at_the_same_time_leave_the_media_switch_as_it_was(monkeypatch):
    # 잠금이 없으면: A가 false로 바꾼 사이 B가 그 false를 원래 값으로 읽고, A가 되돌린 뒤 B가 false로 "되돌려" 남긴다.
    # 순서는 시간이 아니라 신호로 맞춘다. 시간 제한은 멈췄을 때 실패로 끝내는 데만 쓴다.
    import langfuse

    class WatchedLock:
        """진짜 잠금을 감싸, 두 번째 스레드가 잠금 앞에 도착한 순간을 알린다."""

        def __init__(self):
            self._lock, self._count = threading.Lock(), itertools.count(1)

        def __enter__(self):
            if next(self._count) == 2:
                second_arrived.set()
            self._lock.acquire()

        def __exit__(self, *error):
            at_release.append(os.environ.get(observability.MEDIA_SWITCH))  # 잠금을 놓기 직전의 값
            self._lock.release()

    first_inside, second_arrived, first_done = threading.Event(), threading.Event(), threading.Event()
    calls, reached, at_release = itertools.count(1), [], []

    def client(**fields):
        if next(calls) == 1:
            first_inside.set()
            # 두 번째가 잠금 앞에 왔거나(잠금 있음) 생성자까지 들어올 때(잠금 없음)까지 임시 값을 유지한다
            reached.append(second_arrived.wait(10))
        else:
            second_arrived.set()
            reached.append(first_done.wait(10))  # 잠금이 없을 때: 첫 번째가 먼저 되돌린 뒤에 두 번째가 되돌리게 한다
        return object()

    monkeypatch.setenv(observability.MEDIA_SWITCH, "true")
    monkeypatch.setattr(observability, "_MEDIA_SWITCH_LOCK", WatchedLock())
    monkeypatch.setattr(langfuse, "Langfuse", client)
    config = settings(**KEYS, langfuse_capture_text=True)

    def first():
        observability.start(bare_app(), config)
        first_done.set()

    threads = [threading.Thread(target=first), threading.Thread(target=observability.start, args=(bare_app(), config))]
    threads[0].start()
    assert first_inside.wait(10)
    threads[1].start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads)
    assert reached == [True, True]  # 두 생성자 모두 기다리던 신호를 받았다(시간 초과로 지나가지 않았다)
    # 두 시작 모두 잠금을 놓기 전에 이미 원래 값으로 되돌렸다. 끝 값만 보면 되돌리기가 잠금 밖으로 나간 것을 놓친다
    assert at_release == ["true", "true"]
    assert os.environ[observability.MEDIA_SWITCH] == "true"
